"""
.. module :: gui
    :platform: Unix, Windows
    :synopsis: Interactive scene editor

A standalone window to build and inspect a PyVSim scene: select a component,
edit its position and parameters, and see the laser sheet and camera field
of view re-traced live. The camera image can be rendered on demand.

Run with::

    python -m pyvsim.gui           # opens in the default web browser
    python -m pyvsim.gui --server  # serve only, open the printed URL
    python -m pyvsim.gui --app     # native window (needs pywebview)

It listens on localhost only, unless --host says otherwise.

.. license::
    PyVSim v.1
    Copyright 2013 Ricardo Entz

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.
"""
import asyncio
import base64
import io

import numpy as np
import vtk
from PIL import Image
from trame.app import TrameApp, asynchronous
from trame.ui.vuetify3 import SinglePageWithDrawerLayout
from trame.widgets import vtk as vtk_widgets
from trame.widgets import vuetify3 as v3

from . import Library, Primitives, System, Toolbox

#: Seconds without further typing before an edit is applied
EDIT_DELAY = 0.4


def defaultScene():
    """
    The scene of the Toolbox self-test: a laser fired at a 45 degree mirror,
    lighting a calibration plate seen by a camera.
    """
    camera = Toolbox.Camera()
    camera.name = "Camera"
    camera.lens.focusingDistance = 1
    camera.lens.aperture = 2
    camera.translate(-camera.x * camera.sensorPosition)

    laser = Toolbox.Laser()
    laser.name = "Laser"
    laser.beamDivergence = np.array([-7e-3, 4.596e-2])
    laser.pulseEnergy = 5.0
    laser.alignTo(-laser.x, laser.y, -laser.z, np.array([0.6, 0, 0]))
    laser.translate(np.array([0, 0.5, 0]))
    laser.usefulLength = np.array([0.55, 0.8])

    mirror = Primitives.Volume()
    mirror.name = "Mirror"
    mirror.dimension = np.array([0.0001, 0.3, 0.3])
    mirror.surfaceProperty = mirror.MIRROR
    mirror.material = Library.IdealMaterial()
    mirror.translate(np.array([0.5, 0, 0]))
    mirror.rotate(-np.pi / 4, mirror.z)

    plate = Toolbox.CalibrationPlate()
    plate.name = "Calibration plate"
    plate.translate(np.array([0.5, 0.5, 0]))
    plate.rotate(np.pi / 2, np.array([1, 0, 0]))

    scene = Primitives.Assembly()
    for item in (plate, camera, mirror, laser):
        scene += item
    camera.rotate(np.pi / 2, camera.lens.x)
    return scene


def _setLaserDivergence(laser, index, value):
    divergence = np.array(laser.beamDivergence, dtype=float)
    divergence[index] = value
    laser.beamDivergence = divergence


def _setUsefulLength(laser, index, value):
    useful = np.array(laser.usefulLength, dtype=float)
    useful[index] = value
    laser.usefulLength = useful


def _setFocus(camera, value):
    camera.lens.focusingDistance = value


def _setAperture(camera, value):
    camera.lens.aperture = value


def _setRefractiveIndex(part, value):
    part.material.value = value


#: Editable parameters per component type:
#: (key, label, getter, setter, step)
PARAMETERS = [
    (Toolbox.Camera, [
        ("focus", "Focus distance (m)",
         lambda c: c.lens.focusingDistance, _setFocus, 0.01),
        ("aperture", "Aperture (f-number)",
         lambda c: c.lens.aperture, _setAperture, 0.1),
    ]),
    (Toolbox.Laser, [
        ("energy", "Pulse energy (J)",
         lambda l: l.pulseEnergy,
         lambda l, v: setattr(l, "pulseEnergy", v), 0.1),
        ("thickness", "Sheet thickness divergence (rad)",
         lambda l: l.beamDivergence[0],
         lambda l, v: _setLaserDivergence(l, 0, v), 0.001),
        ("spread", "Sheet spread divergence (rad)",
         lambda l: l.beamDivergence[1],
         lambda l, v: _setLaserDivergence(l, 1, v), 0.01),
        ("usefulStart", "Measurement region start (m)",
         lambda l: l.usefulLength[0],
         lambda l, v: _setUsefulLength(l, 0, v), 0.01),
        ("usefulEnd", "Measurement region end (m)",
         lambda l: l.usefulLength[1],
         lambda l, v: _setUsefulLength(l, 1, v), 0.01),
    ]),
]

AXES = {"x": np.array([1, 0, 0]),
        "y": np.array([0, 1, 0]),
        "z": np.array([0, 0, 1])}


def parameters(obj):
    """
    Returns the editable parameters of a component as
    (key, label, getter, setter, step) tuples, position first.
    """
    params = [(axis, "Position %s (m)" % axis,
               lambda o, i=i: o.origin[i],
               lambda o, v, i=i: _setPosition(o, i, v), 0.01)
              for i, axis in enumerate("xyz")]
    for cls, specs in PARAMETERS:
        if isinstance(obj, cls):
            params += specs
    if (isinstance(obj, Primitives.Volume) and
            isinstance(obj.material, Library.IdealMaterial)):
        params.append(("n", "Refractive index",
                       lambda o: o.material.value, _setRefractiveIndex, 0.01))
    return params


def _setPosition(obj, index, value):
    target = np.array(obj.origin, dtype=float)
    target[index] = value
    obj.translate(target - obj.origin)


def retrace(scene, safety=False):
    """
    Recomputes everything that depends on the geometry: laser sheet paths
    (and optionally their reflections for laser safety) and camera mappings.
    """
    for item in scene.items:
        if isinstance(item, Toolbox.Laser):
            item.clearData()
            item.trace()
            if safety:
                item.traceReflections()
    for item in scene.items:
        if isinstance(item, Toolbox.Camera):
            item.clearData()
            item.initialize()


def renderImage(scene):
    """
    Records the image of the first camera, lit by the first laser, of the
    first seeding (or calibration plate) of the scene.

    Returns
    -------
    image : numpy.ndarray
        Sensor counts
    fullScale : int
        The highest count the sensor can record
    """
    def first(cls):
        found = [i for i in scene.items if isinstance(i, cls)]
        if not found:
            raise ValueError("The scene needs a %s" % cls.__name__)
        return found[0]

    camera = first(Toolbox.Camera)
    laser = first(Toolbox.Laser)
    seeding = first(Toolbox.Seeding)
    camera.sensor.clear()
    uv, _, _, lineofsight, imdim, solidangle = camera.mapPoints(seeding.points)
    energy = seeding.scatteredEnergy(lineofsight=lineofsight,
                                     lightvector=laser.illuminate(seeding.points),
                                     solidangle=solidangle,
                                     wavelength=laser.wavelength)
    camera.sensor.recordParticles(uv, energy, laser.wavelength, np.abs(imdim))
    return camera.sensor.readSensor(), 2 ** camera.sensor.bitDepth - 1


def imageDataUrl(image, fullScale):
    """
    Converts sensor counts to a PNG data URL, black to the sensor full scale
    (no contrast stretch, so an image with no particles looks dark)
    """
    scaled = (255 * np.clip(image / fullScale, 0, 1)).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(scaled).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class SceneEditor(TrameApp):
    def __init__(self, scene=None, server=None):
        super().__init__(server)
        self.scene = scene if scene is not None else defaultScene()
        self._pending = {}
        self._applyTask = None
        # ponytail: one job at a time, guarded by state.busy; queue edits if
        # a re-trace ever takes long enough for users to notice
        self.state.busy = False
        self.state.selected = 0
        self.state.safety = False
        self.state.rotationAxis = "z"
        self.state.rotationAngle = 15
        self.state.image = None
        self.state.showImage = False
        self.state.error = ""

        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.12, 0.14, 0.17)
        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.AddRenderer(self.renderer)
        interactor = vtk.vtkRenderWindowInteractor()
        interactor.SetRenderWindow(self.window)
        interactor.GetInteractorStyle().SetCurrentStyleToTrackballCamera()

        retrace(self.scene)
        self._redraw()
        self.renderer.ResetCamera()
        self._refreshPanel()
        self._buildUi()
        self.state.change("selected")(lambda **_: self._refreshPanel())
        self.state.change("safety")(lambda **_: self._run(self._noEdit))

    # Scene -> UI

    def _redraw(self):
        self.renderer.RemoveAllViewProps()
        plotter = System.VTKPlotter()
        self.scene.acceptVisitor(plotter)
        for actor in plotter.actorList:
            if actor is not None:
                self.renderer.AddActor(actor)

    def _refreshPanel(self):
        items = self.scene.items
        self.state.components = [{"title": i.name, "kind": type(i).__name__}
                                 for i in items]
        obj = items[self.state.selected]
        self.state.fields = [{"key": key, "label": label,
                              "value": round(float(get(obj)), 6), "step": step}
                             for key, label, get, _, step in parameters(obj)]

    # UI -> scene

    def setField(self, key, value):
        try:
            self._pending[key] = float(value)
        except (TypeError, ValueError):
            return  # half-typed number such as "-" or "0."
        if self._applyTask is not None:
            self._applyTask.cancel()
        self._applyTask = asynchronous.create_task(self._applyLater())

    async def _applyLater(self):
        await asyncio.sleep(EDIT_DELAY)
        pending, self._pending = self._pending, {}
        obj = self.scene.items[self.state.selected]
        setters = {key: setter for key, _, _, setter, _ in parameters(obj)}

        def edit():
            for key, value in pending.items():
                setters[key](obj, value)
        await self._job(edit)

    def rotateSelected(self):
        obj = self.scene.items[self.state.selected]
        angle = np.radians(float(self.state.rotationAngle))
        axis = AXES[self.state.rotationAxis]
        self._run(lambda: obj.rotate(angle, axis, obj.origin))

    def renderCamera(self):
        async def job():
            self.state.busy = True
            self.state.flush()
            try:
                image, fullScale = await asyncio.to_thread(renderImage,
                                                           self.scene)
                self.state.image = imageDataUrl(image, fullScale)
                self.state.showImage = True
            except Exception as e:
                self.state.error = "Could not render: %s" % e
            finally:
                self.state.busy = False
                self.state.flush()
        asynchronous.create_task(job())

    @staticmethod
    def _noEdit():
        pass

    def _run(self, edit):
        asynchronous.create_task(self._job(edit))

    async def _job(self, edit):
        """
        Applies an edit and re-traces in a worker thread (numpy releases the
        GIL, so the window stays responsive), then redraws on the main thread.
        """
        if self.state.busy:
            return
        self.state.busy = True
        self.state.flush()
        safety = self.state.safety
        try:
            def work():
                edit()
                retrace(self.scene, safety)
            await asyncio.to_thread(work)
        except Exception as e:
            self.state.error = "Could not apply: %s" % e
        finally:
            self._redraw()
            self.ctrl.view_update()
            self._refreshPanel()
            self.state.busy = False
            self.state.flush()

    # Layout

    def _buildUi(self):
        with SinglePageWithDrawerLayout(self.server) as ui:
            ui.title.set_text("PyVSim")
            with ui.toolbar:
                v3.VSpacer()
                v3.VSwitch(v_model=("safety",), label="Laser safety",
                           hide_details=True, density="compact",
                           classes="mx-4", style="max-width: 180px;",
                           disabled=("busy",))
                v3.VBtn("Render camera image", prepend_icon="mdi-camera",
                        click=self.renderCamera, disabled=("busy",),
                        classes="mx-2")
                v3.VBtn(icon="mdi-crop-free", click=self.ctrl.view_reset_camera)
                v3.VProgressLinear(v_if="busy", indeterminate=True,
                                   absolute=True, location="bottom")

            with ui.drawer as drawer:
                drawer.width = 320
                with v3.VList(density="compact"):
                    v3.VListSubheader("Scene")
                    v3.VListItem(v_for="(item, i) in components", key="i",
                                 title=("item.title",),
                                 subtitle=("item.kind",),
                                 active=("i === selected",),
                                 click="selected = i")
                v3.VDivider()
                with v3.VContainer(classes="pa-3"):
                    v3.VTextField(v_for="f in fields", key="f.key",
                                  label=("f.label",),
                                  model_value=("f.value",),
                                  step=("f.step",), type="number",
                                  density="compact", classes="mb-2",
                                  hide_details=True, disabled=("busy",),
                                  update_modelValue=(self.setField,
                                                     "[f.key, $event]"))
                    with v3.VRow(dense=True, align="center", classes="mt-2"):
                        with v3.VCol(cols=4):
                            v3.VSelect(v_model=("rotationAxis",),
                                       items=("['x', 'y', 'z']",),
                                       label="Axis", density="compact",
                                       hide_details=True)
                        with v3.VCol(cols=4):
                            v3.VTextField(v_model_number=("rotationAngle",),
                                          type="number", label="Degrees",
                                          density="compact", hide_details=True)
                        with v3.VCol(cols=4):
                            v3.VBtn("Rotate", click=self.rotateSelected,
                                    disabled=("busy",), block=True)

            with ui.content:
                with v3.VContainer(fluid=True, classes="pa-0 fill-height"):
                    view = vtk_widgets.VtkRemoteView(self.window,
                                                     interactive_ratio=1)
                    self.ctrl.view_update = view.update
                    self.ctrl.view_reset_camera = view.reset_camera

                with v3.VDialog(v_model=("showImage",), max_width="1000px"):
                    with v3.VCard(title="Camera image"):
                        v3.VImg(src=("image",))
                        with v3.VCardActions():
                            v3.VSpacer()
                            v3.VBtn("Close", click="showImage = false")

                v3.VSnackbar(model_value=("!!error",), text=("error",),
                             color="error", timeout=6000,
                             update_modelValue="error = ''")


def main():
    # trame parses the command line: --server, --app, --port, --host
    SceneEditor().server.start()


if __name__ == "__main__":
    main()
