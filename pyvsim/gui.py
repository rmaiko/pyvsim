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
import os
import tempfile

import numpy as np
import vtk
from PIL import Image
from trame.app import TrameApp, asynchronous
from trame.app.file_upload import ClientFile
from trame.app import get_server
from trame.ui.vuetify3 import SinglePageWithDrawerLayout
from trame.widgets import vtk as vtk_widgets
from trame.widgets import vuetify3 as v3

from . import Library, Primitives, Scene, Showcase, System, Toolbox, Utils

#: Seconds without further typing before an edit is applied
EDIT_DELAY = 0.4

#: Returned by an edit to clear the selection (None keeps it)
NO_SELECTION = object()


def _shown(value):
    """A value for display: 6 significant digits, at most 4 decimals
    (edits use exact values)"""
    return round(float("%.6g" % value), 4)


def _finite(value):
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("Numeric values must be finite")
    return number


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


AXES = {"x": np.array([1, 0, 0]),
        "y": np.array([0, 1, 0]),
        "z": np.array([0, 0, 1])}


def retrace(scene, safety=False):
    """
    Recomputes everything that depends on the geometry: laser sheet paths
    (and optionally their reflections for laser safety) and camera mappings.
    """
    for item in Scene.components(scene):
        if isinstance(item, Toolbox.Laser):
            item.clearData()
            item.trace()
            if safety:
                item.traceReflections()
    for item in Scene.components(scene):
        if isinstance(item, Toolbox.Camera):
            item.clearData()
            item.initialize()


def renderImage(scene, camera=None):
    """
    Records the given camera (or the first camera), lit by the first laser,
    of the first seeding (or calibration plate) of the scene.

    Returns
    -------
    image : numpy.ndarray
        Sensor counts
    fullScale : int
        The highest count the sensor can record
    """
    def first(cls):
        found = [i for i in Scene.components(scene) if isinstance(i, cls)]
        if not found:
            raise ValueError("The scene needs a %s" % cls.__name__)
        return found[0]

    if camera is None:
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
        self.scene = scene if scene is not None else Showcase.showcaseScene()
        self._pending = {}
        self._applyTask = None
        self._lock = asyncio.Lock()
        self._nodes = {}
        self._pickStart = None
        self._pickDragged = False
        self._handleObject = None
        self._handleUsed = False
        self.state.busy = False
        self.state.handles = True
        self.state.selected = []
        self.state.safety = False
        self.state.rotationAxis = "z"
        self.state.rotationAngle = 15
        self.state.aimTarget = "_point"
        for axis in "XYZ":
            self.state["aim" + axis] = 0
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
        interactor.Enable()
        self._box = vtk.vtkBoxWidget2()
        self._box.SetInteractor(interactor)
        self._box.SetDefaultRenderer(self.renderer)
        self._box.ScalingEnabledOff()
        self._box.MoveFacesEnabledOff()
        self._box.GetRepresentation().SetPlaceFactor(1)
        self._box.AddObserver("StartInteractionEvent", self._handleStart)
        self._box.AddObserver("InteractionEvent", lambda *_: self.ctrl.view_update())
        self._box.AddObserver("EndInteractionEvent", self._handleEnd)
        outline = vtk.vtkOutlineSource()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(outline.GetOutputPort())
        self._highlight = vtk.vtkActor()
        self._highlight.SetMapper(mapper)
        self._highlight.GetProperty().SetColor(1, 1, 0)
        self._highlight.GetProperty().SetLineWidth(3)
        self._highlight.PickableOff()
        self._outline = outline

        retrace(self.scene)
        self._redraw()
        self.renderer.ResetCamera()
        self._buildUi()
        self._refreshPanel()
        self.state.change("selected")(lambda **_: self._refreshPanel())
        self.state.change("safety")(lambda **_: self._run(self._noEdit))
        self.state.change("handles")(lambda **_: self._updateSelection())

    # Scene -> UI

    def _redraw(self):
        self._box.Off()
        self.renderer.RemoveAllViewProps()
        self._actorObjects = {}
        plotter = System.VTKPlotter()
        visit = plotter.visit

        def record(obj):
            start = len(plotter.actorList)
            visit(obj)
            for actor in plotter.actorList[start:]:
                if actor is not None:
                    self._actorObjects[actor] = obj

        plotter.visit = record
        self.scene.acceptVisitor(plotter)
        for actor in plotter.actorList:
            if actor is not None:
                self.renderer.AddActor(actor)

    def _updateSelection(self):
        """Highlight selected geometry; keep the widget separate from scene actors."""
        self._box.Off()
        self.renderer.RemoveActor(self._highlight)
        self._handleObject = None
        selected = self.state.selected or []
        entry = self._nodes.get(selected[0]) if selected else None
        if entry:
            obj = entry[0]
            bounds = vtk.vtkBoundingBox()
            for actor, owner in self._actorObjects.items():
                while owner is not None and owner is not obj:
                    owner = owner.parent
                if owner is obj and actor.GetVisibility():
                    bounds.AddBounds(actor.GetBounds())
            if bounds.IsValid():
                limits = [0.0] * 6
                bounds.GetBounds(limits)
                self._outline.SetBounds(limits)
                self.renderer.AddActor(self._highlight)
                if not entry[2] and self.state.handles and not self.state.busy:
                    # Give planar and point-like geometry a grabbable box.
                    limits = np.array(limits).reshape(3, 2)
                    span = max(float(np.max(limits[:, 1] - limits[:, 0])), 0.01)
                    centre = limits.mean(axis=1)
                    half = np.maximum((limits[:, 1] - limits[:, 0]) / 2,
                                      span * 0.1)
                    self._box.GetRepresentation().PlaceWidget(
                        np.column_stack((centre - half, centre + half)).ravel())
                    self._handleObject = obj
                    self._box.On()
        self.ctrl.view_update()

    def _handleStart(self, *_):
        self._handleUsed = True

    def _handleEnd(self, *_):
        obj = self._handleObject
        if obj is None or self.state.busy:
            return
        transform = vtk.vtkTransform()
        self._box.GetRepresentation().GetTransform(transform)
        matrix = transform.GetMatrix()
        rotation = np.array([[matrix.GetElement(i, j) for j in range(3)]
                             for i in range(3)])
        offset = np.array([matrix.GetElement(i, 3) for i in range(3)])
        if np.allclose(rotation, np.eye(3)) and np.allclose(offset, 0):
            return

        def edit():
            if not any(entry[0] is obj for entry in self._nodes.values()):
                return
            origin = obj.origin.copy()
            obj.alignTo(rotation @ obj.x, rotation @ obj.y)
            obj.translate(rotation @ origin + offset - origin)

        async def job():
            await self._waitForEdits()
            await self._job(edit)
        asynchronous.create_task(job())

    def _pickPress(self, position):
        self._handleUsed = False
        self._pickStart = np.array([position["x"], position["y"]])
        self._pickDragged = False

    def _pickMove(self, position):
        if self._pickStart is not None:
            current = np.array([position["x"], position["y"]])
            if np.linalg.norm(current - self._pickStart) > 4:
                self._pickDragged = True

    def pick(self, event):
        start, self._pickStart = self._pickStart, None
        if start is None or self._pickDragged or self._handleUsed or self.state.busy:
            return
        position, size = event["position"], event["size"]
        width, height = self.window.GetSize()
        picker = vtk.vtkPropPicker()
        picker.Pick(position["x"] * width / size[0],
                    position["y"] * height / size[1], 0, self.renderer)
        obj = self._actorObjects.get(picker.GetViewProp())
        while obj is not None:
            if str(id(obj)) in self._nodes:  # not ==: Assembly.__eq__ matches parts
                self.state.selected = [str(id(obj))]
                return
            obj = obj.parent

    def _refreshPanel(self):
        nodes = {}

        def node(obj, parent, fixed=False, title=None):
            key = str(id(obj))
            nodes[key] = (obj, parent, fixed)
            children = []
            if Scene.isGroup(obj):
                children.extend(node(child, obj) for child in obj.items)
            for attr in Scene.SUBCOMPONENTS.get(type(obj), []):
                children.append(node(getattr(obj, attr), obj, True,
                                     title=attr.capitalize()))
            result = {"title": title or obj.name, "value": key}
            if children:
                result["children"] = children
            return result

        self.state.components = [node(item, self.scene) for item in self.scene.items]
        self._nodes = nodes
        selected = self.state.selected or []
        entry = nodes.get(selected[0]) if selected else None
        obj = entry[0] if entry else None
        self.state.movable = bool(entry and not entry[2])
        self.state.hasSelection = bool(entry)
        fields = []
        if obj is not None:
            if not entry[2]:
                fields.append({"key": "_name", "label": "Name",
                               "value": obj.name, "kind": "text"})
            if self.state.movable:
                for i, axis in enumerate("xyz"):
                    fields.append({"key": "_pos" + axis,
                                   "label": "Position %s (mm)" % axis,
                                   "value": _shown(obj.origin[i] * 1000),
                                    "step": 1, "kind": "number"})
                for key, label, angle in zip(
                        ("_yaw", "_pitch", "_roll"), ("Yaw", "Pitch", "Roll"),
                        Scene.orientation(obj)):
                    fields.append({"key": key, "label": label + " (deg)",
                                   "value": _shown(np.degrees(angle)),
                                   "step": 1, "kind": "number"})
            for param in Scene.parameters(obj):
                choice = param.unit == "choice"
                value = param.get(obj)
                fields.append({
                    "key": param.key,
                    "label": param.label + (" (%s)" % param.unit
                                             if param.unit and not choice else ""),
                    "value": value if choice else _shown(value * Scene.UNITS[param.unit]),
                    "step": param.step,
                    "kind": "choice" if choice else "number",
                    "items": list(param.items()) if choice else [],
                })
        self.state.fields = fields
        self.state.canAim = isinstance(obj, (Toolbox.Camera, Toolbox.Laser))
        targets = [{"title": item.name, "value": str(id(item))}
                   for item in Scene.components(self.scene) if item is not obj]
        self.state.aimTargets = targets + [{"title": "Point...", "value": "_point"}]
        if self.state.aimTarget not in {item["value"] for item in self.state.aimTargets}:
            self.state.aimTarget = "_point"
        self._updateSelection()

    # UI -> scene

    def setField(self, key, value):
        selected = self.state.selected or []
        if not selected or selected[0] not in self._nodes:
            return
        obj = self._nodes[selected[0]][0]
        field = next((f for f in self.state.fields if f["key"] == key), None)
        if field and field["kind"] == "number":
            try:
                float(value)
            except (TypeError, ValueError):
                self._pending.pop((obj, key), None)
                return
        self._pending[(obj, key)] = value
        if self._applyTask is not None:
            self._applyTask.cancel()
        self._applyTask = asynchronous.create_task(self._applyLater())

    async def _applyLater(self):
        await asyncio.sleep(EDIT_DELAY)
        self._applyTask = None
        pending, self._pending = self._pending, {}

        def edit():
            live = {entry[0] for entry in self._nodes.values()}
            touched = set()
            for (obj, key), value in pending.items():
                if obj in live:
                    self._applyField(obj, key, value)
                    touched.add(obj)
            for obj in touched:
                Scene.refresh(obj)
        await self._job(edit)

    def _applyField(self, obj, key, value):
        """
        Applies one edited field. A bad value raises ValueError: the error is
        shown and the panel is re-read, so it shows what the scene holds.
        """
        if key == "_name":
            name = str(value).strip()
            others = {c.name for c in Scene.components(self.scene) if c is not obj}
            if not name or name in others:
                raise ValueError("Name must be nonempty and unique")
            obj.name = name
        elif key.startswith("_pos"):
            target = np.array(obj.origin, dtype=float)
            target["xyz".index(key[-1])] = _finite(value) / Scene.UNITS["mm"]
            obj.translate(target - obj.origin)
        elif key in ("_yaw", "_pitch", "_roll"):
            angles = list(Scene.orientation(obj))
            angles[("_yaw", "_pitch", "_roll").index(key)] = np.radians(_finite(value))
            Scene.setOrientation(obj, *angles)
        else:
            param = next((p for p in Scene.parameters(obj) if p.key == key), None)
            if param is None:
                return  # no longer applies (e.g. the index after a material change)
            if param.unit != "choice":
                value = _finite(value) / Scene.UNITS[param.unit]
            param.set(obj, value)

    def rotateSelected(self):
        selected = self.state.selected or []
        entry = self._nodes.get(selected[0]) if selected else None
        if not entry or entry[2]:
            return
        obj = entry[0]
        value = self.state.rotationAngle
        axis_name = self.state.rotationAxis
        def edit():
            angle = float(value)
            if not np.isfinite(angle):
                raise ValueError("Rotation angle must be finite")
            obj.rotate(np.radians(angle), AXES[axis_name], obj.origin)
        self._run(edit)

    def renderCamera(self):
        async def job():
            await self._waitForEdits()
            async with self._lock:
                self.state.busy = True
                self._box.Off()
                self.state.flush()
                try:
                    selected = self.state.selected or []
                    entry = self._nodes.get(selected[0]) if selected else None
                    camera = entry[0] if entry else None
                    if isinstance(camera, Toolbox.Lens):
                        camera = entry[1]
                    if not isinstance(camera, Toolbox.Camera):
                        camera = None
                    image, fullScale = await asyncio.to_thread(
                        renderImage, self.scene, camera)
                    self.state.image = imageDataUrl(image, fullScale)
                    self.state.showImage = True
                except Exception as e:
                    self.state.error = "Could not render: %s" % e
                finally:
                    self.state.busy = False
                    self._updateSelection()
                    self.state.flush()
        asynchronous.create_task(job())

    def aimSelected(self):
        selected = self.state.selected or []
        entry = self._nodes.get(selected[0]) if selected else None
        if not entry or not isinstance(entry[0], (Toolbox.Camera, Toolbox.Laser)):
            return
        obj = entry[0]
        target = self._nodes.get(self.state.aimTarget)
        point = [self.state["aim" + axis] for axis in "XYZ"]

        def edit():
            destination = (Scene.center(target[0]) if target else
                           np.array([_finite(v) for v in point]) / Scene.UNITS["mm"])
            Scene.aimAt(obj, destination)

        async def job():
            await self._waitForEdits()
            await self._job(edit)
        asynchronous.create_task(job())

    @staticmethod
    def _noEdit():
        pass

    def _run(self, edit, completed=None):
        asynchronous.create_task(self._job(edit, completed))

    async def _job(self, edit, completed=None):
        """
        Applies an edit and re-traces in a worker thread (numpy releases the
        GIL, so the window stays responsive), then redraws on the main thread.
        The edit may return a component to select, or NO_SELECTION; the
        selection is changed here, as trame state belongs to the main thread.
        """
        async with self._lock:
            self.state.busy = True
            self._box.Off()
            self.state.flush()
            safety = self.state.safety
            try:
                def work():
                    failure, selection = None, None
                    try:
                        selection = edit()
                    except Exception as e:
                        failure = e
                    try:
                        retrace(self.scene, safety)
                    except Exception as e:
                        if failure is None:
                            failure = e
                    if failure is not None:
                        raise failure
                    return selection
                selection = await asyncio.to_thread(work)
                if selection is NO_SELECTION:
                    self.state.selected = []
                elif selection is not None:
                    self.state.selected = [str(id(selection))]
                if completed is not None:
                    completed()
            except Exception as e:
                self.state.error = "Could not apply: %s" % e
            finally:
                self._redraw()
                self.state.busy = False
                self._refreshPanel()
                self.state.flush()

    def _destination(self):
        selected = self.state.selected or []
        entry = self._nodes.get(selected[0]) if selected else None
        return entry[0] if entry and Scene.isGroup(entry[0]) else self.scene

    def _add(self, obj, name, destination):
        names = {item.name for item in Scene.components(self.scene)}
        candidate, index = name, 2
        while candidate in names:
            candidate = "%s %d" % (name, index)
            index += 1
        obj.name = candidate
        destination.append(obj)
        return obj

    def addComponent(self, kind):
        destination = self._destination()
        def edit():
            constructors = {"Camera": Toolbox.Camera, "Laser": Toolbox.Laser,
                            "Mirror": Toolbox.Mirror, "Dump": Toolbox.Dump,
                            "Volume": Primitives.Volume, "Seeding": Toolbox.Seeding,
                            "Calibration plate": Toolbox.CalibrationPlate,
                            "Group": Primitives.Assembly}
            obj = constructors[kind]()
            if kind in ("Mirror", "Dump"):
                obj.dimension = np.array([0, 0.1, 0.1])
            elif kind == "Volume":
                obj.dimension = np.array([0.1, 0.1, 0.1])
                obj.surfaceProperty = obj.TRANSPARENT
                obj.material = Library.IdealMaterial()
                obj.material.value = 1.33
            elif kind == "Seeding":
                obj.volume.dimension = np.array([0.05, 0.05, 0.002])
                obj.density = 1e9
                Scene.refresh(obj)
            name = {"Dump": "Beam dump", "Seeding": "Seeding region"}.get(kind, kind)
            return self._add(obj, name, destination)
        self._run(edit)

    def deleteSelected(self):
        selected = self.state.selected or []
        entry = self._nodes.get(selected[0]) if selected else None
        if not entry or entry[2]:
            return
        obj, parent, _ = entry
        def edit():
            parent.remove(obj)
            return NO_SELECTION if parent is self.scene else parent
        self._run(edit)

    def newScene(self):
        def edit():
            self.scene = Primitives.Assembly()
            return NO_SELECTION
        self._run(edit)

    def openFile(self, file):
        if not file:
            return
        if isinstance(file, list):
            file = file[0]
        def edit():
            loaded = Scene.loads(ClientFile(file).content.decode("utf-8"))
            retrace(loaded, self.state.safety)
            self.scene = loaded
            return NO_SELECTION
        def completed():
            self.state.showOpen = False
            self.state.openUpload = None
        self._run(edit, completed)

    def uploadSTL(self, file):
        if not file:
            return
        if isinstance(file, list):
            file = file[0]
        destination = self._destination()
        def edit():
            upload = ClientFile(file)
            with tempfile.NamedTemporaryFile(suffix=".stl") as temp:
                temp.write(upload.content)
                temp.flush()
                obj = Utils.readSTL(temp.name)
            return self._add(obj, os.path.splitext(os.path.basename(upload.name))[0]
                             or "Part", destination)
        def completed():
            self.state.showSTL = False
            self.state.stlUpload = None
        self._run(edit, completed)

    async def _waitForEdits(self):
        while self._applyTask is not None:
            task = self._applyTask
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                pass

    async def saveScene(self):
        await self._waitForEdits()
        async with self._lock:
            try:
                return Scene.dumps(self.scene)
            except Exception as e:
                self.state.error = "Could not save: %s" % e
                return None

    # Layout

    def _buildUi(self):
        with SinglePageWithDrawerLayout(self.server) as ui:
            ui.title.set_text("PyVSim")
            with ui.toolbar:
                v3.VBtn("New", click=self.newScene, disabled=("busy",))
                v3.VBtn("Open", click="showOpen = true", disabled=("busy",))
                save_trigger = self.server.trigger_name(self.saveScene)
                v3.VBtn("Save", click=("trigger('%s').then(data => { if (data !== null) "
                         "utils.download('scene.json', data, 'application/json') })"
                         % save_trigger),
                         disabled=("busy",))
                with v3.VMenu():
                    with v3.Template(v_slot_activator="{ props }"):
                        v3.VBtn("Add", v_bind="props", disabled=("busy",))
                    with v3.VList():
                        for kind, title in (("Camera", "Camera"), ("Laser", "Laser"),
                                            ("Mirror", "Mirror"), ("Dump", "Beam dump"),
                                            ("Volume", "Volume"), ("Seeding", "Seeding region"),
                                            ("Calibration plate", "Calibration plate"),
                                            ("Group", "Group")):
                            v3.VListItem(title=title, click=(self.addComponent,
                                                          "['%s']" % kind))
                        v3.VListItem(title="STL model", click="showSTL = true")
                v3.VBtn("Delete", click=self.deleteSelected,
                        disabled=("busy || !movable",))
                v3.VSpacer()
                v3.VSwitch(v_model=("handles",), label="Handles",
                           hide_details=True, density="compact",
                           classes="mx-4", disabled=("busy",))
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
                v3.VListSubheader("Scene")
                v3.VTreeview(items=("components",), activatable=True,
                             activated=("selected",),
                             update_activated="selected = $event",
                             density="compact", open_all=True)
                v3.VDivider()
                with v3.VContainer(classes="pa-3"):
                    v3.VTextField(v_for="f in fields.filter(x => x.kind !== 'choice')",
                                  key="f.key",
                                  label=("f.label",),
                                  model_value=("f.value",),
                                  step=("f.step",), type=("f.kind",),
                                  density="compact", classes="mb-2",
                                  hide_details=True, disabled=("busy",),
                                  update_modelValue=(self.setField,
                                                     "[f.key, $event]"))
                    v3.VSelect(v_for="f in fields.filter(x => x.kind === 'choice')",
                               label=("f.label",),
                               model_value=("f.value",), items=("f.items",),
                               density="compact", classes="mb-2", hide_details=True,
                               disabled=("busy",),
                               update_modelValue=(self.setField, "[f.key, $event]"))
                    with v3.VRow(v_if="movable", dense=True, align="center", classes="mt-2"):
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
                    with v3.VContainer(v_if="canAim", classes="pa-0 mt-4"):
                        v3.VSelect(v_model=("aimTarget",), items=("aimTargets",),
                                   label="Aim at", density="compact",
                                   hide_details=True, disabled=("busy",))
                        with v3.VRow(v_if="aimTarget === '_point'", dense=True):
                            for axis in "xyz":
                                with v3.VCol(cols=4):
                                    v3.VTextField(
                                        v_model=("aim" + axis.upper(),),
                                        type="number", label="Target %s (mm)" % axis,
                                        density="compact", hide_details=True,
                                        disabled=("busy",))
                        v3.VBtn("Aim", click=self.aimSelected,
                                disabled=("busy",), block=True, classes="mt-2")

            with ui.content:
                with v3.VDialog(v_model=("showOpen", False), max_width="500px"):
                    with v3.VCard(title="Open scene"):
                        v3.VFileInput(label="Open scene", v_bind="{ accept: '.json,application/json' }",
                                      v_model=("openUpload",),
                                      update_modelValue=(self.openFile, "[$event]"))
                        v3.VBtn("Close", click="showOpen = false")
                with v3.VDialog(v_model=("showSTL", False), max_width="500px"):
                    with v3.VCard(title="STL model"):
                        v3.VFileInput(label="STL model", v_bind="{ accept: '.stl' }",
                                      v_model=("stlUpload",),
                                      update_modelValue=(self.uploadSTL, "[$event]"))
                        v3.VBtn("Close", click="showSTL = false")
                with v3.VContainer(fluid=True, classes="pa-0 fill-height"):
                    view = vtk_widgets.VtkRemoteView(self.window,
                        interactive_ratio=1,
                        picking_modes=("['click']",),
                        interactor_events=("pickEvents", ["LeftButtonPress", "MouseMove"]),
                        LeftButtonPress=(self._pickPress, "[$event.position]"),
                        MouseMove=(self._pickMove, "[$event.position]"),
                        click=(self.pick, "[$event]"))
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
    server = get_server(client_type="vue3")
    server.cli.add_argument("scene", nargs="?", help="Scene JSON file")
    args, _ = server.cli.parse_known_args()
    SceneEditor(scene=Scene.load(args.scene) if args.scene else None,
                server=server).server.start()


if __name__ == "__main__":
    main()
