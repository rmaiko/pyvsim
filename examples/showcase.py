"""Build and render the four-camera showcase from the repository root or examples/."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import vtk

from pyvsim import Scene, System, Toolbox
from pyvsim.gui import renderImage, retrace
from pyvsim.Showcase import showcaseScene


SCENE_FILE = ROOT / "examples" / "showcase.json"
CAMERA_IMAGE = ROOT / "doc" / "showcase_cameras.png"
SCENE_IMAGE = ROOT / "doc" / "showcase_3d.png"
IMAGE_SIZE = (1600, 1000)
CAMERA_FIGURE_SIZE = (8, 8)
CAMERA_DPI = 120


def main():
    scene = showcaseScene()
    Scene.save(scene, SCENE_FILE)
    text = Scene.dumps(scene)
    reloaded = Scene.loads(text)
    assert Scene.dumps(reloaded) == text, "Scene text changed on reload"
    retrace(scene)
    retrace(reloaded)

    cameras = [item for item in Scene.components(scene)
               if isinstance(item, Toolbox.Camera)]
    if len(cameras) != 4:
        raise ValueError("The showcase must contain four cameras")
    copies = [item for item in Scene.components(reloaded)
              if isinstance(item, Toolbox.Camera)]
    seeding = next(item for item in Scene.components(scene)
                   if isinstance(item, Toolbox.Seeding))
    reloaded_seeding = next(item for item in Scene.components(reloaded)
                            if isinstance(item, Toolbox.Seeding))
    # Reconstructing the translated volume can round coordinates at machine precision.
    assert np.allclose(seeding.points, reloaded_seeding.points, atol=1e-14, rtol=0)
    assert np.array_equal(seeding.diameters, reloaded_seeding.diameters)
    for camera, copy in zip(cameras, copies):
        uv = camera.mapPoints(seeding.points)[0]
        reloaded_uv = copy.mapPoints(reloaded_seeding.points)[0]
        visible = np.all(np.abs(camera.sensor.sensorToParametric(uv)) <= 1, axis=1)
        reloaded_visible = np.all(
            np.abs(copy.sensor.sensorToParametric(reloaded_uv)) <= 1, axis=1)
        assert np.array_equal(visible, reloaded_visible), camera.name
        assert np.allclose(uv, reloaded_uv, atol=1e-6, rtol=0), camera.name
        print("%s: round trip preserves %d visible particles" %
              (camera.name, visible.sum()))

    figure, axes = plt.subplots(2, 2, figsize=CAMERA_FIGURE_SIZE)
    for camera, axis in zip(cameras, axes.flat):
        image, full_scale = renderImage(scene, camera)
        # Nearest sampling keeps the full-scale particle peaks when reducing
        # a 2048-square sensor to a contact-sheet panel; averaging hides them.
        axis.imshow(image, cmap="gray", vmin=0, vmax=full_scale,
                    interpolation="nearest")
        axis.set_title(camera.name)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(CAMERA_IMAGE, dpi=CAMERA_DPI)
    plt.close(figure)

    plotter = System.VTKPlotter()
    # Omit camera calibration rays, not hardware or the traced laser sheet.
    for item in Scene.components(scene):
        if isinstance(item, Toolbox.Camera):
            for part in (item.body, item.lens, item.sensor):
                part.acceptVisitor(plotter)
        elif not Scene.isGroup(item):
            item.acceptVisitor(plotter)
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.94, 0.96, 0.98)
    for actor in plotter.actorList:
        renderer.AddActor(actor)
    view = renderer.GetActiveCamera()
    view.SetPosition(-2.5, 3.0, 2.0)
    view.SetFocalPoint(0.0, 0.0, -0.25)
    view.SetViewUp(0, 0, 1)
    renderer.ResetCamera()
    renderer.ResetCameraClippingRange()

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(*IMAGE_SIZE)
    window.AddRenderer(renderer)
    window.Render()
    capture = vtk.vtkWindowToImageFilter()
    capture.SetInput(window)
    capture.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(SCENE_IMAGE))
    writer.SetInputConnection(capture.GetOutputPort())
    writer.Write()
    window.Finalize()


if __name__ == "__main__":
    main()
