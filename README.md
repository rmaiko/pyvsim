# PyVSim

A virtual PIV (Particle Image Velocimetry) simulator in Python. Build an
experimental setup (cameras, lenses, lasers, seeding, mirrors, glass parts),
ray-trace through it, and preview what the cameras would see before you go to
the lab.

## Requirements

- Python 3 (tested on 3.14 and 3.15)
- numpy 2, scipy, matplotlib, Pillow (to save sensor images as TIFF)
- VTK 9, optional: used for 3D plotting; use `mode="mpl"` without it

```bash
pip install numpy scipy matplotlib pillow vtk
```

## Quick start

```bash
cd examples
python demo.py            # a prism dispersing a ray bundle
python demo2.py
python demo_airplane.py   # needs halfmodel.stl, which is not in the repo
```

The examples run from `examples/` and add `../` to `sys.path`; there is no
install step.

Minimal script:

```python
import numpy as np
import pyvsim.Primitives, pyvsim.Library, pyvsim.System, pyvsim.Utils

scene  = pyvsim.Primitives.Assembly()   # every component lives in one root assembly
prism  = pyvsim.Primitives.Volume()
bundle = pyvsim.Primitives.RayBundle()
scene.append(prism)
scene.append(bundle)

prism.surfaceProperty = prism.TRANSPARENT
prism.material = pyvsim.Library.Glass()  # BK7, Sellmeier dispersion

bundle.translate(np.array([0.3, 1.2, 0.5]) - bundle.origin)
direction = pyvsim.Utils.normalize(np.array([-0.05, -0.2, 0]))
bundle.append(np.tile(direction, (50, 1)), None, np.linspace(360e-9, 800e-9, 50))
bundle.trace()

pyvsim.System.plot(scene, mode="mpl")   # or mode="vtk"
```

## Package layout

| Module | Contents |
|---|---|
| `pyvsim.Core` | `PyvsimObject`, `PyvsimDatabasable`: base classes for every object |
| `pyvsim.Primitives` | Geometry and the ray tracer: `Assembly`, `Part`, `Plane`, `Volume`, `Points`, `Line`, `RayBundle` |
| `pyvsim.Toolbox` | PIV equipment: `Camera`, `Lens`, `Sensor`, `Laser`, `Seeding`, `CalibrationPlate`, `Mirror`, `Dump` |
| `pyvsim.Library` | Materials: `IdealMaterial`, `Glass`, `Plastic` |
| `pyvsim.System` | `plot`, `save`, `load` (pickle or JSON) and the visitors behind them |
| `pyvsim.Utils` | Math helpers: vectors, rotations, interpolation, `Tictoc` timer |
| `pyvsim.MieUtils`, `pyvsim.mie_phase_functions` | Mie scattering for seeding particles |
| `pyvsim/library/` | Named materials and lenses, one JSON file per category |

Scenes are trees: an `Assembly` holds parts and sub-assemblies, and
`System` walks the tree with visitors (`acceptVisitor`) to plot, save, or run
commands.

For a full laser + camera + particles walkthrough that renders a synthetic
PIV image, see [Building a PIV setup](doc/piv_setup.md).

## Showcase

The showcase is a tomographic PIV experiment: a glass water tank, a folded
laser sheet, seeded water and four Scheimpflug cameras on a table-mounted rig.
The editor opens it by default:

![Four showcase camera images](doc/showcase_cameras.png)

Run `python examples/showcase.py` from the repository root to rebuild
`examples/showcase.json` and the camera and 3D images in `doc/`. This example
requires VTK and the scene editor dependencies listed below. Open the saved
scene with `python -m pyvsim.gui examples/showcase.json`.

## Mode observability

`pyvsim.Modes` compares vibration modes using initialized cameras' traced
image-motion Jacobians, with sensor bounds, one-sided mesh normals and scene
occlusion. Load a structure with `Utils.readSTL`, then
`Modes.readModes("modes.npz", part)`; the NPZ contains `modes` shaped
`(n_modes, n_vertices, 3)` in exactly the Part's vertex order, with optional
`names` and `frequencies` (Hz).

Initialize cameras in their scene **before adding the opaque structure**,
then include that structure in the occlusion environment. Call
`Modes.observability(cameras, part, modes, scene)`, `Modes.report(result)`
and `Modes.plotMotion(result, part, directory=".")`. The result includes
visible pixel motion per metre of modal amplitude, blur diameters in both
pixel axes, per-camera rankings, and camera-set ranks, singular values,
condition numbers and recoverable-motion fractions. Rank uses a relative
singular-value tolerance of `1e-8`; rank-deficient condition numbers are infinite.

Comparisons are relative; peak/RMS values require shared mode normalization.
Optional `noiseFloor` (pixels) and `amplitude` (metres) must be supplied together;
the noise floor depends on surface texture and the displacement estimator.
Occlusion uses straight segments to the entrance pupil, even when the camera
mapping includes refraction. Mesh triangle winding determines the visible side.

`python examples/modes.py` analyses an approximate cantilever plate seen by
two cameras: it prints the ranking table and saves colour maps of the image
motion in the current directory.

## Tests

```bash
python -m unittest discover tests
```

The tests check results against independent calculations (analytic optics,
finite differences, symmetries).

## Scene editor (prototype)

```bash
pip install trame trame-vtk trame-vuetify
python -m pyvsim.gui            # opens in your web browser
python -m pyvsim.gui --server   # serve only, open the printed URL
python -m pyvsim.gui scene.json # open a saved scene
```

It needs only pip packages and a browser: no admin rights, no GPU (images are
rendered by Python and streamed to the page), and it listens on localhost
only. For a native window instead, `pip install "pywebview[qt]"` and add
`--app`.

Browse groups and camera lenses in the scene tree; rename components, edit
parameters in display units (including positions in mm), or rotate them.
Click an object in the 3D view to select its nearest scene-tree component
(including camera lenses); empty space keeps the selection. A yellow outline
highlights the selection. With "Handles" on (the default), movable components
also show a box widget: drag its centre handle to move, or a box face to turn.
Scaling is disabled. Only the widget moves during dragging; release applies
the pose and re-traces once. Drag outside the widget to orbit the view.
Lenses are highlighted but have no handles. Movable components expose yaw,
pitch and roll in degrees using
`R = Rz(yaw) Ry(pitch) Rx(roll)`; at pitch ±90°, roll is displayed as zero.
The separate rotate-by-degrees control remains available. Cameras and lasers
can "Aim at" another component's centre or a "Point..." entered in mm:
their +x axis points at the target while preserving their current up direction
as closely as possible. A target at the component's own centre or origin is rejected.
Edits re-trace the whole scene after a short typing pause. Add equipment,
volumes, groups or uploaded STL models, and delete selected components.
New starts an empty scene; Open and Save exchange JSON scene files.
"Laser safety" adds reflection traces; "Render camera image" previews the
selected camera's sensor image (also when its lens is selected), or the first
camera otherwise. Without a file, the editor starts with the showcase.

## Materials and lens library

Named parameter sets live in `pyvsim/library/` (`glass.json`, `plastic.json`,
`lenses.json`), keyed by entry name:

```python
glass = pyvsim.Library.Glass()
glass.listDB()                       # ['Schott N-BK7 Borosilicate Crown Glass']
glass.fetchFromDB("Schott N-BK7 Borosilicate Crown Glass")

lens = pyvsim.Toolbox.Lens()
lens.fetchFromDB("Generic 100mm")

glass.name = "My glass"
glass.contributeToDB()               # adds it to glass.json; commit to share
```

## Saving and loading

```python
pyvsim.System.save(scene, "scene.dat")               # pickle (fast)
pyvsim.System.save(scene, "scene.json", mode="json") # human-readable (slow)
scene = pyvsim.System.load("scene.dat")
```

## Command line

`pyvrun.py` builds and runs scenarios from JSON files:

```bash
python pyvrun.py --geometry   --filename scenario.json      # build a scenario file
python pyvrun.py --simulation --filename instructions.json --plot 1
```

An instructions file names a saved `scenario` and a list of
`[object_name, commands]` pairs to apply to named objects.

## Tests

The physics checks live in each module's `__main__` block. Run them from the
repository root:

```bash
python -m pyvsim.Utils                 # doctests
python -m pyvsim.Library               # materials and lens library
python -m pyvsim.Primitives            # geometry, refraction, ray tracing
python -m pyvsim.MieUtils
python -m pyvsim.mie_phase_functions
python -m pyvsim.Toolbox               # full PIV pipeline, writes test01.tif
```

## API documentation

Docstrings are reStructuredText/Sphinx. `GenRest.py` generates the `.rst` stubs
for each module before a Sphinx build.

## License

Apache License 2.0. See [LICENSE](LICENSE). Copyright 2013 Ricardo Entz.
