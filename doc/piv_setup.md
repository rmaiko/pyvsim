# Building a PIV setup

This guide builds a complete virtual PIV experiment with a laser, a mirror,
a particle target and a camera, then renders the image the camera records.
It is the scenario in `pyvsim/Toolbox.py`'s `__main__` block, cut down to the
essentials. Run that block (`python -m pyvsim.Toolbox` from the repository root) to see it working.

Units are SI throughout: metres, radians, joules, and wavelengths in metres
(`532e-9`).

## 1. Conventions

Every component has its own frame: `origin` plus the unit vectors `x`, `y` and `z`.
Use `translate(vector)`, `rotate(angle, axis[, pivot])` and
`alignTo(x, y[, z, origin])` to place it.

- **Camera**: looks along its `+x`. Its origin is the lens flange, and the
  sensor sits behind it at `x = sensorPosition` (negative).
- **Laser**: the beam leaves the origin along `+x`.

All components must be in **one root `Assembly`**. The ray tracers only see
what is in the same tree.

## 2. The camera

```python
import numpy as np
from pyvsim import Primitives, Toolbox, Library, System

c = Toolbox.Camera()                     # body + Lens + Sensor
c.lens.focusingDistance = 1              # focus ring setting, metres
c.lens.aperture         = 2              # f-number
c.mappingResolution     = [2, 2]         # >[2,2] if refraction distorts the view
c.translate(-c.x * c.sensorPosition)     # put the sensor at the world origin
c.setScheimpflugAngle(0, c.y)            # tilt lens vs. sensor (radians)
```

`scheimpflugAngle` is read-only. Always set it with `setScheimpflugAngle`.

## 3. The laser

```python
l = Toolbox.Laser()
l.pulseEnergy    = 5.0                         # J per pulse
l.beamDivergence = np.array([-7e-3, 4.596e-2]) # [thickness, sheet spread], rad
l.alignTo(-l.x, l.y, -l.z, np.array([0.6, 0, 0]))  # fire along -x from x=0.6
l.translate(np.array([0, 0.5, 0]))

l.usefulLength               = np.array([0.55, 0.8]) # measurement region, m from the laser exit
l.usefulLengthDiscretization = 0.1                   # fewer volumes = faster
```

Keep `usefulLength` tight around the region you image. Each slice of length
`usefulLengthDiscretization` becomes an interpolation volume, and those volumes
are the main cost when rendering.

## 4. Optics in the beam path

Any `Part` can bend the light. A thin `Volume` with a `MIRROR` surface turns
the sheet:

```python
m = Primitives.Volume()
m.dimension       = np.array([0.0001, 0.3, 0.3])
m.surfaceProperty = m.MIRROR
m.translate(np.array([0.5, 0, 0]))
m.rotate(-np.pi / 4, m.z)
```

A water tank is a `TRANSPARENT` volume with a material:

```python
tank = Primitives.Volume()
tank.dimension       = np.array([0.3, 0.3, 0.3])
tank.surfaceProperty = tank.TRANSPARENT
tank.material        = Library.IdealMaterial()
tank.material.value  = 1.33              # constant refractive index
```

Use `Library.Glass()` for dispersive (Sellmeier) glass.

## 5. Particles

Use a `CalibrationPlate`, a 100 × 100 grid of dots, while you set up:

```python
seed = Toolbox.CalibrationPlate()        # 0.2 m square by default
seed.translate(np.array([0.5, 0.5, 0]))
seed.rotate(np.pi / 2, np.array([1, 0, 0]))
```

or a random particle cloud for a realistic image:

```python
seed = Toolbox.Seeding()
seed.points  = (np.array([0.5, 0.5, 0]) +
                0.02 * Primitives.Volume.PARAMETRIC_COORDS)  # bounding box
seed.density = 1e11 / 800 * 3            # particles per m^3
seed.seed()                              # random positions and diameters
```

## 6. Assemble and initialize

```python
env = Primitives.Assembly()
env += seed
env += c
env += m
env += l

l.trace()              # sheet path to the measurement region
c.initialize()         # world→sensor mapping and depth of field
```

Run both after any change to the geometry. Call `clearData()` on a component
to throw away its cached results.

## 7. Render an image

```python
uv, w, duvw, lineofsight, imdim, solidangle = c.mapPoints(seed.points)
light  = l.illuminate(seed.points)
energy = seed.scatteredEnergy(lineofsight=lineofsight, lightvector=light,
                              solidangle=solidangle, wavelength=532e-9)
c.sensor.recordParticles(uv, energy, 532e-9, np.abs(imdim))

c.sensor.save("frame.tif")   # 16-bit TIFF
c.sensor.display("jet")
```

`scatteredEnergy` uses Mie scattering, so particle diameter, viewing angle and
polarization all change how bright each dot is.

## 8. Inspect

```python
env += c.virtualCameras(True)   # the camera as refracted/reflected by optics
System.plot(env)                # VTK; use mode="mpl" without VTK
```

## Laser safety

`l.traceReflections()` follows the beam and its reflections and colors the
rays by energy density. Rays below `l.safeEnergyDensity` (5e-3 J/m² by
default) are drawn white. Losses along the path are ignored, so the result
errs on the safe side. Control the resolution with `safetyTracingRays` and
`safetyTracingStrategy` (see the `Laser` docstring).
