#!/usr/bin/env python3
"""Compare approximate cantilever plate modes with two cameras.

Run ``python examples/modes.py``; the images are saved in the current
directory.
The generated shapes are illustrative, not finite-element predictions or
measured modes.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")

import numpy as np

from pyvsim import Modes, Primitives, Toolbox


def plate_and_modes():
    """Make a vertical, clamped-at-bottom plate and unit-peak mode shapes."""
    height, width = 0.30, 0.18
    ny, nz = 13, 9
    y = np.linspace(-height / 2, height / 2, ny)
    z = np.linspace(-width / 2, width / 2, nz)
    yy, zz = np.meshgrid(y, z, indexing="ij")
    part = Primitives.Part()
    part.name = "Cantilever plate"
    part.points = np.column_stack((np.zeros(yy.size), yy.ravel(), zz.ravel()))
    triangles = []
    for i in range(ny - 1):
        for j in range(nz - 1):
            a = i * nz + j
            b = (i + 1) * nz + j
            triangles.extend(((a, b, b + 1), (a, b + 1, a + 1)))
    part.connectivity = np.asarray(triangles, dtype=int)

    # Polynomial approximations obey the clamped displacement condition.
    s = (part.points[:, 1] + height / 2) / height
    across = part.points[:, 2] / (width / 2)
    modes = np.zeros((3, len(part.points), 3))
    modes[0, :, 0] = s**2 * (3 - s) / 2
    modes[1, :, 0] = s * across
    modes[2, :, 2] = s**2 * (3 - s) / 2
    for mode in modes:
        mode /= np.max(np.linalg.norm(mode, axis=1))
    return part, {"modes": modes, "names": np.array(
        ["First bending", "Torsion", "In-plane bending"]
    )}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=".", help="directory for color maps")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    part, modes = plate_and_modes()
    environment = Primitives.Assembly()
    cameras = []
    for angle in (20, -35):
        theta = np.deg2rad(angle)
        pupil = 3 * np.array([np.cos(theta), 0, np.sin(theta)])
        camera = Toolbox.Camera()
        camera.name = "Camera {:+d} deg".format(angle)
        camera.lens.F = 0.05
        camera.lens.focusingDistance = 3.0
        camera.alignTo(-pupil, np.array([0., 1., 0.]))
        camera.translate(pupil - camera.lens.E)
        environment.append(camera)
        cameras.append(camera)

    # Mapping rays must reach the focus region without hitting the opaque plate.
    # Add it only afterward so observability includes surface occlusion.
    for camera in cameras:
        camera.initialize()
    environment.append(part)

    result = Modes.observability(cameras, part, modes, environment)
    print("Relative ranking for unit-peak approximate modes:")
    print(Modes.report(result))
    print("The noise floor is an external input; it depends on surface texture "
          "and the displacement estimator.")
    for path in Modes.plotMotion(result, part, directory=str(output)):
        print("Saved:", path)


if __name__ == "__main__":
    main()
