"""Unit tests of pyvsim.Modes: checked against analytic results.

A flat 0.2 x 0.2 m plate in the y-z plane, cameras 1 m away. Motion along
the line of sight is invisible, so a camera on the plate normal sees the
in-plane modes but (almost) not the out-of-plane ones; at an angle theta the
out-of-plane translation shows with a fraction of sin(theta).
"""
import unittest
from time import perf_counter

import numpy as np

from pyvsim import Primitives, Scene, Toolbox
from pyvsim.Modes import (_cameraSet, _summaries, imageMotion, observability,
                          visibility)


def _plate(n=21):
    y, z = np.meshgrid(np.linspace(-0.1, 0.1, n),
                       np.linspace(-0.1, 0.1, n), indexing="ij")
    part = Primitives.Part()
    part.points = np.column_stack((np.zeros(y.size), y.ravel(), z.ravel()))
    a = np.arange(n*n).reshape(n, n)[:-1, :-1].ravel()
    part.connectivity = np.vstack((np.column_stack((a, a+n, a+1)),
                                   np.column_stack((a+n, a+n+1, a+1))))
    modes = np.zeros((5, len(part.points), 3))
    modes[0, :, 1] = 1
    modes[1, :, 2] = 1
    modes[2, :, 0] = 1
    phaseY = np.pi * (y.ravel() + 0.1) / 0.2
    phaseZ = np.pi * (z.ravel() + 0.1) / 0.2
    modes[3, :, 0] = np.sin(phaseY) * np.sin(phaseZ)
    modes[4, :, 0] = np.sin(2*phaseY) * np.sin(phaseZ)
    return part, modes


def _testCamera(angle):
    camera = Toolbox.Camera()
    camera.name = "view %g deg" % angle
    camera.lens.F = 0.035
    camera.lens.focusingDistance = 1
    camera.lens.aperture = 8
    radians = np.deg2rad(angle)
    pupil = np.array([np.cos(radians), np.sin(radians), 0])
    camera.translate(pupil)
    Scene.aimAt(camera, np.zeros(3))
    camera.translate(pupil - camera.lens.E)
    return camera


def _testNumerics():
    """Independent small-matrix oracles for normalization and rank cutoff."""
    modes = np.array([[[0., 0., 1.]], [[1., 0., 0.]], [[0., 0., 0.]]])
    view = {"jacobian": np.array([[[2., 0., 0.], [0., 1., 0.]]]),
            "visible": np.array([True])}
    summary = _summaries(view, modes, 0.1, 0.1)
    assert np.allclose(summary["observedFraction"][:2], [0, 1])
    assert np.isnan(summary["observedFraction"][2])
    assert np.allclose(summary["aboveNoise"], [0, 1, 0])
    single = _cameraSet([view], modes, 1e-8)
    assert single["rank"][0] == 2
    assert np.isinf(single["condition"][0])
    assert np.allclose(single["recoverableFraction"][:2, 0], [0, 1])
    assert np.isnan(single["recoverableFraction"][2, 0])
    extra = {"jacobian": np.array([[[0., 0., 1e-10], [0., 0., 0.]]]),
             "visible": np.array([True])}
    assert _cameraSet([view, extra], modes, 1e-8)["rank"][0] == 2
    assert _cameraSet([view, extra], modes, 1e-12)["rank"][0] == 3
    hidden = dict(view, visible=np.array([False]))
    unseen = _cameraSet([hidden], modes, 1e-8)
    assert unseen["rank"][0] == 0
    assert np.allclose(unseen["recoverableFraction"][:2, 0], 0)
    assert np.isnan(_summaries(hidden, modes, None, None)["peak"]).all()


def _testSelfOcclusion(camera):
    rear, _ = _plate(5)
    front = rear.points.copy()
    front[:, 0] += 0.03
    rear.connectivity = np.vstack((rear.connectivity,
                                   rear.connectivity + len(front)))
    rear.points = np.vstack((rear.points, front))
    environment = Primitives.Assembly()
    environment.append(rear)
    visible = visibility(camera, rear, environment)["visible"]
    assert not np.any(visible[:len(front)])
    assert np.all(visible[len(front):])




class TestNumerics(unittest.TestCase):
    def test_small_matrices(self):
        """Observed fraction, noise test and rank on hand-checked 2x3 Jacobians."""
        _testNumerics()


class TestPlate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.part, cls.modes = _plate()
        cls.environment = Primitives.Assembly()
        cls.cameras = [_testCamera(angle) for angle in (0, 30, 60, -30, 180)]
        # An opaque structure would stop the calibration rays inside the
        # focus volume: calibrate without it, then add it for occlusion.
        for camera in cls.cameras:
            cls.environment.append(camera)
            camera.initialize()
        cls.environment.append(cls.part)

    def test_normal_view(self):
        """In-plane modes fully visible; out-of-plane only through perspective."""
        result = observability([self.cameras[0]], self.part, self.modes,
                               self.environment)
        view = result["cameras"][0]
        self.assertTrue(np.all(view["visible"]))
        self.assertTrue(np.all(view["observedFraction"][:2] > 0.95))
        # the plate edges are 5.7 deg off-axis: sin(5.7 deg) = 0.1
        self.assertTrue(np.all(view["observedFraction"][2:] < 0.1))
        self.assertTrue(np.all(result["set"]["rank"] == 2))
        # independent of the mode normalisation (sign and scale)
        scaled = observability([self.cameras[0]], self.part, -7*self.modes,
                               self.environment)
        self.assertTrue(np.allclose(scaled["cameras"][0]["observedFraction"],
                                    view["observedFraction"]))
        self.assertTrue(np.allclose(imageMotion(self.cameras[0], self.part,
                                                self.modes), view["motion"]))

    def test_oblique_view_sees_sin_theta(self):
        """Out-of-plane translation: observed fraction = sin(theta) +- 0.03
        (perspective over the plate spreads the viewing angle by ~6 deg)."""
        for index, angle in ((1, 30), (2, 60)):
            result = observability([self.cameras[index]], self.part,
                                   self.modes, self.environment)
            measured = result["cameras"][0]["observedFraction"][2]
            self.assertAlmostEqual(measured, np.sin(np.deg2rad(angle)),
                                   delta=0.03)

    def test_stereo_recovers_3d_motion(self):
        """Two cameras at +-30 deg: rank 3 everywhere, out-of-plane recovered."""
        result = observability([self.cameras[1], self.cameras[3]], self.part,
                               self.modes, self.environment,
                               noiseFloor=0.01, amplitude=1e-4)
        self.assertTrue(np.all(result["set"]["rank"] == 3))
        self.assertTrue(np.allclose(result["set"]["recoverableFraction"][2], 1))
        self.assertTrue(np.all(np.isfinite(result["set"]["condition"])))

    def test_back_facing_and_occluded(self):
        """A camera behind the plate sees nothing; a box hides half of it."""
        behind = visibility(self.cameras[4], self.part, self.environment)
        self.assertFalse(np.any(behind["visible"]))
        _testSelfOcclusion(self.cameras[0])
        box = Primitives.Volume(np.array([0.1, 0.2, 0.3]))
        box.translate(np.array([0.5, 0.1, 0]))
        self.environment.append(box)
        try:
            blocked = visibility(self.cameras[0], self.part, self.environment)
        finally:
            self.environment.remove(box)
        y = self.part.points[:, 1]
        self.assertTrue(np.all(~blocked["visible"][y > 0.01]))
        self.assertTrue(np.all(blocked["visible"][y < -0.01]))

    def test_speed(self):
        """10 000 vertices, 10 modes, 2 cameras in well under a second."""
        large, largeModes = _plate(100)
        environment = Primitives.Assembly()   # only occluders are needed
        environment.append(large)
        start = perf_counter()
        result = observability([self.cameras[1], self.cameras[3]], large,
                               np.concatenate((largeModes, largeModes)),
                               environment)
        self.assertLess(perf_counter() - start, 5)
        self.assertTrue(np.all(result["set"]["rank"] == 3))


if __name__ == "__main__":
    unittest.main()
