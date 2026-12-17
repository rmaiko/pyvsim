"""
.. module :: Scene
    :platform: Unix, Windows
    :synopsis: Editable parameters of components, and the JSON scene format

This module describes, for each kind of component, which parameters a user
can edit (with units and choices), and saves or loads a scene tree as a
small human-readable JSON file::

    import pyvsim.Scene
    pyvsim.Scene.save(scene, "tank.json")
    scene = pyvsim.Scene.load("tank.json")

Values in files and in the Param getters/setters are SI (metres, joules,
radians, per cubic metre). Param.unit and UNITS say how to show them.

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
import json
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from . import Library, Primitives, Toolbox

FORMAT_VERSION = 1

#: Display unit -> factor from SI
UNITS = {"": 1, "mm": 1e3, "mrad": 1e3, "nm": 1e9, "J": 1, "1/mm³": 1e-9,
         "deg": 180 / np.pi, "px": 1, "µm": 1e6}

#: Component types a scene file may hold, by the name written in the file
TYPES = {cls.__name__: cls for cls in [
    Primitives.Assembly, Primitives.Part, Primitives.Volume, Primitives.Plane,
    Toolbox.Mirror, Toolbox.Dump, Toolbox.Camera, Toolbox.Laser,
    Toolbox.Seeding, Toolbox.CalibrationPlate]}

#: Fixed sub-components shown and edited, but never moved, on their own
SUBCOMPONENTS = {Toolbox.Camera: ["lens"]}

CONSTANT_INDEX = "Constant index"
SURFACES = [Primitives.Component.OPAQUE, Primitives.Component.TRANSPARENT,
            Primitives.Component.MIRROR, Primitives.Component.DUMP]


@dataclass
class Param:
    """
    An editable parameter. get and set work in SI units; unit names the
    display unit (a key of UNITS), or is "choice" for a list of strings
    given by items().
    """
    key: str
    label: str
    unit: str
    get: Callable
    set: Callable
    step: float = 1
    items: Optional[Callable] = None
    when: Optional[Callable] = None


def _setItem(attribute, index):
    """Setter for one entry of an array attribute (assigned whole, so the
    property setters that clear traced data run)"""
    def setter(obj, value):
        array = np.array(getattr(obj, attribute), dtype=float)
        array[index] = value
        setattr(obj, attribute, array)
    return setter


def _setAttribute(attribute):
    return lambda obj, value: setattr(obj, attribute, value)


def _materialNames():
    return ([CONSTANT_INDEX] + Library.Glass().listDB() +
            Library.Plastic().listDB())


def _getMaterial(part):
    if isinstance(part.material, Library.IdealMaterial):
        return CONSTANT_INDEX
    return part.material.name


def _setMaterial(part, name):
    if name == CONSTANT_INDEX:
        if not isinstance(part.material, Library.IdealMaterial):
            part.material = Library.IdealMaterial()
        return
    for cls in (Library.Glass, Library.Plastic):
        material = cls()
        if name in material.listDB():
            material.fetchFromDB(name)
            part.material = material
            return
    raise KeyError("No material %r in the library" % name)


def _setRefractiveIndex(part, value):
    part.material.value = value


def _setLens(lens, name):
    lens.fetchFromDB(name)


def _setSeedingSize(index):
    def setter(seeding, value):
        _setItem("dimension", index)(seeding.volume, value)
    return setter


_PART = [
    Param("surface", "Surface", "choice",
          lambda p: p.surfaceProperty, _setAttribute("surfaceProperty"),
          items=lambda: SURFACES),
    Param("material", "Material", "choice", _getMaterial, _setMaterial,
          items=_materialNames),
    Param("n", "Refractive index", "", lambda p: p.material.value,
          _setRefractiveIndex, 0.01,
          when=lambda p: isinstance(p.material, Library.IdealMaterial)),
]

#: Editable parameters, by class; a component gets those of every class it
#: is an instance of, in this order (sizes first, so a loaded part is sized
#: before it is moved)
PARAMETERS = [
    (Primitives.Volume, [
        Param("depth", "Depth (x)", "mm", lambda v: v.dimension[0],
              _setItem("dimension", 0), 1),
        Param("width", "Width (y)", "mm", lambda v: v.dimension[1],
              _setItem("dimension", 1), 1),
        Param("height", "Height (z)", "mm", lambda v: v.dimension[2],
              _setItem("dimension", 2), 1),
    ]),
    (Primitives.Plane, [
        Param("width", "Width (y)", "mm", lambda v: v.dimension[1],
              _setItem("dimension", 1), 1),
        Param("height", "Height (z)", "mm", lambda v: v.dimension[2],
              _setItem("dimension", 2), 1),
    ]),
    (Primitives.Part, _PART),
]

#: A lens is a Part, but only these apply to it
LENS = [
        Param("model", "Lens model", "choice", lambda l: l.name, _setLens,
              items=lambda: Toolbox.Lens().listDB()),
        Param("focus", "Focus distance", "mm",
              lambda l: l.focusingDistance,
              _setAttribute("focusingDistance"), 10),
        Param("aperture", "Aperture (f-number)", "", lambda l: l.aperture,
              _setAttribute("aperture"), 0.1),
]

PARAMETERS += [
    (Toolbox.Laser, [
        Param("energy", "Pulse energy", "J", lambda l: l.pulseEnergy,
              _setAttribute("pulseEnergy"), 0.1),
        Param("wavelength", "Wavelength", "nm", lambda l: l.wavelength,
              _setAttribute("wavelength"), 1),
        Param("diameter", "Beam diameter", "mm", lambda l: l.beamDiameter,
              _setAttribute("beamDiameter"), 1),
        Param("thickness", "Sheet thickness divergence", "mrad",
              lambda l: l.beamDivergence[0],
              _setItem("beamDivergence", 0), 0.1),
        Param("spread", "Sheet spread divergence", "mrad",
              lambda l: l.beamDivergence[1],
              _setItem("beamDivergence", 1), 1),
        Param("usefulStart", "Measurement region start", "mm",
              lambda l: l.usefulLength[0], _setItem("usefulLength", 0), 10),
        Param("usefulEnd", "Measurement region end", "mm",
              lambda l: l.usefulLength[1], _setItem("usefulLength", 1), 10),
    ]),
]

def _scheimpflugAxisAngle(camera):
    """Direction of the tilt axis in the camera's y-z plane, from y towards z"""
    local = camera._scheimpflugAxis
    return float(np.arctan2(local[2], local[1]))


def _setScheimpflug(camera, angle=None, axisAngle=None):
    angle = camera.scheimpflugAngle if angle is None else angle
    axisAngle = _scheimpflugAxisAngle(camera) if axisAngle is None else axisAngle
    camera.setScheimpflugAngle(0, camera.y)  # untilted, so y and z are the body's
    camera.setScheimpflugAngle(angle, np.cos(axisAngle) * camera.y +
                                      np.sin(axisAngle) * camera.z)


def _setSensor(index=None, pixelSize=None):
    """Sets the sensor resolution (rows, columns) or its (square) pixel
    size, keeping the sensor's physical size equal to resolution x pixel"""
    def apply(camera, value):
        sensor = camera.sensor
        if index is not None:
            if value < 1 or value != int(value):
                raise ValueError("Resolution must be a positive whole number")
            sensor.resolution = np.array(sensor.resolution)
            sensor.resolution[index] = int(value)
        else:
            if value <= 0:
                raise ValueError("Pixel size must be positive")
            sensor.pixelSize = np.array([value, value])
        sensor.dimension = np.array([0, sensor.resolution[0] * sensor.pixelSize[0],
                                     sensor.resolution[1] * sensor.pixelSize[1]])
    return apply


PARAMETERS += [
    (Toolbox.Camera, [
        Param("rows", "Sensor rows", "px", lambda c: c.sensor.resolution[0],
              _setSensor(index=0), 1),
        Param("columns", "Sensor columns", "px", lambda c: c.sensor.resolution[1],
              _setSensor(index=1), 1),
        Param("pixel", "Pixel size", "µm", lambda c: c.sensor.pixelSize[0],
              _setSensor(pixelSize=True), 0.1),
        Param("scheimpflugAxis", "Scheimpflug axis direction (from y to z)", "deg",
              _scheimpflugAxisAngle,
              lambda c, v: _setScheimpflug(c, axisAngle=v), 5),
        Param("scheimpflug", "Scheimpflug angle", "deg",
              lambda c: c.scheimpflugAngle,
              lambda c, v: _setScheimpflug(c, angle=v), 0.5),
    ]),
]

#: Seeding regions (not calibration plates) are sized and re-seeded
SEEDING = [
    Param("depth", "Region depth (x)", "mm",
          lambda s: s.volume.dimension[0], _setSeedingSize(0), 1),
    Param("width", "Region width (y)", "mm",
          lambda s: s.volume.dimension[1], _setSeedingSize(1), 1),
    Param("height", "Region height (z)", "mm",
          lambda s: s.volume.dimension[2], _setSeedingSize(2), 1),
    Param("density", "Particle density", "1/mm³", lambda s: s.density,
          _setAttribute("density"), 1),
    Param("diameterMean", "Particle diameter (0: oil droplets, ~1 µm)", "µm",
          lambda s: s.diameterMean, _setAttribute("diameterMean"), 0.1),
    Param("diameterStd", "Particle diameter std. deviation", "µm",
          lambda s: s.diameterStd, _setAttribute("diameterStd"), 0.1),
    Param("particleIndex", "Particle refractive index", "",
          lambda s: s.particleIndex, _setAttribute("particleIndex"), 0.01),
    Param("mediumIndex", "Medium refractive index", "",
          lambda s: s.mediumIndex, _setAttribute("mediumIndex"), 0.01),
    Param("randomSeed", "Random seed", "", lambda s: s.randomSeed,
          lambda s, v: setattr(s, "randomSeed", int(v)), 1),
]


def parameters(obj):
    """
    Returns the Params that apply to a component (position excluded),
    dropping those whose `when` condition is false.
    """
    if type(obj) is Toolbox.Seeding:
        params = list(SEEDING)
    elif isinstance(obj, Toolbox.Lens):
        params = list(LENS)
    else:
        params, seen = [], set()
        for cls, specs in PARAMETERS:
            if isinstance(obj, cls):
                for p in specs:
                    if p.key not in seen:
                        params.append(p)
                        seen.add(p.key)
    return [p for p in params if p.when is None or p.when(obj)]


def refresh(obj):
    """
    Call after setting a component's parameters: rebuilds what they derive
    (a seeding region is re-seeded, once, after all its values are set).
    """
    if type(obj) is Toolbox.Seeding:
        obj.seed()


def isGroup(obj):
    """True for a plain Assembly, whose items are components of the scene"""
    return type(obj) is Primitives.Assembly


def components(assembly):
    """
    Walks the scene tree: yields every component, descending into groups
    but not into the internals of cameras, lasers, etc.
    """
    for item in assembly.items:
        yield item
        if isGroup(item):
            yield from components(item)


def orientation(obj):
    """Return yaw, pitch and roll in radians for Rz(yaw) Ry(pitch) Rx(roll).

    At gimbal lock roll is zero and yaw represents the remaining rotation.
    """
    x, y, z = obj.x, obj.y, obj.z
    pitch = np.arctan2(-x[2], np.hypot(x[0], x[1]))
    if np.hypot(x[0], x[1]) < 1e-10:
        return (np.arctan2(-y[0], y[1]), pitch, 0.)
    return (np.arctan2(x[1], x[0]), pitch, np.arctan2(y[2], z[2]))


def setOrientation(obj, yaw, pitch, roll):
    """Set absolute yaw, pitch and roll in radians, rotating about the origin."""
    angles = np.asarray([yaw, pitch, roll], dtype=float)
    if angles.shape != (3,) or not np.all(np.isfinite(angles)):
        raise ValueError("Orientation must contain three finite angles")
    yaw, pitch, roll = angles
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    x = np.array([cy * cp, sy * cp, -sp])
    y = np.array([cy * sp * sr - sy * cr,
                  sy * sp * sr + cy * cr, cp * sr])
    obj.alignTo(x, y)


def center(obj):
    """Return the mean part center in world coordinates, or the origin."""
    if isinstance(obj, Toolbox.Seeding):
        return center(obj.volume)
    if isinstance(obj, Primitives.Part):
        if obj.points is not None and np.size(obj.points):
            return np.mean(obj.points, axis=0)
    elif isinstance(obj, Primitives.Assembly):
        def partCenters(assembly):
            for item in assembly.items:
                if isinstance(item, Primitives.Part):
                    yield center(item)
                elif isinstance(item, Primitives.Assembly):
                    yield from partCenters(item)
        centers = list(partCenters(obj))
        if centers:
            return np.mean(centers, axis=0)
    return np.array(obj.origin, dtype=float)


def aimAt(obj, target):
    """Point local +x at a world target, preserving local +y where possible."""
    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        raise ValueError("Target must contain three finite coordinates")
    if np.allclose(target, center(obj), rtol=0, atol=1e-12):
        raise ValueError("Target must differ from the component center and origin")
    direction = target - obj.origin
    length = np.linalg.norm(direction)
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError("Target must differ from the component center and origin")
    x = direction / length
    y = obj.y - np.dot(obj.y, x) * x
    length = np.linalg.norm(y)
    if length < 1e-10:
        y = obj.z - np.dot(obj.z, x) * x
    # Remove cancellation residue before normalizing a nearly parallel projection.
    y = y - np.dot(y, x) * x
    y = y / np.linalg.norm(y)
    obj.alignTo(x, y)


# Saving

def _toList(vector):
    # Positions (m) and unit axes to 1e-10: far below any physical tolerance
    # (0.1 nm), and it hides rounding noise, so saving a loaded scene gives
    # the same file
    return [round(float(v), 10) + 0.0 for v in vector]  # + 0.0: no "-0.0"


def toDict(obj):
    """Describes a component (and, for a group, its contents) as a dict"""
    name = type(obj).__name__
    if name not in TYPES:
        raise ValueError("Cannot save a %s (%s) in a scene file" %
                         (name, obj.name))
    data = {"type": name, "name": obj.name,
            "origin": _toList(obj.origin),
            "x": _toList(obj.x), "y": _toList(obj.y)}
    data["parameters"] = {p.key: p.get(obj) for p in parameters(obj)}
    for attribute in SUBCOMPONENTS.get(type(obj), []):
        sub = getattr(obj, attribute)
        data[attribute] = {p.key: p.get(sub) for p in parameters(sub)}
    if type(obj) is Primitives.Part:
        # A free-form part (e.g. read from STL): its mesh, in world coordinates
        data["mesh"] = {"points": obj.points.tolist(),
                        "connectivity": obj.connectivity.tolist()}
    if isGroup(obj):
        data["components"] = [toDict(item) for item in obj.items]
    return data


def dumps(scene):
    """Returns the JSON text of a scene (a root Assembly)"""
    return json.dumps({"pyvsim_scene": FORMAT_VERSION,
                       "units": "SI: metres, joules, radians, per cubic metre",
                       "components": [toDict(item) for item in scene.items]},
                      indent=2, default=_jsonDefault) + "\n"


def _jsonDefault(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("Cannot write %r to a scene file" % (value,))


def save(scene, filename):
    with open(filename, "w") as f:
        f.write(dumps(scene))


# Loading

def _apply(obj, values):
    """Applies saved parameter values; the order of parameters(obj) matters
    (e.g. a material before its refractive index), so it is re-read after
    each value, as a value may make others apply"""
    done = set()
    while True:
        pending = [p for p in parameters(obj)
                   if p.key in values and p.key not in done]
        if not pending:
            return
        p = pending[0]
        p.set(obj, values[p.key])
        done.add(p.key)


def fromDict(data):
    """Builds a component (and, for a group, its contents) from a dict"""
    if data["type"] not in TYPES:
        raise ValueError("Unknown component type %r (known: %s)" %
                         (data["type"], ", ".join(sorted(TYPES))))
    obj = TYPES[data["type"]]()
    obj.name = data["name"]
    if "mesh" in data:
        obj.points = np.array(data["mesh"]["points"], dtype=float)
        obj.connectivity = np.array(data["mesh"]["connectivity"], dtype=int)
        obj._origin = np.array(data["origin"], dtype=float)
        obj._x = np.array(data["x"], dtype=float)
        obj._y = np.array(data["y"], dtype=float)
        obj._z = np.cross(obj._x, obj._y)
        obj.clearData()
        _apply(obj, data.get("parameters", {}))
        return obj
    _apply(obj, data.get("parameters", {}))
    refresh(obj)
    for attribute in SUBCOMPONENTS.get(type(obj), []):
        if attribute in data:
            _apply(getattr(obj, attribute), data[attribute])
    x, y = np.array(data["x"], dtype=float), np.array(data["y"], dtype=float)
    if not (np.allclose(x, obj.x) and np.allclose(y, obj.y)):
        obj.alignTo(x, y)
    obj.translate(np.array(data["origin"], dtype=float) - obj.origin)
    for item in data.get("components", []):
        obj.append(fromDict(item))
    return obj


def loads(text):
    """Builds a scene (a root Assembly) from JSON text"""
    data = json.loads(text)
    if data.get("pyvsim_scene") != FORMAT_VERSION:
        raise ValueError("Not a pyvsim scene file (version %d)" %
                         FORMAT_VERSION)
    scene = Primitives.Assembly()
    for item in data["components"]:
        scene.append(fromDict(item))
    return scene


def load(filename):
    with open(filename) as f:
        return loads(f.read())


if __name__ == "__main__":
    # Round-trip checks. Run with: python -m pyvsim.Scene
    from . import gui

    def poses(scene):
        return [(c.name, type(c).__name__, np.round(c.origin, 9).tolist(),
                 np.round(c.x, 9).tolist(), np.round(c.y, 9).tolist())
                for c in components(scene)]

    def values(scene):
        return [(c.name, {p.key: p.get(c) for p in parameters(c)})
                for c in components(scene)]

    scene = gui.defaultScene()
    laser = [c for c in components(scene) if isinstance(c, Toolbox.Laser)][0]
    laser.beamDiameter = 0.008
    tank = Primitives.Volume()
    tank.name = "Tank"
    tank.dimension = np.array([0.2, 0.3, 0.1])
    _setMaterial(tank, "Schott N-BK7 Borosilicate Crown Glass")
    tank.rotate(0.4, np.array([0, 1, 0]))
    tank.translate(np.array([0.1, -0.2, 0.3]))
    group = Primitives.Assembly()
    group.name = "Optics"
    group.append(tank)
    scene.append(group)

    text = dumps(scene)
    again = loads(text)
    assert poses(again) == poses(scene), "poses differ after loading"
    assert str(values(again)) == str(values(scene)), "values differ"
    assert dumps(again) == text, "saving a loaded scene changes the file"
    loadedTank = [c for c in components(again) if c.name == "Tank"][0]
    assert np.allclose(loadedTank.points, tank.points), "tank mesh moved"
    assert isinstance(loadedTank.material, Library.Glass)

    # A loaded scene traces and renders like the original
    gui.retrace(scene)
    gui.retrace(again)
    a, _ = gui.renderImage(scene)
    b, _ = gui.renderImage(again)
    assert abs(a.mean() - b.mean()) / a.mean() < 0.05, (a.mean(), b.mean())

    try:
        loads('{"pyvsim_scene": 1, "components": [{"type": "Spaceship"}]}')
        raise AssertionError("unknown type must raise ValueError")
    except ValueError:
        pass

    # Orientation, aiming and geometric centers
    part = Primitives.Volume()
    for angles in ([0.2, -0.3, 0.4], [0.7, np.pi / 2, -0.5],
                   [-0.6, -np.pi / 2, 0.9]):
        setOrientation(part, *angles)
        basis = np.array([part.x, part.y, part.z])
        recovered = orientation(part)
        if abs(abs(angles[1]) - np.pi / 2) < 1e-10:
            assert recovered[2] == 0
        other = Primitives.Volume()
        setOrientation(other, *recovered)
        assert np.allclose([other.x, other.y, other.z], basis)
    random = np.random.default_rng(42)
    for _ in range(100):
        angles = random.uniform([-np.pi, -np.deg2rad(89), -np.pi],
                                [np.pi, np.deg2rad(89), np.pi])
        setOrientation(part, *angles)
        assert np.allclose(orientation(part), angles, atol=1e-7)
        basis = np.array([part.x, part.y, part.z])
        assert np.allclose(basis @ basis.T, np.eye(3))
    tiny = Primitives.Volume()
    setOrientation(tiny, 1e-6, 0, 0)  # alignTo ignores turns below 1e-8
    assert np.allclose(tiny.x, [np.cos(1e-6), np.sin(1e-6), 0],
                       rtol=0, atol=1e-12)
    for offset in (1e-9, 1e-11):
        setOrientation(tiny, 0.3, -0.4, 0.7)
        oldZ = tiny.z.copy()
        target = tiny.origin + tiny.y + offset * tiny.x
        direction = target - tiny.origin
        direction /= np.linalg.norm(direction)
        aimAt(tiny, target)
        assert np.dot(tiny.x, direction) > 0.99999
        assert abs(np.dot(tiny.x, tiny.y)) < 1e-12
        if offset < 1e-10:
            assert np.dot(tiny.y, oldZ) > 0.99999
    small = Primitives.Volume()
    small.translate(np.array([1., 2., 3.]))
    origin = small.origin.copy()
    points = small.points.copy()
    for degrees in (0.1, 0.11, 0.01, 0.0, -0.01):
        angle = np.deg2rad(degrees)
        setOrientation(small, angle, 0, 0)
        assert np.allclose(small.x, [np.cos(angle), np.sin(angle), 0])
        assert np.allclose(small.y, [-np.sin(angle), np.cos(angle), 0])
        assert np.allclose(small.origin, origin)
        assert small.points.shape == points.shape
        assert np.allclose(np.linalg.norm(small.points - origin, axis=1),
                           np.linalg.norm(points - origin, axis=1))
    angle = np.deg2rad(0.1)
    target = origin + np.array([np.cos(angle), np.sin(angle), 0])
    aimAt(small, target)
    assert np.allclose(small.x, target - origin)
    assert np.allclose(small.origin, origin)
    assert small.points.shape == points.shape
    basis = np.array([part.x, part.y, part.z])
    aimAt(part, part.origin + part.y)
    assert np.allclose(part.x, basis[1])
    assert np.allclose(part.y, basis[2])
    assert np.allclose(np.dot(part.x, part.y), 0)
    assert np.allclose(center(part), np.mean(part.points, axis=0))
    empty = Primitives.Part()
    empty._origin = np.array([1., 2., 3.])
    assert np.allclose(center(empty), empty.origin)
    group = Primitives.Assembly()
    group.append(empty)
    group.append(part)
    assert np.allclose(center(group), (center(empty) + center(part)) / 2)
    seed = Toolbox.Seeding()
    assert np.allclose(center(seed), center(seed.volume))
    for invalid in (np.nan, np.inf, -np.inf):
        try:
            setOrientation(part, invalid, 0, 0)
            raise AssertionError("invalid orientation must raise ValueError")
        except ValueError:
            pass
    for invalid in ([np.nan, 0, 0], [np.inf, 0, 0], [1, 2]):
        try:
            aimAt(part, invalid)
            raise AssertionError("invalid target must raise ValueError")
        except ValueError:
            pass
    try:
        aimAt(part, part.origin)
        raise AssertionError("zero direction must raise ValueError")
    except ValueError:
        pass

    default = gui.defaultScene()
    for component in components(default):
        def partPoints(obj):
            if isinstance(obj, Primitives.Part):
                return [obj.points.copy()]
            if isinstance(obj, Primitives.Assembly):
                return [points for item in obj.items for points in partPoints(item)]
            return []
        origin = component.origin.copy()
        basis = np.array([component.x, component.y, component.z])
        points = partPoints(component)
        setOrientation(component, *np.radians(np.degrees(orientation(component))))
        assert np.array_equal(component.origin, origin)
        assert np.array_equal([component.x, component.y, component.z], basis)
        assert all(np.array_equal(a, b) for a, b in zip(points, partPoints(component)))
    camera = next(c for c in components(default) if isinstance(c, Toolbox.Camera))
    plate = next(c for c in components(default)
                 if isinstance(c, Toolbox.CalibrationPlate))
    assert not np.allclose(center(camera), camera.origin)
    try:
        aimAt(camera, center(camera))
        raise AssertionError("own center must raise ValueError")
    except ValueError:
        pass
    direction = center(plate) - camera.origin
    direction /= np.linalg.norm(direction)
    aimAt(camera, center(plate))
    assert np.dot(camera.x, direction) > 0.99999
    assert abs(np.dot(camera.x, camera.y)) < 1e-10
    # Scheimpflug tilt survives a round trip, and setting it is absolute
    tilted = Toolbox.Camera()
    tilted.name = "Tilted"
    tilted.rotate(0.3, np.array([0, 0, 1.]))
    _setScheimpflug(tilted, np.radians(4), np.radians(90))
    _setScheimpflug(tilted, np.radians(5), np.radians(-130))  # mixed axis
    _setSensor(index=1)(tilted, 800)
    _setSensor(pixelSize=True)(tilted, 5.5e-6)
    body = tilted.x.copy()
    lensAxis = tilted.lens.x.copy()
    assert abs(np.degrees(np.arccos(np.dot(body, lensAxis))) - 5) < 1e-6
    holder = Primitives.Assembly()
    holder.append(tilted)
    again = loads(dumps(holder)).items[0]
    assert np.isclose(again.scheimpflugAngle, np.radians(5))
    assert np.allclose(again.scheimpflugAxis, tilted.scheimpflugAxis)
    assert list(again.sensor.resolution) == [1200, 800]
    assert np.allclose(again.sensor.dimension, [0, 1200 * 5.5e-6, 800 * 5.5e-6])
    assert np.allclose(again.x, body) and np.allclose(again.lens.x, lensAxis)
    assert np.allclose(again.origin, tilted.origin)
    assert dumps(loads(dumps(holder))) == dumps(holder)
    # Seeding is reproducible: same file, same particles
    cloud = Toolbox.Seeding()
    cloud.name = "Water seeding"
    cloud.volume.dimension = np.array([0.002, 0.01, 0.01])
    cloud.density = 1e11
    cloud.diameterMean, cloud.diameterStd = 10e-6, 1e-6
    cloud.particleIndex, cloud.mediumIndex, cloud.randomSeed = 1.52, 1.333, 7
    refresh(cloud)
    box = Primitives.Assembly()
    box.append(cloud)
    reloaded = loads(dumps(box)).items[0]
    assert np.allclose(reloaded.points, cloud.points)
    assert np.allclose(reloaded.diameters, cloud.diameters)
    assert reloaded.mediumIndex == 1.333 and reloaded.randomSeed == 7
    print("Scene module is running ok")
