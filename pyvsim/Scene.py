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
UNITS = {"": 1, "mm": 1e3, "mrad": 1e3, "nm": 1e9, "J": 1, "1/mm³": 1e-9}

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


# Saving

def _toList(vector):
    # 12 significant digits: far below any physical tolerance, and it hides
    # rounding noise, so saving a loaded scene gives the same file
    return [float("%.12g" % v) for v in vector]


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
    print("Scene module is running ok")
