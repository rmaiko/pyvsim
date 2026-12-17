"""A small tomographic measurement setup. All dimensions are in metres.

The tank's x axis is normal to the laser sheet, y is laser propagation after
the mirror, and z is vertical. Tank walls are separate glass solids with a
small air gap between each wall and the water volume.

Four 2048-square, 5.5 micrometre cameras view a 10 x 100 x 100 mm
measurement region through the front wall. Hollow-glass water tracers use
a reproducible 10 +/- 1 micrometre diameter distribution. The folded,
532 nm, 600 mJ sheet crosses the tank along y; a cylinder sits outside the field.
Each adapter tilt follows tan(tilt) = magnification * tan(view angle),
with the central focus refined by marginal rays through glass and water.
"""

import numpy as np
from scipy.optimize import brentq

from . import Library, Primitives, Scene, Toolbox


# Scene geometry, in metres, in the laboratory coordinate system.
TANK_SIZE = 0.30
TANK_CENTER = np.array([0.30, 0., 0.])
WALL_THICKNESS = 0.01
WALL_AIR_GAP = 0.0001
MEASUREMENT_SIZE = np.array([0.01, 0.10, 0.10])
MEASUREMENT_ORIGIN = TANK_CENTER - np.array([MEASUREMENT_SIZE[0] / 2, 0., 0.])
CAMERA_ARC_ANGLE = np.radians(30)
CAMERA_ARC_RADIUS = 1.0
SENSOR_RESOLUTION = 2048
SENSOR_PIXEL_SIZE = 5.5e-6
CAMERA_F_NUMBERS = (10.0, 5.6, 10.0, 5.6)
PARTICLE_DENSITY = 1.8e9
PARTICLE_DIAMETER_MEAN = 10e-6
PARTICLE_DIAMETER_STD = 1e-6
PARTICLE_INDEX = 1.52
PARTICLE_SEED = 0
WATER_INDEX = 1.333
LASER_PULSE_ENERGY = 0.60
CAMERA_OFFSETS = ((-1, 1), (1, 1), (-1, -1), (1, -1))
LASER_POSITION = np.array([-0.5, -0.65, 0.])
MIRROR_SIZE = np.array([0., 0.12, 0.12])
MIRROR_POSITION = np.array([TANK_CENTER[0], -0.65, 0.])
DUMP_SIZE = np.array([0., 0.15, 0.15])
DUMP_POSITION = np.array([TANK_CENTER[0], 0.4, 0.])
OBSTACLE_CENTER = np.array([0.40, 0.08, 0.])
OBSTACLE_RADIUS = 0.018
OBSTACLE_HALF_HEIGHT = 0.08
TABLE_SIZE = np.array([2.6, 1.8, 0.04])
TABLE_POSITION = np.array([-0.35, 0., -0.72])
POST_WIDTH = 0.025
RAIL_SIZE = np.array([0.25, 0.04, 0.025])
LASER_PEDESTAL_WIDTH = 0.20
SUPPORT_COLOR = [0.3, 0.32, 0.34]
BOX_POINTS = np.array([
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5],
    [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
    [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5],
    [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
])
BOX_TRIANGLES = np.array([
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
])


def showcaseScene():
    """Build the tank, measurement region, illumination and camera rig."""
    scene = Primitives.Assembly()
    scene.name = "Tomographic measurement"

    tank = Primitives.Assembly()
    tank.name = "Water tank"
    scene.append(tank)
    water = Primitives.Volume(np.full(3, TANK_SIZE))
    water.name = "Water"
    water.translate(TANK_CENTER - np.array([TANK_SIZE / 2, 0., 0.]))
    water.surfaceProperty = water.TRANSPARENT
    water.material = Library.IdealMaterial(WATER_INDEX)
    water.color = [0.4, 0.8, 0.95]
    water.opacity = 0.08
    tank.append(water)

    glass = Library.Glass()
    glass.fetchFromDB("Schott N-BK7 Borosilicate Crown Glass")
    # Separate closed walls avoid coincident refractive interfaces.
    walls = [
        ("Front glass", [WALL_THICKNESS, TANK_SIZE, TANK_SIZE],
         [TANK_CENTER[0] - TANK_SIZE/2 - WALL_AIR_GAP - WALL_THICKNESS/2, 0, 0]),
        ("Back glass", [WALL_THICKNESS, TANK_SIZE, TANK_SIZE],
         [TANK_CENTER[0] + TANK_SIZE/2 + WALL_AIR_GAP + WALL_THICKNESS/2, 0, 0]),
        ("Left glass", [TANK_SIZE, WALL_THICKNESS, TANK_SIZE],
         [TANK_CENTER[0], -TANK_SIZE/2 - WALL_AIR_GAP - WALL_THICKNESS/2, 0]),
        ("Right glass", [TANK_SIZE, WALL_THICKNESS, TANK_SIZE],
         [TANK_CENTER[0], TANK_SIZE/2 + WALL_AIR_GAP + WALL_THICKNESS/2, 0]),
        ("Bottom glass", [TANK_SIZE, TANK_SIZE, WALL_THICKNESS],
         [TANK_CENTER[0], 0, -TANK_SIZE/2 - WALL_AIR_GAP - WALL_THICKNESS/2]),
        ("Top glass", [TANK_SIZE, TANK_SIZE, WALL_THICKNESS],
         [TANK_CENTER[0], 0, TANK_SIZE/2 + WALL_AIR_GAP + WALL_THICKNESS/2]),
    ]
    for name, size, position in walls:
        wall = Primitives.Volume(np.array(size))
        wall.name = name
        wall.translate(np.array(position) - np.array([size[0]/2, 0., 0.]))
        wall.surfaceProperty = wall.TRANSPARENT
        wall.material = glass
        wall.color = [0.7, 0.9, 1.]
        wall.opacity = 0.16
        tank.append(wall)

    seeding = Toolbox.Seeding()
    seeding.name = "Measurement volume"
    seeding.volume.dimension = MEASUREMENT_SIZE.copy()
    seeding.translate(MEASUREMENT_ORIGIN)
    # Estimate 0.03 particles/pixel for the central field, using the
    # magnification and the 10 mm illuminated depth; validate with projections.
    seeding.density = PARTICLE_DENSITY
    seeding.randomSeed = PARTICLE_SEED
    seeding.diameterMean = PARTICLE_DIAMETER_MEAN
    seeding.diameterStd = PARTICLE_DIAMETER_STD
    seeding.particleIndex = PARTICLE_INDEX
    seeding.mediumIndex = WATER_INDEX
    seeding.seed()
    scene.append(seeding)

    cameras = Primitives.Assembly()
    cameras.name = "Tomographic cameras"
    scene.append(cameras)
    center = TANK_CENTER.copy()
    angle = CAMERA_ARC_ANGLE
    distance = CAMERA_ARC_RADIUS
    glass_thickness = WALL_THICKNESS
    water_depth = TANK_SIZE / 2
    glass_index = glass.refractiveIndex(532e-9)
    offsets = CAMERA_OFFSETS
    names = ("Camera 1 - top left", "Camera 2 - top right",
             "Camera 3 - bottom left", "Camera 4 - bottom right")
    for name, (y, z), aperture in zip(names, offsets, CAMERA_F_NUMBERS):
        camera = Toolbox.Camera()
        camera.name = name
        # Forward/backward scattering differs across the arc: balance the
        # exposure optically, without changing sensor gain or display limits.
        camera.lens.aperture = aperture
        camera.translate(center + distance * np.array(
            [-np.cos(angle), y*np.sin(angle)/np.sqrt(2),
             z*np.sin(angle)/np.sqrt(2)]))
        Scene._setSensor(index=0)(camera, SENSOR_RESOLUTION)
        Scene._setSensor(index=1)(camera, SENSOR_RESOLUTION)
        Scene._setSensor(pixelSize=True)(camera, SENSOR_PIXEL_SIZE)
        # A conserved transverse wavevector gives the chief ray through the
        # parallel air, glass, air-gap and water layers. Iterate from the
        # entrance pupil, which moves slightly as the focus ring is adjusted.
        Scene.aimAt(camera, center)
        for _ in range(4):
            pupil = camera.lens.E
            transverse = center[1:] - pupil[1:]
            radial = np.linalg.norm(transverse)
            # Include the air gap after the glass in the total air path.
            air_depth = TANK_CENTER[0] - TANK_SIZE/2 - glass_thickness - pupil[0]

            def displacement(sine):
                return (air_depth * sine / np.sqrt(1 - sine**2)
                        + glass_thickness * sine / np.sqrt(glass_index**2 - sine**2)
                        + water_depth * sine / np.sqrt(WATER_INDEX**2 - sine**2))

            sine = brentq(lambda value: displacement(value) - radial, 0, 0.99)
            direction = np.r_[np.sqrt(1 - sine**2), sine * transverse / radial]
            Scene.aimAt(camera, pupil + direction)
            # Tangential and sagittal focal distances differ at oblique
            # incidence. Use their mean as a practical compromise.
            tangent = (air_depth / (1 - sine**2)**1.5
                       + glass_thickness * glass_index**2 / (glass_index**2 - sine**2)**1.5
                       + water_depth * WATER_INDEX**2 / (WATER_INDEX**2 - sine**2)**1.5)
            sagittal = displacement(sine) / sine
            apparent = (tangent * (1 - sine**2) + sagittal) / 2
            camera.lens.focusingDistance = (apparent + camera.lens.H_fore_scalar
                                             - camera.lens.E_scalar
                                             + camera.lens.flangeFocalDistance)
        magnification = camera.lens.F / (apparent - camera.lens.F)
        tilt = np.arctan(magnification * np.tan(np.arcsin(sine)))
        axis = np.cross(camera.x, np.array([1., 0., 0.]))
        camera.setScheimpflugAngle(tilt, axis)
        cameras.append(camera)
        # Refine the central focus after tilting the adapter. The two
        # marginal-ray intersections differ slightly because of astigmatism.
        for _ in range(3):
            lens = camera.lens
            image_distance = np.dot(lens.H_aft - camera.sensor.origin, lens.x)
            object_distance = (lens.F * image_distance / (image_distance - lens.F)
                               + lens.H_fore_scalar - lens.E_scalar)
            focus_points, pupil_angles = camera._findFocusingPoint(
                lens.E + object_distance * lens.x)
            camera.lens.focusingDistance += center[0] - np.mean(focus_points[:, 0])

    illumination = Primitives.Assembly()
    illumination.name = "Laser illumination"
    scene.append(illumination)
    laser = Toolbox.Laser()
    laser.name = "Laser"
    laser.pulseEnergy = LASER_PULSE_ENERGY
    laser.translate(LASER_POSITION)
    laser.beamDiameter = 0.01
    laser.beamDivergence = np.array([0., 0.08])
    laser.usefulLength = np.array([1.31, 1.59])
    illumination.append(laser)
    mirror = Toolbox.Mirror()
    mirror.name = "45 degree mirror"
    mirror.dimension = MIRROR_SIZE.copy()
    mirror.rotate(-np.pi/4, np.array([0., 0., 1.]))
    mirror.translate(MIRROR_POSITION)
    illumination.append(mirror)
    dump = Toolbox.Dump()
    dump.name = "Beam dump"
    dump.dimension = DUMP_SIZE.copy()
    dump.rotate(np.pi/2, np.array([0., 0., 1.]))
    dump.translate(DUMP_POSITION)
    illumination.append(dump)

    # An opaque, capped triangulated cylinder, outside the measurement volume.
    cylinder = Primitives.Part()
    cylinder.name = "Flow obstacle"
    segments = 32
    theta = np.arange(segments) * (2 * np.pi / segments)
    ring = np.column_stack((OBSTACLE_CENTER[0] + OBSTACLE_RADIUS*np.cos(theta),
                            OBSTACLE_CENTER[1] + OBSTACLE_RADIUS*np.sin(theta)))
    cylinder.points = np.vstack((
        np.column_stack((ring, np.full(segments, -OBSTACLE_HALF_HEIGHT))),
        np.column_stack((ring, np.full(segments, OBSTACLE_HALF_HEIGHT))),
        [OBSTACLE_CENTER + [0., 0., -OBSTACLE_HALF_HEIGHT],
         OBSTACLE_CENTER + [0., 0., OBSTACLE_HALF_HEIGHT]],
    ))
    triangles = []
    for i in range(segments):
        j = (i + 1) % segments
        triangles.extend(((i, j, segments+j), (i, segments+j, segments+i),
                          (2*segments, j, i),
                          (2*segments+1, segments+i, segments+j)))
    cylinder.connectivity = np.array(triangles)
    cylinder.color = [0.35, 0.38, 0.4]
    cylinder.opacity = 1.
    scene.append(cylinder)

    support = Primitives.Assembly()
    support.name = "Optical table and camera supports"
    scene.append(support)
    structures = [("Optical table", TABLE_SIZE, TABLE_POSITION)]
    table_top = TABLE_POSITION[2] + TABLE_SIZE[2] / 2
    laser_bottom = LASER_POSITION[2] - laser.dimension[2] / 2
    structures.append(("Laser pedestal",
                       [laser.dimension[0], LASER_PEDESTAL_WIDTH,
                        laser_bottom - table_top],
                       [LASER_POSITION[0] - laser.dimension[0] / 2,
                        LASER_POSITION[1], (laser_bottom + table_top) / 2]))
    tank_bottom = -TANK_SIZE / 2 - WALL_AIR_GAP - WALL_THICKNESS
    structures.append(("Tank stand",
                       [TANK_SIZE, TANK_SIZE, tank_bottom - table_top],
                       [TANK_CENTER[0], TANK_CENTER[1],
                        (tank_bottom + table_top) / 2]))
    for name, position, size in (("Mirror post", MIRROR_POSITION, MIRROR_SIZE),
                                ("Dump post", DUMP_POSITION, DUMP_SIZE)):
        bottom = position[2] - size[2] / 2
        structures.append((name, [POST_WIDTH, POST_WIDTH, bottom - table_top],
                           [position[0], position[1], (bottom + table_top) / 2]))
    for index, camera in enumerate(cameras):
        position = camera.origin
        height = position[2] - table_top
        structures.append(("Camera post %d" % (index+1),
                           [POST_WIDTH, POST_WIDTH, height],
                           [position[0], position[1], table_top + height/2]))
        structures.append(("Camera rail %d" % (index+1),
                           RAIL_SIZE,
                           [position[0], position[1], TABLE_POSITION[2] + TABLE_SIZE[2]]))
    for name, size, position in structures:
        part = Primitives.Part()
        part.name = name
        part.points = BOX_POINTS * np.array(size) + np.array(position)
        part.connectivity = BOX_TRIANGLES.copy()
        part.color = SUPPORT_COLOR
        part.opacity = 1.
        support.append(part)
    return scene
