"""Linear mode observability using initialized cameras' traced DLT mappings.

Coordinates and modal amplitude q are in metres. Mode vectors are dimensionless;
peak/RMS comparisons require a common normalization. Visibility uses straight
segments to the entrance pupil, as opposed to reconstructing refracted paths.
Blur is reported, not used as a visibility or noise threshold.
"""

from pathlib import Path

import numpy as np

from . import Primitives


def _checkModes(modes, nvertices):
    modes = np.asarray(modes, dtype=float)
    if (modes.ndim != 3 or modes.shape[1:] != (nvertices, 3)
            or modes.shape[0] == 0 or not np.all(np.isfinite(modes))):
        raise ValueError("modes must be finite (n_modes, n_vertices, 3)")
    return modes


def readModes(filename, part=None):
    """Read an NPZ without pickle; optionally verify its vertex count now.

    Vertex ordering must match the Part exactly (including duplicate STL
    vertices). No position matching, welding, rotation or normalization is done.
    Pass the returned dictionary directly to observability.
    """
    with np.load(filename, allow_pickle=False) as data:
        modes = np.array(data["modes"], dtype=float)
        if modes.ndim != 3:
            raise ValueError("modes must have three dimensions")
        nvertices = len(part.points) if part is not None else modes.shape[1]
        result = {"modes": _checkModes(modes, nvertices)}
        for key in ("names", "frequencies"):
            if key in data:
                values = np.array(data[key])
                if values.shape != (len(modes),):
                    raise ValueError(key + " must have one entry per mode")
                if key == "frequencies":
                    values = values.astype(float)
                    if not np.all(np.isfinite(values)) or np.any(values < 0):
                        raise ValueError("frequencies must be finite and nonnegative")
                else:
                    values = values.astype(str)
                result[key] = values
    return result


def _vertexNormals(part):
    """Unit normals from incident triangle cross products (area weighting)."""
    points = np.asarray(part.points)
    triangles = np.asarray(part.connectivity)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) == 0
            or not np.all(np.isfinite(points))):
        raise ValueError("Part must have finite (n_vertices, 3) points")
    if (triangles.ndim != 2 or triangles.shape[1] != 3
            or not np.issubdtype(triangles.dtype, np.integer)
            or len(triangles) == 0 or np.any(triangles < 0)
            or np.any(triangles >= len(points))):
        raise ValueError("Part must have valid triangle connectivity")
    a, b, c = points[triangles].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    normals = np.zeros_like(points, dtype=float)
    for column in triangles.T:
        np.add.at(normals, column, cross)
    lengths = np.linalg.norm(normals, axis=1)
    np.divide(normals, lengths[:, None], out=normals,
              where=lengths[:, None] > 0)
    return normals


def _mapping(camera, part):
    uv, depth, derivatives, _, blur, _ = camera.mapPoints(part.points)
    # Sensor pixelSize is (row, column); mapPoints returns (u, v).
    pixel = np.asarray(camera.sensor.pixelSize, dtype=float)[::-1]
    if (pixel.shape != (2,) or not np.all(np.isfinite(pixel))
            or np.any(pixel <= 0)):
        raise ValueError("Sensor pixel sizes must be finite and positive")
    jacobian = derivatives.reshape(-1, 2, 3) / pixel[None, :, None]
    sensor = camera.sensor.sensorToParametric(uv)
    inside = (np.all(np.isfinite(uv), axis=1)
              & np.all(np.isfinite(jacobian), axis=(1, 2))
              & (depth > 0) & np.all(np.abs(sensor) <= 1, axis=1))
    # A circular spot has different pixel diameters for rectangular pixels.
    return {"sensor": uv / pixel, "jacobian": jacobian, "inside": inside,
            "blur": blur[:, None] / pixel}


def _contains(environment, part):
    if environment is part:
        return True
    if isinstance(environment, Primitives.Assembly):
        return any(_contains(item, part) for item in environment.items)
    return False


def _visibility(camera, part, environment, mapping, normals):
    if not _contains(environment, part):
        raise ValueError("The occlusion environment must include the structure")
    points = np.asarray(part.points)
    facing = np.einsum("ij,ij->i", normals, camera.lens.E - points) > 0
    # Offset is relative to mesh extent, in metres; smaller gaps than this
    # cannot be resolved. Degenerate/isolated vertices have zero normals.
    extent = np.linalg.norm(np.ptp(points, axis=0))
    offset = max(extent * 1e-7, 1e-10)
    clear = np.zeros(len(points), dtype=bool)
    candidates = np.flatnonzero(mapping["inside"] & facing)
    # Bound temporary segment/triangle arrays in Part.intersections.
    for start in range(0, len(candidates), 128):
        indexes = candidates[start:start + 128]
        p0 = points[indexes] + offset * normals[indexes]
        p1 = np.broadcast_to(camera.lens.E, p0.shape).copy()
        hits = environment.intersections(p0, p1)
        clear[indexes] = hits[0] > 1
    return dict(mapping, facing=facing, notOccluded=clear,
                visible=mapping["inside"] & facing & clear,
                surfaceOffset=offset)


def visibility(camera, part, environment):
    """Return inside, facing, notOccluded, visible and blur per vertex.

    ``blur`` is (N,2), the (u,v) pixel diameters. ``notOccluded`` is false
    for vertices not tested (outside/back-facing). All scene geometry counts
    as a blocker, including the structure. Wind triangles toward the camera
    for a one-sided surface; degenerate normals are never facing.
    """
    return _visibility(camera, part, environment, _mapping(camera, part),
                       _vertexNormals(part))


def imageMotion(camera, part, modes):
    """Return unmasked J*phi, (n_modes, n_vertices, 2), in px/m of q."""
    modes = _checkModes(modes, len(part.points))
    return np.einsum("nij,mnj->mni", _mapping(camera, part)["jacobian"], modes)


def _summaries(view, modes, noiseFloor, amplitude):
    motion = np.einsum("nij,mnj->mni", view["jacobian"], modes)
    magnitude = np.linalg.norm(motion, axis=2)
    visible = view["visible"]
    count = np.count_nonzero(visible)
    summary = {}
    for key in ("observedFraction", "peak", "rms", "aboveNoise"):
        summary[key] = np.full(len(modes), np.nan)
    if count:
        strengths = np.linalg.svd(view["jacobian"][visible],
                                  compute_uv=False)[:, 0]
        selected = magnitude[:, visible]
        denominator = np.sum(strengths * np.linalg.norm(modes[:, visible],
                                                       axis=2), axis=1)
        np.divide(np.sum(selected, axis=1), denominator,
                  out=summary["observedFraction"], where=denominator > 0)
        summary["peak"] = np.max(selected, axis=1)
        summary["rms"] = np.sqrt(np.mean(selected**2, axis=1))
        if noiseFloor is not None:
            summary["aboveNoise"] = np.mean(
                selected * abs(amplitude) > noiseFloor, axis=1)
    motion[:, ~visible] = np.nan
    magnitude[:, ~visible] = np.nan
    return dict(view, motion=motion, magnitude=magnitude, **summary)


def _cameraSet(views, modes, rankTolerance):
    # Zero rows for unseen cameras preserve the visible cameras' row space.
    stack = np.concatenate([
        np.where(view["visible"][:, None, None], view["jacobian"], 0)
        for view in views], axis=1)
    _, singular, vh = np.linalg.svd(stack, full_matrices=True)
    # Pad the one-camera spectrum with its missing third singular value.
    spectrum = np.zeros((stack.shape[0], 3))
    spectrum[:, :singular.shape[1]] = singular
    keep = spectrum > rankTolerance * spectrum[:, :1]
    rank = np.sum(keep, axis=1)
    condition = np.full(len(rank), np.inf)
    np.divide(spectrum[:, 0], spectrum[:, 2], out=condition, where=rank == 3)
    coefficients = np.einsum("nij,mnj->mni", vh, modes)
    recovered = np.linalg.norm(coefficients * keep[None, :, :], axis=2)
    total = np.linalg.norm(modes, axis=2)
    fraction = np.full(total.shape, np.nan)
    np.divide(recovered, total, out=fraction, where=total > 0)
    # Unseen nonzero motion is unrecoverable, zero motion is undefined.
    denominator = np.sum(total, axis=1)
    overall = np.full(len(modes), np.nan)
    np.divide(np.sum(recovered, axis=1), denominator, out=overall,
              where=denominator > 0)
    return {"rank": rank, "condition": condition, "singularValues": spectrum,
            "smallestSingularValue": spectrum[:, 2],
            "recoverableFraction": fraction, "recoverableOverall": overall,
            "rankTolerance": rankTolerance}


def observability(cameras, part, modes, environment, noiseFloor=None,
                  amplitude=None, rankTolerance=1e-8):
    """Analyze modes; return camera dictionaries and camera-set diagnostics.

    ``modes`` is an array or readModes' dictionary. Invisible motion values
    are NaN; empty summaries and zero-mode observed fractions are NaN.
    Rank retains singular values > rankTolerance*sigma_max (default 1e-8).
    Condition is infinite unless all three displacement axes are recovered.
    Recoverable fraction is ||projection(phi)||/||phi||, not energy squared;
    recoverableOverall includes all mesh vertices, including unseen ones.
    Both noiseFloor (px) and amplitude (m) must be supplied together.
    """
    cameras = list(cameras)
    if not cameras:
        raise ValueError("At least one camera is required")
    if not np.isfinite(rankTolerance) or not 0 < rankTolerance < 1:
        raise ValueError("rankTolerance must be between zero and one")
    if (noiseFloor is None) != (amplitude is None):
        raise ValueError("Supply both noiseFloor and amplitude")
    if noiseFloor is not None:
        if (not np.isfinite(noiseFloor) or noiseFloor < 0
                or not np.isfinite(amplitude)):
            raise ValueError("Noise floor must be nonnegative and inputs finite")
    metadata = modes if isinstance(modes, dict) else {"modes": modes}
    modes = _checkModes(metadata["modes"], len(part.points))
    names = np.asarray(metadata.get("names", [
        "mode %d" % (i + 1) for i in range(len(modes))]), dtype=str)
    frequencies = metadata.get("frequencies")
    if names.shape != (len(modes),):
        raise ValueError("names must have one entry per mode")
    if frequencies is not None and np.shape(frequencies) != (len(modes),):
        raise ValueError("frequencies must have one entry per mode")
    normals = _vertexNormals(part)
    views = []
    for camera in cameras:
        view = _visibility(camera, part, environment, _mapping(camera, part),
                           normals)
        views.append(dict(_summaries(view, modes, noiseFloor, amplitude),
                          name=camera.name))
    return {"cameras": views, "set": _cameraSet(views, modes, rankTolerance),
            "names": names, "frequencies": frequencies,
            "noiseFloor": noiseFloor, "amplitude": amplitude}


def report(result):
    """Return a plain-text per-camera ranking; NaN means undefined."""
    lines = ["Mode observability (relative; peak/RMS need shared normalization)"]
    for view in result["cameras"]:
        lines += ["", "%s: %d/%d visible vertices" %
                  (view["name"], np.count_nonzero(view["visible"]),
                   len(view["visible"])),
                  "mode                       Hz  observed    peak px/m     RMS px/m"
                  + ("  above noise" if result["noiseFloor"] is not None else "")]
        order = np.argsort(-np.nan_to_num(view["observedFraction"], nan=-1))
        for i in order:
            frequency = ("-" if result["frequencies"] is None
                         else "%.2f" % result["frequencies"][i])
            row = "%-23s %7s  %8.4f  %12.3f %12.3f" % (
                result["names"][i], frequency, view["observedFraction"][i],
                view["peak"][i], view["rms"][i])
            if result["noiseFloor"] is not None:
                row += "  %10.4f" % view["aboveNoise"][i]
            lines.append(row)
    ranks, counts = np.unique(result["set"]["rank"], return_counts=True)
    lines += ["", "Camera-set vertex ranks: " + ", ".join(
        "%d: %d" % (rank, count) for rank, count in zip(ranks, counts)),
        "Rank tolerance: %.1e relative to largest singular value" %
        result["set"]["rankTolerance"]]
    for name, value in zip(result["names"], result["set"]["recoverableOverall"]):
        lines.append("Recoverable motion, %s: %.4f" % (name, value))
    lines.append("Noise floor is external: it depends on texture and estimator.")
    return "\n".join(lines)


def plotMotion(result, part, directory="."):
    """Save one sensor-coordinate mesh PNG per camera/mode; unseen is grey."""
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    directory: Path = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    triangles = np.asarray(part.connectivity)
    for ci, view in enumerate(result["cameras"]):
        uv = view["sensor"]
        finite = np.all(np.isfinite(uv[triangles]), axis=(1, 2))
        good = finite & np.all(view["visible"][triangles], axis=1)
        for mi, name in enumerate(result["names"]):
            fig, ax = plt.subplots(figsize=(7, 5))
            if np.any(finite):
                ax.tripcolor(uv[:, 0], uv[:, 1], triangles[finite],
                             facecolors=np.zeros(np.count_nonzero(finite)),
                             cmap="gray", vmin=-1, vmax=1)
            if np.any(good):
                mesh = mtri.Triangulation(uv[:, 0], uv[:, 1], triangles[good])
                colors = ax.tripcolor(mesh, np.nan_to_num(view["magnitude"][mi]),
                                      shading="gouraud", vmin=0)
                fig.colorbar(colors, ax=ax, label="image motion (px/m of q)")
            unseen = ~view["visible"] & np.all(np.isfinite(uv), axis=1)
            ax.scatter(uv[unseen, 0], uv[unseen, 1], c="0.6", s=3)
            ax.set(title="%s: %s" % (view["name"], name),
                   xlabel="sensor u (px)", ylabel="sensor v (px)", aspect="equal")
            path = directory / ("motion_c%02d_m%02d.png" % (ci + 1, mi + 1))
            fig.savefig(path, dpi=120, bbox_inches="tight")
            plt.close(fig)
            paths.append(path)
    return paths
