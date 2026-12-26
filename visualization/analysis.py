"""Offline analysis and headless rendering for two sampled CFD flow planes.

Data attribution
----------------
Wasserman & Lesnik, "Mesh files for the 1st OpenFOAM HPC Challenge (OHC-1)",
v2, https://doi.org/10.5281/zenodo.15012221, license CC BY 4.0. Changes: two
flow sampling planes were selected, geometry and fields decoded from binary
VTP files, and velocity magnitude / kinematic pressure coefficient derived and
rendered offline without VTK.

The sampled planes are cutting-plane polygon meshes with point fields p
(kinematic pressure, m^2/s^2) and U (velocity, m/s). These are plane samples,
not 3D streamlines. Coordinates and all fields come from the data directory;
no VTK installation or network access is required.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

_REQUIRED_ARRAYS = ("points", "connectivity", "offsets", "p", "velocity")
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _load_dataset(data: Path) -> dict:
    """Load, validate and derive fields for the exported plane data directory."""
    data_dir = Path(data)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data directory does not exist: {data_dir}")
    metadata_path = data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.json not found in {data_dir}")
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if meta.get("schema") != "sampled-flow-planes/1":
        raise ValueError(f"unexpected metadata schema: {meta.get('schema')!r}")

    u_inf = float(meta["reference"]["free_stream_speed_m_s"])
    if not (math.isfinite(u_inf) and u_inf > 0.0):
        raise ValueError("reference free-stream speed must be finite and positive")
    cp_denominator = 0.5 * u_inf * u_inf

    scales = {}
    for field in ("speed_m_s", "cp"):
        pair = meta["color_scales"][field]
        if len(pair) != 2:
            raise ValueError(f"color scale for {field!r} must have two limits")
        lo, hi = float(pair[0]), float(pair[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"invalid color scale for {field!r}: {pair!r}")
        scales[field] = (lo, hi)

    planes = {}
    for name, info in meta["planes"].items():
        npz_path = data_dir / info["file"]
        if not npz_path.is_file():
            raise FileNotFoundError(f"plane archive not found: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as z:
            missing = [key for key in _REQUIRED_ARRAYS if key not in z.files]
            if missing:
                raise ValueError(f"{npz_path.name}: missing arrays {missing}")
            points = np.asarray(z["points"], dtype=np.float32)
            connectivity = np.asarray(z["connectivity"], dtype=np.int64)
            offsets = np.asarray(z["offsets"], dtype=np.int64)
            pressure = np.asarray(z["p"], dtype=np.float64)
            velocity = np.asarray(z["velocity"], dtype=np.float64)

        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
            raise ValueError(f"{name}: points must have shape (n, 3)")
        npoints = int(points.shape[0])
        if pressure.shape != (npoints,):
            raise ValueError(f"{name}: p must have shape ({npoints},)")
        if velocity.shape != (npoints, 3):
            raise ValueError(f"{name}: velocity must have shape ({npoints}, 3)")
        if connectivity.ndim != 1 or offsets.ndim != 1 or offsets.size == 0:
            raise ValueError(f"{name}: connectivity and offsets must be 1-D")
        if offsets[0] <= 0 or np.any(np.diff(offsets) <= 0):
            raise ValueError(f"{name}: offsets must be strictly increasing")
        if int(offsets[-1]) != connectivity.size:
            raise ValueError(f"{name}: offsets do not match connectivity length")
        if connectivity.min() < 0 or connectivity.max() >= npoints:
            raise ValueError(f"{name}: connectivity indices out of range")
        if info.get("point_count") != npoints:
            raise ValueError(f"{name}: metadata point_count mismatch")
        if info.get("polygon_count") != int(offsets.size):
            raise ValueError(f"{name}: metadata polygon_count mismatch")
        if info.get("polygon_vertex_count") != int(connectivity.size):
            raise ValueError(f"{name}: metadata polygon_vertex_count mismatch")
        for label, arr in (
            ("points", points),
            ("p", pressure),
            ("velocity", velocity),
            ("connectivity", connectivity),
            ("offsets", offsets),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name}: non-finite values in {label!r}")

        sizes = np.diff(np.concatenate((np.zeros(1, dtype=np.int64), offsets)))
        if np.any(sizes < 3):
            raise ValueError(f"{name}: polygon with fewer than 3 vertices")

        speed = np.sqrt(np.einsum("ij,ij->i", velocity, velocity))
        cp = pressure / cp_denominator

        repeated_polygons = []
        start = 0
        for index, end in enumerate(offsets.tolist()):
            seg = connectivity[start:end].tolist()
            start = end
            if len(set(seg)) != len(seg):
                repeated_polygons.append(index)

        projection = info["projection_axes"]
        if len(projection) != 2 or any(axis not in _AXIS_INDEX for axis in projection):
            raise ValueError(f"{name}: invalid projection axes {projection!r}")

        planes[name] = {
            "info": info,
            "points": points,
            "connectivity": connectivity,
            "offsets": offsets,
            "p": pressure,
            "velocity": velocity,
            "speed": speed,
            "cp": cp,
            "sizes": sizes,
            "repeated_polygons": repeated_polygons,
        }

    return {
        "data_dir": data_dir,
        "meta": meta,
        "reference_speed": u_inf,
        "cp_denominator": cp_denominator,
        "scales": scales,
        "planes": planes,
    }


def _stats(values: np.ndarray) -> dict:
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95.0)),
    }


def _clip_report(values: np.ndarray, scale: tuple) -> dict:
    lo, hi = scale
    below = int(np.count_nonzero(values < lo))
    above = int(np.count_nonzero(values > hi))
    outside = below + above
    return {
        "scale": [float(lo), float(hi)],
        "below": below,
        "above": above,
        "outside": outside,
        "fraction_outside": float(outside) / float(values.size),
    }


def analyze(data: Path) -> dict:
    """Return a deterministic, JSON-serializable numeric summary of data/."""
    ds = _load_dataset(data)
    meta = ds["meta"]
    result = {
        "schema": "sampled-flow-plane-analysis/1",
        "units": dict(meta["units"]),
        "reference": {
            "free_stream_speed_m_s": float(ds["reference_speed"]),
            "cp_denominator_m2_s2": float(ds["cp_denominator"]),
            "cp_definition": meta["reference"]["cp_definition"],
        },
        "color_scales": {
            "speed_m_s": [float(v) for v in ds["scales"]["speed_m_s"]],
            "cp": [float(v) for v in ds["scales"]["cp"]],
        },
        "attribution": meta["attribution"],
        "planes": {},
        "totals": {},
    }

    totals = {
        "plane_count": 0,
        "point_count": 0,
        "polygon_count": 0,
        "polygon_vertex_count": 0,
        "polygons_with_repeated_vertices": 0,
    }
    outside_totals = {"speed_m_s": 0, "cp": 0}

    for name, plane in ds["planes"].items():
        info = plane["info"]
        points = plane["points"].astype(np.float64)
        sizes = plane["sizes"]
        size_values, size_counts = np.unique(sizes, return_counts=True)
        speed_clip = _clip_report(plane["speed"], ds["scales"]["speed_m_s"])
        cp_clip = _clip_report(plane["cp"], ds["scales"]["cp"])
        plane_summary = {
            "plane": info["plane"],
            "description": info["description"],
            "projection_axes": list(info["projection_axes"]),
            "point_count": int(points.shape[0]),
            "polygon_count": int(sizes.size),
            "polygon_vertex_count": int(plane["connectivity"].size),
            "polygon_size_histogram": {
                str(int(size)): int(count) for size, count in zip(size_values, size_counts)
            },
            "polygons_with_repeated_vertices": len(plane["repeated_polygons"]),
            "bounds_m": {
                axis: [float(points[:, i].min()), float(points[:, i].max())]
                for i, axis in enumerate(("x", "y", "z"))
            },
            "speed_m_s": _stats(plane["speed"]),
            "cp": _stats(plane["cp"]),
            "clipping": {
                "speed_m_s": speed_clip,
                "cp": cp_clip,
            },
            "source_sha256": info["source_sha256"],
        }
        result["planes"][name] = plane_summary
        totals["plane_count"] += 1
        totals["point_count"] += plane_summary["point_count"]
        totals["polygon_count"] += plane_summary["polygon_count"]
        totals["polygon_vertex_count"] += plane_summary["polygon_vertex_count"]
        totals["polygons_with_repeated_vertices"] += plane_summary["polygons_with_repeated_vertices"]
        outside_totals["speed_m_s"] += speed_clip["outside"]
        outside_totals["cp"] += cp_clip["outside"]

    totals["points_outside_scale"] = outside_totals
    result["totals"] = totals
    return result


def _split_id_loops(ids) -> list:
    """Split a VTK repeated-vertex polygon into simple closed vertex loops."""
    current = [int(v) for v in ids]
    loops = []
    while current:
        seen = {}
        pair = None
        for i, value in enumerate(current):
            if value in seen:
                pair = (seen[value], i)
                break
            seen[value] = i
        if pair is None:
            loops.append(current)
            break
        start, repeat = pair
        loops.append(current[start:repeat])
        current = current[repeat:] + current[:start]
    return [loop for loop in loops if len(loop) >= 3]


def _signed_area(coords: np.ndarray) -> float:
    x = coords[:, 0]
    y = coords[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _render_plane(ds: dict, plane: dict, path: Path) -> None:
    """Render one sampled plane as two fixed-scale panels to a PNG file."""
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath

    info = plane["info"]
    axes = info["projection_axes"]
    ix, iy = _AXIS_INDEX[axes[0]], _AXIS_INDEX[axes[1]]
    xy = plane["points"].astype(np.float64)[:, [ix, iy]]
    connectivity = plane["connectivity"]
    offsets = plane["offsets"]
    sizes = plane["sizes"]
    npolys = int(sizes.size)

    # Keep original cells, not a Delaunay tessellation across the vehicle cutout.
    # Show the near wake rather than losing the car in the 120 m far field.
    xmin, xmax = -2.0, 8.0
    ymin, ymax = (-0.36, 2.24) if axes[1] == "z" else (-2.0, 2.0)
    dx, dy = xmax - xmin, ymax - ymin
    starts = offsets - sizes
    main_mask = np.ones(npolys, dtype=bool)
    for col, lo, hi in [(0, xmin, xmax), (1, ymin, ymax)]:
        v = xy[connectivity, col]
        main_mask &= (np.maximum.reduceat(v, starts) >= lo) & (np.minimum.reduceat(v, starts) <= hi)
    main_mask[plane["repeated_polygons"]] = False
    batches = []
    for size in np.unique(sizes[main_mask]):
        ids = np.flatnonzero(main_mask & (sizes == size))
        vertices = connectivity[starts[ids, None] + np.arange(size)]
        batches.append((ids, xy[vertices]))

    def face_means(values: np.ndarray) -> np.ndarray:
        return np.add.reduceat(values[connectivity], starts) / sizes

    special_paths = []
    for index in plane["repeated_polygons"]:
        start = int(offsets[index - 1]) if index > 0 else 0
        end = int(offsets[index])
        loops = _split_id_loops(connectivity[start:end])
        coords = [xy[np.asarray(loop, dtype=np.int64)] for loop in loops]
        areas = [_signed_area(loop) for loop in coords]
        outer = max(range(len(coords)), key=lambda k: abs(areas[k]))
        verts = []
        codes = []
        for k, loop in enumerate(coords):
            if k != outer and areas[k] * areas[outer] > 0.0:
                loop = loop[::-1]
            n = len(loop)
            verts.append(loop)
            verts.append(loop[:1])
            codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (n - 1) + [MplPath.CLOSEPOLY])
        special_paths.append((index, MplPath(np.concatenate(verts, axis=0), codes)))

    panel_w = 11.5
    fig = Figure(
        figsize=(15.0, 2.0 * panel_w * dy / dx + 2.7),
        layout="constrained",
        facecolor="white",
    )
    FigureCanvasAgg(fig)
    ax_speed = fig.add_subplot(2, 1, 1)
    ax_cp = fig.add_subplot(2, 1, 2)

    def draw_panel(ax, values, scale, cmap_name, panel_title):
        lo, hi = scale
        cmap = colormaps[cmap_name].copy()
        cmap.set_under("#3d3d3d")
        cmap.set_over("#e6194b")
        norm = Normalize(vmin=lo, vmax=hi, clip=False)
        face_values = face_means(values)
        for indices, verts in batches:
            coll = PolyCollection(
                verts,
                array=face_values[indices],
                cmap=cmap,
                norm=norm,
                edgecolors="none",
                linewidths=0,
                antialiaseds=False,
            )
            ax.add_collection(coll, autolim=False)
        for index, mpl_path in special_paths:
            ax.add_patch(
                PathPatch(
                    mpl_path,
                    facecolor=cmap(norm(face_values[index])),
                    edgecolor="none",
                    linewidth=0.0,
                    antialiased=False,
                )
            )
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_ylabel(f"{axes[1]} (m)", fontsize=14)
        ax.set_title(panel_title, fontsize=16, loc="left", weight="bold", pad=9)
        ax.tick_params(labelsize=13, length=0, pad=6)
        ax.spines[:].set_visible(False)
        colorbar = fig.colorbar(
            coll,
            ax=ax,
            orientation="vertical",
            extend="both",
            pad=0.012,
            aspect=24.0,
            shrink=1.0,
        )
        colorbar.ax.tick_params(labelsize=13, length=0, pad=6)
        colorbar.outline.set_visible(False)

    draw_panel(ax_speed, plane["speed"], ds["scales"]["speed_m_s"], "viridis", "Speed (m/s)")
    draw_panel(ax_cp, plane["cp"], ds["scales"]["cp"], "coolwarm", "Pressure coefficient")
    ax_cp.set_xlabel(f"{axes[0]} (m)", fontsize=14)
    fig.savefig(
        path,
        dpi=160,
        facecolor="white",
        format="png",
        metadata={
            "Title": f"DrivAer at {info['plane']}, SIMPLE iteration 150",
            "Description": "Near wake, airflow along +x. Mean sampled vertex values per polygon.",
            "Source": "Wasserman & Lesnik, OHC-1 v2, https://doi.org/10.5281/zenodo.15012221, CC BY 4.0. Team simulation and sampling.",
        },
    )
    fig.clear()


def render(data: Path, output: Path) -> list:
    """Render both sampled planes into existing directory output.

    Writes ``plane_centreline_y0.png`` and ``plane_horizontal_z055.png`` at
    fixed physical color scales and returns their string paths.
    """
    ds = _load_dataset(data)
    out_dir = Path(output)
    if not out_dir.exists():
        raise FileNotFoundError(f"output directory does not exist: {out_dir}")
    if not out_dir.is_dir():
        raise NotADirectoryError(f"output path is not a directory: {out_dir}")
    written = []
    for name, plane in ds["planes"].items():
        path = out_dir / f"plane_{name}.png"
        _render_plane(ds, plane, path)
        written.append(str(path))
    return written
