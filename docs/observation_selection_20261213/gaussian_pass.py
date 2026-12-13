"""Score saved cell choices with the repository's fixed VP5 CUDA renderer.

This module uses the VP1 views.json records in scene_data['view_data'] in
source_frame order. The caller supplies visibility-filtered choices. No fitting,
re-selection, target RGB access, file writes, or point-rendering fallback.
"""

from functools import lru_cache
from importlib import import_module

import numpy as np


@lru_cache(maxsize=1)
def _backend():
    """Load optional dependencies on demand and verify the actual CUDA kernel."""
    errors = []
    for package in ("torch", "gsplat",
                    "experiments.VP5_gaussian_render.gaussian_geometry",
                    "experiments.VP5_gaussian_render.render_gaussians"):
        try:
            import_module(package)
        except Exception as exc:
            errors.append(f"{package}: {type(exc).__name__}: {exc}")
    if errors:
        raise RuntimeError(" | ".join(errors))
    import torch
    from experiments.VP5_gaussian_render import render_gaussians as vp5

    if not torch.cuda.is_available():
        raise RuntimeError("VP5 requires a CUDA device visible to PyTorch")
    with torch.no_grad():
        vp5.witness()  # Checks projection, alpha and depth on the installed backend.
    return torch, vp5


def preflight():
    """Return a list of blocking errors. The first probe may build gsplat kernels."""
    try:
        _backend()
    except Exception as exc:
        return [f"{type(exc).__name__}: {exc}"]
    return []


def _active(obs, n_cells, selection):
    """Translate one saved observation per cell to point indices in VP1 order."""
    selected = np.asarray(selection)
    counts = np.asarray(obs["count"])
    if selected.shape != (n_cells,) or selected.dtype.kind not in "iu":
        raise ValueError("Expected one integer observation index per cell")
    if np.any(selected < -1) or np.any(selected >= len(counts)):
        raise ValueError("Observation index outside the VP1 table")
    present = selected >= 0
    chosen = selected[present]
    if not chosen.size:
        raise ValueError("No Gaussians selected")
    if not np.array_equal(obs["piece_id"][chosen], np.flatnonzero(present)):
        raise ValueError("Selected observation does not belong to this cell")
    active = np.zeros(len(counts), dtype=bool)
    active[chosen] = True
    return np.flatnonzero(np.repeat(active, counts))


def _image(rgbd, alpha, shape):
    if alpha.shape != shape or rgbd.shape[:2] != shape or rgbd.shape[2] < 4:
        raise RuntimeError("Unexpected VP5 buffer shape")
    if not np.isfinite(rgbd[:, :, :3]).all() or not np.isfinite(alpha).all():
        raise RuntimeError("Non-finite Gaussian color or opacity")
    # Keep the VP5 float32 arithmetic, ties-to-even rounding and inclusive mask.
    return {"rgb": np.rint(np.clip(rgbd[:, :, :3], 0, 1) * 255).astype(np.uint8),
            "valid": alpha >= .5}


def render_selected(scene_data, frame, choices):
    """Return {method: {'rgb': uint8 H×W×3, 'valid': bool H×W}} for one pose."""
    points, obs, cells = (scene_data[k] for k in ("points", "obs", "pieces"))
    views = scene_data.get("view_data")
    if not views:
        raise ValueError("Missing scene_data['view_data'] from VP1 views.json")
    centers = np.asarray([v["center"] for v in views])
    if centers.shape != (len(views), 3) or not np.allclose(centers, scene_data["centers"]):
        raise ValueError("VP1 views.json and source camera centers disagree")
    if any(np.shape(v["K"]) != (3, 3) or np.shape(v["world_to_camera"]) != (3, 4)
           for v in views):
        raise ValueError("Invalid VP1 input intrinsics or camera pose")
    source = points["source_frame"]
    if (len(source) != len(points["world_xyz"]) or int(np.sum(obs["count"])) != len(source)
            or np.any(source < 0) or np.any(source >= len(views))
            or not np.array_equal(source, np.repeat(obs["view_id"], obs["count"]))):
        raise ValueError("VP1 points and observation ranges disagree")
    shape = tuple(frame["shape"])
    target = {"K": frame["k"], "world_to_camera": frame["e"]}
    if (len(shape) != 2 or min(shape) <= 0 or np.shape(target["K"]) != (3, 3)
            or np.shape(target["world_to_camera"]) != (3, 4)):
        raise ValueError("Expected the VP0 target camera and (height, width)")
    if not choices:
        raise ValueError("No methods supplied")
    torch, vp5 = _backend()
    results = {}
    with torch.no_grad():
        # Same initialization and auxiliary source channels as the real-image
        # VP5 run. The shared camera helper applies the +0.5 principal-point shift.
        world, quats, scales, opacity, rgb = vp5.gaussian_arrays(
            points, obs, views, scale=1.5, source_footprint=True)
        params = tuple(map(vp5.tensor, (world, quats, scales, opacity)))
        labels = np.eye(len(views), dtype=np.float32)[source]
        features = vp5.tensor(np.column_stack([rgb, labels]))
        for name, selection in choices.items():
            indices = _active(obs, len(cells["piece_id"]), selection)
            rgbd, alpha, _ = vp5.render_active(params, features, target, shape, indices)
            results[name] = _image(rgbd, alpha, shape)
    return results
