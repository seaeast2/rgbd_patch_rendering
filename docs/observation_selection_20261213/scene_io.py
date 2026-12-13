"""Read frozen RGB-D inputs for the six thesis runs. No network or writes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

# The corridor interpolation uses two point clouds from a joint three-image prediction.
_CASES = {
    "corridor": ("corridor-holdout", "delivery", "0697 0698 0699 0701 0702", "0700"),
    "office": ("office-diverse", "office", "0219 0229 0242 0251 0252", "0220 0250 0255"),
    "pipes": ("pipes-diverse", "pipes", "0635 0636 0638 0642 0643", "0634 0644 0645"),
    "meadow": ("meadow-diverse", "meadow", "6536 6538 6539 6540 6547", "6537 6541 6560"),
    "terrace": ("terrace-diverse", "terrace", "0259 0276 0278 0279 0284", "0277 0283 0285"),
    "path": ("corridor", "delivery", "0701 0702", ""),
}
_RUN = "20261127-001"
_TABLES = ("points", "observations", "pieces")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def _match(path, expected):
    if _digest(path) == expected:
        return
    # A Windows Git checkout can add CR before LF in text files.
    if path.suffix == ".json":
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected:
            return
    raise ValueError(f"SHA-256 mismatch: {path}. Restore the original file and its matching manifest.")


def _read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def _paths(results, scene):
    spec = _CASES[scene]
    tag = spec[0]
    vp0 = f"VP0_{tag}" if scene == "path" else f"VP0_{tag}-aligned"
    return (results / f"{vp0}-{_RUN}", results / f"VP1_{tag}-replay-{_RUN}",
            results / f"VP0_{tag}-split-{_RUN}")


def _reference(vp0, split, images, manifest, target, index, shape):
    """Prefer the canonical PNG. Fall back to a hash-verified, undistorted source JPG."""
    png = vp0 / "VP0_gt" / f"{index:03d}.png"
    if png.is_file():
        _match(png, target["rgb_sha256"])
        with Image.open(png) as im:
            _require(im.mode == "RGB" and im.size == shape[::-1], f"Invalid GT raster: {png}")
            return np.array(im), "VP0_gt"
    file = split / "manifest.json"
    _require(file.is_file(), f"Missing {png}. Restore VP0_gt or {file} and the raw ETH3D images.")
    _match(file, manifest["split_sha256"])
    rows = [r for r in _read(file)["rows"] if r["role"] == "holdout" and r["id"] == target["id"]]
    _require(len(rows) == 1, f"Ambiguous holdout in {file}: {target['id']}")
    row = rows[0]
    src = Path(row["rgb"])
    # Search within the explicit root only. An identifier alone is not sufficient.
    if images is None:
        candidates = [src] if src.is_file() else []
    else:
        _require(images.is_dir(), f"Not a folder: --images {images}")
        candidates = [f for f in images.rglob("*") if f.name.casefold() == src.name.casefold() and f.is_file()]
    matches = sorted({f.resolve() for f in candidates if _digest(f) == row["rgb_sha256"]})
    if len(matches) > 1:
        raise ValueError(f"Multiple verified copies of {src.name}. Narrow --images to one dataset or restore {png}.")
    if not matches:
        raise FileNotFoundError(f"Missing {png}. Restore this GT or set --images to the folder containing the original undistorted {target['id']} JPG (checked by SHA-256).")
    with Image.open(matches[0]) as im:
        _require(tuple(row["image_wh"]) == im.size, f"Wrong image dimensions: {src.name}")
        crop = tuple(manifest["views"][0]["crop_xyxy"])
        rgb = im.convert("RGB").crop(crop).resize(shape[::-1], Image.Resampling.BICUBIC)
        return np.array(rgb), "verified_jpg_bicubic"


def _tables(vp1, meta, nviews, shape):
    arrays = []
    for name in _TABLES:
        file = vp1 / (name + ".npz")
        _match(file, meta["output_sha256"][file.name])
        with np.load(file, allow_pickle=False) as data:
            arrays.append(dict(data))
    points, obs, pieces = arrays
    n, m, s = len(points["world_xyz"]), len(obs["piece_id"]), len(pieces["piece_id"])
    _require(n > 0 and m > 0 and s > 0, "Empty VP1 point, observation or cell table.")
    _require(points["world_xyz"].shape == points["rgb"].shape == (n, 3)
             and np.isfinite(points["world_xyz"]).all(), "Invalid VP1 geometry or color arrays.")
    for tab, start, count, size, total in [(pieces, "candidate_first", "candidate_count", s, m),
                                           (obs, "first", "count", m, n)]:
        lengths = tab[count]
        _require(lengths.shape == (size,) and (lengths > 0).all() and lengths.sum() == total
                 and np.array_equal(tab[start], np.cumsum(lengths) - lengths),
                 f"Invalid VP1 index: {start} / {count}")
    _require(np.array_equal(obs["piece_id"], np.repeat(np.arange(s), pieces["candidate_count"]))
             and np.array_equal(points["source_frame"], np.repeat(obs["view_id"], obs["count"])),
             "VP1 point and observation ownership do not agree.")
    _require(set(np.unique(obs["view_id"])) == set(range(nviews))
             and points["source_pixel"].shape == (n,)
             and 0 <= points["source_pixel"].min() <= points["source_pixel"].max() < np.prod(shape),
             "VP1 source index is outside the input set or image.")
    return points, obs, pieces


def load_scene(results: Path, images: Path | None, scene: str):
    """Load one case and preserve the canonical order of cameras, targets and points."""
    vp0, vp1, split = _paths(Path(results), scene)
    tag, prefix, sources, test = _CASES[scene]
    ids = [f"{prefix}_DSC_{x}" for x in sources.split()]
    targets = [f"{prefix}_DSC_{x}" for x in test.split()]
    meta = _read(vp1 / "manifest.json")
    _require(meta["status"] == "passed" and meta["intersection"] == "footprint"
             and meta["depth_threshold"] == 0.05 and meta["anchor_order"] == ids,
             f"Expected the original VP1 footprint replay with threshold 0.05: {vp1}")
    _match(vp0 / "manifest.json", meta["vp0_manifest_sha256"])
    manifest = _read(vp0 / "manifest.json")
    _match(vp0 / "camera_path.json", manifest["camera_path_sha256"])
    path = _read(vp0 / "camera_path.json")
    views = _read(vp1 / "views.json")
    status = "passed_corridor_pilot" if scene == "path" else "passed_real_holdout"
    joint = ["delivery_DSC_0699", *ids] if scene == "path" else ids
    _require(manifest["status"] == status and manifest["joint_input_order"] == joint
             and path["source_ids"] == ids == [v["id"] for v in views]
             and len(views) == len(manifest["views"]),
             f"Unexpected calibration, source order or inference inputs for {scene}")
    _require([t["id"] for t in manifest.get("targets", [])] == targets
             and len(path["frames"]) == (len(targets) or 60),
             f"Wrong holdout targets or trajectory length for {scene}")
    shape = tuple(path["grid_hw"])
    _require(shape == (416, 624), f"Expected 624x416, got grid_hw={shape}")
    for v, ref in zip(views, manifest["views"]):
        _require(tuple(v["grid_hw"]) == shape
                 and all(v[key] == ref[key] for key in ("id", "K", "center", "world_to_camera")),
                 f"VP1 views and VP0 cameras differ: {v['id']}")
    centers = np.array([v["center"] for v in views], dtype=float)
    _require(centers.shape == (len(ids), 3) and np.isfinite(centers).all(), "Invalid camera centers.")
    frames, origins = [], []
    for i, f in enumerate(path["frames"]):
        k, e, cam = (np.asarray(f[key], dtype=float) for key in ("K", "world_to_camera", "center"))
        _require(f["index"] == i and k.shape == (3, 3) and e.shape == (3, 4) and cam.shape == (3,)
                 and all(np.isfinite(a).all() for a in (k, e, cam)), f"Invalid camera {i} in {vp0}")
        name, rgb = f"{i:03d}", None
        if targets:
            _require(f["target_id"] == targets[i], f"Camera target mismatch: {targets[i]}")
            name = targets[i][-4:]
            rgb, origin = _reference(vp0, split, Path(images) if images else None, manifest,
                                     manifest["targets"][i], i, shape)
            origins.append(origin)
        frames.append(dict(name=name, camera=cam, k=k, e=e, shape=shape, rgb=rgb))
    points, obs, pieces = _tables(vp1, meta, len(ids), shape)
    return dict(points=points, obs=obs, pieces=pieces, centers=centers, frames=frames,
                source_ids=ids, view_data=views, reference_sources=origins)


def preflight(results: Path, images: Path | None, scene: str):
    """Return problems instead of failing late during rendering."""
    try:
        vp0, vp1, _ = _paths(Path(results), scene)
        required = [vp0 / "manifest.json", vp0 / "camera_path.json", vp1 / "manifest.json",
                    vp1 / "views.json", *(vp1 / (k + ".npz") for k in _TABLES)]
        missing = [p for p in required if not p.is_file()]
        if missing:
            return [f"{scene}: missing {p}. Use --results with the original local replay output (GitHub lacks NPZ caches)." for p in missing]
        load_scene(results, images, scene)
    except Exception as exc:
        return [f"{scene}: {type(exc).__name__}: {exc}"]
    return []
