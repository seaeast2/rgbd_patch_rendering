"""Evaluate frozen B3/B4 observation scores on shared pixels, without tuning.

The config is one scene with ``path``, ``reference``, ``baseline_id`` and a
``variants`` list. Each variant has ``id``, ``weights``, ``point``,
``gaussian_B3`` and ``gaussian_B4``. Paths are relative to the config file.
The normal mode requires both fixed Gaussian runs. ``--point-only`` is a
separately labelled CPU diagnostic; it never substitutes point results for 3DGS.
"""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render.render_patches import select
from experiments.VP5_gaussian_render.evaluate_gaussians import load_frame, targets


METHODS = ("B3", "B4")
FACTOR_IDS = {"N": (0, 0, 0), "D": (1, 0, 0), "C": (0, 1, 0),
              "A": (0, 0, 1), "DC": (1, 1, 0), "DA": (1, 0, 1),
              "CA": (0, 1, 1), "DCA": (1, 1, 1)}
GAUSSIAN_SETTINGS = {
    "variant": "fixed point centers, RGB, opacity and scales",
    "tangent_footprint": "source-pixel", "tangent_scale_multiplier": 1.5,
    "coverage_alpha_threshold": .5, "opacity": .9, "eps2d": .3,
    "background": "black", "backend": "gsplat rasterization",
    "source_label": "largest composited source contribution",
}
GAUSSIAN_RUNTIME_KEYS = ("torch", "gsplat", "cuda", "backend", "source_label")


def array_sha(array, dtype):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def relative_gain(before, after):
    """Positive means lower error; a zero/absent baseline has no percentage."""
    if before is None or after is None or not np.isfinite([before, after]).all() or before <= 0:
        return None
    return float(100 * (before - after) / before)


def masked_mean(values, mask):
    return float(values[mask].mean()) if mask.any() else None


def reference_edges(rgb):
    gray = rgb @ np.array([.2126, .7152, .0722])
    if min(gray.shape) < 2:
        return np.zeros(gray.shape, bool)
    strength = np.hypot(*np.gradient(gray))
    return binary_dilation((strength >= np.percentile(strength, 90)) & (strength > 0), iterations=2)


def frame_metrics(data, truth, baseline_id):
    """Return paired metrics using one all-policy common mask for this backend.

    ``data[(variant, method)]`` is ``(uint8 RGB, buffer dict)``. The secondary
    pairwise mask matches the old thesis metric but must not rank score rules.
    """
    common = np.logical_and.reduce([buf["valid"] for _, buf in data.values()])
    edge = reference_edges(truth)
    pairs = {variant: data[(variant, "B3")][1]["valid"] & data[(variant, "B4")][1]["valid"]
             for variant, _ in data}
    records = {}
    for (variant, method), (rgb, buf) in data.items():
        valid = buf["valid"]
        error = abs(rgb.astype(np.float64) - truth.astype(np.float64))
        pair = pairs[variant]
        penalty = error.copy()
        penalty[~valid] = 255.
        other = "B4" if method == "B3" else "B3"
        changed = pair & (buf["source_id"] != data[(variant, other)][1]["source_id"])
        records[(variant, method)] = {
            "variant": variant, "method": method,
            "common_mae": masked_mean(error, common),
            "full_mae": float(penalty.mean()), "coverage": float(valid.mean()),
            "common_fraction": float(common.mean()), "common_pixels": int(common.sum()),
            "pairwise_common_mae": masked_mean(error, pair),
            "pairwise_common_fraction": float(pair.mean()),
            "edge_mae": masked_mean(error, common & edge),
            "edge_common_pixels": int((common & edge).sum()),
            "pairwise_source_changed_mae": masked_mean(error, changed),
            "pairwise_source_changed_pixels": int(changed.sum()),
        }
    for (variant, method), row in records.items():
        baseline = records[(baseline_id, method)]
        b3, b4 = records[(variant, "B3")], records[(variant, "B4")]
        row.update(
            score_gain_pct_vs_D=relative_gain(baseline["common_mae"], row["common_mae"]),
            score_full_gain_pct_vs_D=relative_gain(baseline["full_mae"], row["full_mae"]),
            score_coverage_delta_pp_vs_D=100 * (row["coverage"] - baseline["coverage"]),
            granularity_gain_pct=relative_gain(b3["common_mae"], b4["common_mae"]),
            pairwise_granularity_gain_pct=relative_gain(b3["pairwise_common_mae"], b4["pairwise_common_mae"]),
            granularity_coverage_delta_pp=100 * (b4["coverage"] - b3["coverage"]),
        )
    return list(records.values())


def factorial_effects(values):
    """Finite differences in MAE, averaged over factors outside a contrast.

    Main effects are mean(E_on - E_off); a pair interaction is the mean
    difference of those differences. Negative effects mean lower MAE. These
    are descriptive contrasts, not independent-trial statistical tests.
    """
    if set(values) != set(FACTOR_IDS) or any(v is None for v in values.values()):
        return None
    result = {}
    for order in (1, 2, 3):
        for axes in itertools.combinations(range(3), order):
            numerator = sum(np.prod([2 * FACTOR_IDS[k][axis] - 1 for axis in axes]) * value
                            for k, value in values.items())
            result["".join("DCA"[axis] for axis in axes)] = float(numerator / 2 ** (3 - order))
    return result


def summarize_factorial(per_frame, expected_frames):
    """Keep incomplete contrasts missing instead of silently changing targets."""
    means, counts = {}, {}
    for metric in ("common_mae", "full_mae"):
        means[metric], counts[metric] = {}, {}
        for term in ("D", "C", "A", "DC", "DA", "CA", "DCA"):
            values = [r["delta_mae"] for r in per_frame
                      if r["term"] == term and r["metric"] == metric and r["delta_mae"] is not None]
            counts[metric][term] = len(values)
            means[metric][term] = float(np.mean(values)) if len(values) == expected_frames else None
    return means, counts


def _resolve(base, name):
    path = Path(name)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _read(path, dependencies):
    dependencies[str(path)] = vp0.sha256(path)
    return json.loads(path.read_text())


def checked_inputs(config_file, point_only=False):
    """Verify scene, frozen rendering, table and method provenance before GT IO."""
    config_file = Path(config_file).resolve()
    dependencies = {}
    config = _read(config_file, dependencies)
    base = config_file.parent
    if not isinstance(config.get("scene_id"), str) or not config["scene_id"]:
        raise ValueError("scene_id is required")
    if config.get("baseline_id", "D") != "D":
        raise ValueError("The baseline_id must be the distance-only D rule")
    variants = config["variants"]
    ids = [v["id"] for v in variants]
    if not variants or len(set(ids)) != len(ids) or "D" not in ids:
        raise ValueError("Unique variant IDs including D are required")
    path_file = _resolve(base, config["path"])
    reference_file = _resolve(base, config["reference"])
    camera_path = _read(path_file, dependencies)
    reference = _read(reference_file, dependencies)
    path_hash = dependencies[str(path_file)]
    if reference["status"] not in ("passed_real_holdout", "passed_synthetic_generation"):
        raise ValueError("A verified real holdout or explicitly synthetic reference is required")
    if reference["camera_path_sha256"] != path_hash:
        raise ValueError("Reference and camera path differ")
    frames = camera_path["frames"]
    frame_ids = [f["index"] for f in frames]
    if not frames or len(frame_ids) != len(set(frame_ids)) or any(int(i) != i or i < 0 for i in frame_ids):
        raise ValueError("Frame indices must be unique nonnegative integers")
    source_ids = [v["id"] for v in reference["views"]]
    if camera_path["source_ids"] != source_ids or len(set(source_ids)) != len(source_ids):
        raise ValueError("Source order must agree with the verified reference")
    real = reference["status"] == "passed_real_holdout"
    if real:
        target_ids = [t["id"] for t in reference["targets"]]
        if len(target_ids) != len(frames) or len(set(target_ids)) != len(target_ids):
            raise ValueError("Exactly one unique held-out target per frame is required")
        if set(source_ids) & set(target_ids):
            raise ValueError("Held-out targets overlap input source images")
        if [f.get("target_id") for f in frames] != target_ids:
            raise ValueError("Target image order disagrees with the frozen camera path")
    else:
        target_ids = [f"synthetic_{i:03d}" for i in frame_ids]
    shape = tuple(camera_path["grid_hw"])
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("Invalid target grid")
    if any(tuple(v["grid_hw"]) != shape for v in reference["views"]):
        raise ValueError("Reference input and output grids differ")
    metadata, folders = {}, {}
    common_point = common_gaussian_runtime = None
    gaussian_code = Path(__file__).parents[1] / "VP5_gaussian_render" / "render_gaussians.py"
    geometry_code = gaussian_code.with_name("gaussian_geometry.py")
    for variant in variants:
        name = variant["id"]
        weights = np.asarray(variant["weights"], dtype=float)
        if weights.shape != (3,) or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError(f"Invalid score weights for {name}")
        if name == "D" and not (weights[0] > 0 and np.array_equal(weights[1:], [0., 0.])):
            raise ValueError("D must be distance-only")
        point = _resolve(base, variant["point"])
        point_path = point / "manifest.json"
        m = _read(point_path, dependencies)
        if (m["status"] != "passed" or m["methods"] != list(METHODS)
                or m["camera_path_sha256"] != path_hash or m["normal_checks"] is not True
                or m["footprint"] != "nearest" or m["B4_hysteresis"] != 0 or m["reverse"] is not False):
            raise ValueError(f"Unfrozen point rendering settings for {name}")
        if list(m["scoring"]["weights"]) != weights.tolist():
            raise ValueError(f"Config and executed score weights differ for {name}")
        if m["scoring"]["incidence"] not in ("target", "source"):
            raise ValueError("Unknown incidence definition")
        if (m["scoring"]["confidence"] != "mean_within_image_percentile"
                or m["scoring"]["unit"] != "original_source_patch"):
            raise ValueError("Unexpected observation score features")
        same_keys = ("patch_manifest_sha256", "code_sha256", "input_sha256", "baseline_world_units",
                     "original_patch_mapping_sha256")
        if common_point is not None:
            if any(m[k] != common_point[k] for k in same_keys):
                raise ValueError("Scoring variants changed the input store or renderer")
            if any(m["scoring"][k] != common_point["scoring"][k]
                   for k in ("incidence", "confidence", "unit")):
                raise ValueError("Factor definitions changed within a score suite")
        else:
            common_point = m
            for input_file, digest in {**m["input_sha256"], **m["code_sha256"]}.items():
                if vp0.sha256(input_file) != digest:
                    raise ValueError(f"Frozen input or scoring source changed: {input_file}")
                dependencies[str(Path(input_file).resolve())] = digest
        metadata[name] = {"point": m}
        folders[name] = {"point": point}
        if not point_only:
            for method in METHODS:
                folder = _resolve(base, variant[f"gaussian_{method}"])
                g = _read(folder / "manifest.json", dependencies)
                if (g["status"] != "passed" or g["method"] != method
                        or g["camera_path_sha256"] != path_hash
                        or g["patch_manifest_sha256"] != m["patch_manifest_sha256"]
                        or g["point_render_manifest_sha256"] != dependencies[str(point_path)]):
                    raise ValueError(f"Gaussian provenance mismatch: {name}/{method}")
                if any(g.get(k) != value for k, value in GAUSSIAN_SETTINGS.items()):
                    raise ValueError(f"Gaussian settings differ from the fixed 010 protocol: {name}/{method}")
                if any(k not in g or not isinstance(g[k], str) or not g[k] for k in GAUSSIAN_RUNTIME_KEYS):
                    raise ValueError(f"Missing Gaussian runtime provenance: {name}/{method}")
                runtime = {k: g[k] for k in GAUSSIAN_RUNTIME_KEYS}
                if common_gaussian_runtime is not None and runtime != common_gaussian_runtime:
                    raise ValueError(f"Gaussian runtime/backend differs across variants: {name}/{method}")
                common_gaussian_runtime = runtime
                if (g["geometry_code_sha256"] != vp0.sha256(geometry_code)
                        or g["code_sha256"] != vp0.sha256(gaussian_code)
                        or not np.allclose(g["scales_in_input_pixel_widths"], [.825, .825, .18], rtol=0, atol=1e-14)):
                    raise ValueError("Gaussian code or scales changed")
                metadata[name][method] = g
                folders[name][method] = folder
    patch_manifest = Path(common_point["patch_manifest"])
    if not patch_manifest.is_absolute():
        patch_manifest = patch_manifest.resolve()
    patch = _read(patch_manifest, dependencies)
    if patch["status"] != "passed" or dependencies[str(patch_manifest)] != common_point["patch_manifest_sha256"]:
        raise ValueError("Patch manifest changed")
    tables = {}
    for file in ("points.npz", "observations.npz", "pieces.npz"):
        p = patch_manifest.parent / file
        dependencies[str(p)] = vp0.sha256(p)
        if dependencies[str(p)] != patch["output_sha256"][file]:
            raise ValueError(f"Patch table changed: {file}")
        if file != "points.npz":
            with np.load(p, allow_pickle=False) as a:
                tables[file[:-4]] = dict(a)
    return dict(config=config, frames=frames, shape=shape, metadata=metadata, folders=folders,
                reference=reference, reference_file=reference_file, dependencies=dependencies,
                tables=tables, target_ids=target_ids, path_hash=path_hash)


def checked_frame(context, frame, point_only, traces):
    """Check saved decisions against select() and reuse them in the Gaussian run."""
    stem = f'{frame["index"]:03d}'
    obs, pieces = context["tables"]["observations"], context["tables"]["pieces"]
    nobs, npieces = len(obs["piece_id"]), len(pieces["piece_id"])
    data = {"point": {}}
    if not point_only:
        data["gaussian"] = {}
    candidate_reference = None
    selections = []
    for variant in context["config"]["variants"]:
        name = variant["id"]
        m = context["metadata"][name]["point"]
        score_reference = None
        saved = {}
        for method in METHODS:
            folder = context["folders"][name]["point"] / f"VP2_{method}"
            file = folder / "VP2_buffers" / f"{stem}.npz"
            digest = vp0.sha256(file)
            if m["point_buffer_sha256"][method][file.name] != digest:
                raise ValueError(f"Changed point buffer {file}")
            traces[str(file)] = digest
            image = folder / "VP2_rgb" / f"{stem}.png"
            traces[str(image)] = vp0.sha256(image)
            rgb, buf = load_frame(folder, stem, 2)
            _check_raster(rgb, buf, context["shape"])
            selected, available, score = (buf[k] for k in (
                "selected_observation", "available_observation", "observation_score"))
            if (selected.shape != (npieces,) or available.shape != (nobs,) or available.dtype != bool
                    or selected.dtype.kind not in "iu" or score.shape != (nobs,) or not np.isfinite(score).all()
                    or np.any(selected < -1) or np.any(selected >= nobs)):
                raise ValueError("Invalid saved observation arrays")
            if (array_sha(score, np.float64) != m["score_by_frame"][stem]
                    or array_sha(available, bool) != m["available_by_frame"][stem]
                    or array_sha(selected, np.int32) != m["selection_by_frame"][stem][method]):
                raise ValueError("Changed score, candidate, or selection arrays")
            if score_reference is not None and not np.array_equal(score_reference, score):
                raise ValueError("B3 and B4 did not receive identical scores")
            score_reference = score
            if candidate_reference is not None and not np.array_equal(candidate_reference, available):
                raise ValueError("Candidate visibility changed across variants or methods")
            candidate_reference = available
            expected, fallback = select(method, obs, pieces, available, None, scores=score)
            if not np.array_equal(selected, expected) or not np.array_equal(buf["fallback"], fallback):
                raise ValueError("Saved selection differs from the shared select() rule")
            chosen = selected[selected >= 0]
            if (not available[chosen].all()
                    or not np.array_equal(obs["piece_id"][chosen], np.flatnonzero(selected >= 0))):
                raise ValueError("Selected observation is not eligible for its piece")
            if "winner" in buf and not np.array_equal(buf["valid"], buf["winner"] >= 0):
                raise ValueError("Point validity differs from its winner array")
            data["point"][(name, method)] = (rgb, {k: buf[k] for k in ("valid", "source_id")})
            saved[method] = {k: buf[k] for k in ("selected_observation", "fallback")}
            if not point_only:
                folder = context["folders"][name][method]
                g = context["metadata"][name][method]
                if g["point_buffer_sha256"][file.name] != digest:
                    raise ValueError("Gaussian render used another observation buffer")
                gfile = folder / "VP5_buffers" / f"{stem}.npz"
                gimage = folder / "VP5_rgb" / f"{stem}.png"
                traces[str(gfile)], traces[str(gimage)] = vp0.sha256(gfile), vp0.sha256(gimage)
                rgbg, bufg = load_frame(folder, stem, 5)
                _check_raster(rgbg, bufg, context["shape"])
                if not np.array_equal(bufg["selected_observation"], selected):
                    raise ValueError("Point/Gaussian observation selection is not identical")
                if (bufg["alpha"].shape != context["shape"] or not np.isfinite(bufg["alpha"]).all()
                        or not np.array_equal(bufg["valid"], bufg["alpha"] >= .5)):
                    raise ValueError("Gaussian alpha validity differs from threshold 0.5")
                if int(bufg["submitted_count"]) != int(obs["count"][chosen].sum()):
                    raise ValueError("Gaussian submitted point count differs from saved selection")
                data["gaussian"][(name, method)] = (rgbg, {k: bufg[k] for k in ("valid", "source_id")})
        a, b = (saved[method]["selected_observation"] for method in METHODS)
        both = (a >= 0) & (b >= 0)
        changed = a != b
        source_changed = np.zeros(npieces, bool)
        source_changed[both] = obs["view_id"][a[both]] != obs["view_id"][b[both]]
        selections.append(dict(variant=name, selected_B3=int((a >= 0).sum()), selected_B4=int((b >= 0).sum()),
                               changed_pieces=int(changed.sum()),
                               changed_parents=int(len(np.unique(pieces["parent_id"][changed]))),
                               source_changed_pieces=int(source_changed.sum()),
                               B3_fallback=int(saved["B3"]["fallback"].sum()),
                               B4_new_pieces=int(((a < 0) & (b >= 0)).sum()),
                               B4_lost_pieces=int(((a >= 0) & (b < 0)).sum()),
                               nonfallback_changed=int((both & changed & ~saved["B3"]["fallback"]).sum())))
    return data, selections


def _check_raster(rgb, buf, shape):
    if rgb.dtype != np.uint8 or rgb.shape != (*shape, 3):
        raise ValueError("Expected an 8-bit RGB render on the frozen grid")
    if buf["valid"].shape != shape or buf["valid"].dtype != bool or buf["source_id"].shape != shape:
        raise ValueError("Invalid raster mask/source shape or dtype")


def _means(rows):
    excluded = {"scene_id", "target_id", "frame", "alpha", "backend", "variant", "method"}
    result = {"targets": len(rows)}
    for key in rows[0].keys() - excluded:
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = float(np.mean(values)) if len(values) == len(rows) else None
        result[key + "_valid_targets"] = len(values)
    return result


def write_csv(file, rows):
    if not rows:
        return
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(config_file, out, point_only=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"stage": "VP3", "status": "started", "point_only": bool(point_only),
                "code_sha256": vp0.sha256(__file__),
                "metrics": "8-bit RGB channel MAE; absent pixels cost 255 in full_mae",
                "primary_mask": "intersection of all variants and both methods, independently per frame/backend",
                "secondary_mask": "pairwise B3/B4 intersection for compatibility; not for cross-policy ranking"}
    vp0.write_json(out / "manifest.json", manifest)
    try:
        context = checked_inputs(config_file, point_only)
        config, ref = context["config"], context["reference"]
        records, selections, traces = [], [], {}
        for offset, frame in enumerate(context["frames"]):
            data, selection_rows = checked_frame(context, frame, point_only, traces)
            stem = f'{frame["index"]:03d}'
            target = targets(context["reference_file"].parent, ref, stem, offset)
            truth = target["rgb"]
            if truth.shape != (*context["shape"], 3) or not np.isfinite(truth).all():
                raise ValueError("Reference RGB has an invalid grid or values")
            suffix = ".png" if ref["status"] == "passed_real_holdout" else ".npz"
            target_file = context["reference_file"].parent / "VP0_gt" / (stem + suffix)
            traces[str(target_file)] = vp0.sha256(target_file)
            identity = dict(scene_id=config["scene_id"], target_id=context["target_ids"][offset],
                            frame=frame["index"], alpha=frame["alpha"])
            for backend, rows in data.items():
                records.extend({**identity, "backend": backend, **row}
                               for row in frame_metrics(rows, truth, "D"))
            selections.extend({**identity, **row} for row in selection_rows)
        summary = {"status": "passed_point_only" if point_only else "passed", "scene_id": config["scene_id"],
                   "baseline_id": "D", "backends": ["point"] if point_only else ["point", "gaussian"],
                   "frames": len(context["frames"]), "reference_kind": ref["status"],
                   "aggregation": "arithmetic target means; percentage gains computed per target before averaging",
                   "metric_scope": "all supplied targets/frames; synthetic fixtures are not 010 efficacy results",
                   "gaussian_execution": "not_run" if point_only else "verified_existing_renders",
                   "variants": {}, "factorial": {}, "factorial_valid_frames": {}}
        for variant in config["variants"]:
            name = variant["id"]
            summary["variants"][name] = {}
            for backend in summary["backends"]:
                summary["variants"][name][backend] = {}
                for method in METHODS:
                    rows = [r for r in records if (r["variant"], r["backend"], r["method"]) == (name, backend, method)]
                    summary["variants"][name][backend][method] = _means(rows)
        # A valid 2^3 contrast uses one fixed magnitude for each activated factor.
        weights = {v["id"]: np.array(v["weights"], float) for v in config["variants"]}
        factorial_ok = set(FACTOR_IDS).issubset(weights) and all(
            np.array_equal(weights[k], weights["DCA"] * bits) for k, bits in FACTOR_IDS.items())
        factorial_rows = []
        if factorial_ok and np.all(weights["DCA"] > 0):
            for backend in summary["backends"]:
                summary["factorial"][backend] = {}
                summary["factorial_valid_frames"][backend] = {}
                for method in METHODS:
                    per_frame = []
                    for frame in context["frames"]:
                        for metric in ("common_mae", "full_mae"):
                            values = {r["variant"]: r[metric] for r in records
                                      if (r["backend"], r["method"], r["frame"]) == (backend, method, frame["index"])
                                      and r["variant"] in FACTOR_IDS}
                            effects = factorial_effects(values)
                            for term in ("D", "C", "A", "DC", "DA", "CA", "DCA"):
                                per_frame.append(dict(backend=backend, method=method, frame=frame["index"],
                                                      metric=metric, term=term,
                                                      delta_mae=effects[term] if effects is not None else None))
                    factorial_rows.extend(per_frame)
                    means, counts = summarize_factorial(per_frame, len(context["frames"]))
                    summary["factorial"][backend][method] = means
                    summary["factorial_valid_frames"][backend][method] = counts
            summary["factorial_definition"] = "finite difference averaged over uninvolved factors; aggregate is null unless every supplied frame contributes; negative MAE change is beneficial; descriptive only"
        else:
            summary["factorial_unavailable_reason"] = "Missing matched 2^3 grid or factor magnitudes differ"
        write_csv(out / "metrics.csv", records)
        write_csv(out / "selection.csv", selections)
        write_csv(out / "factorial.csv", factorial_rows)
        vp0.write_json(out / "summary.json", summary)
        manifest.update(status=summary["status"], scene_id=config["scene_id"], reference_kind=ref["status"],
                        camera_path_sha256=context["path_hash"], inputs=context["dependencies"],
                        frame_file_sha256=traces, observation_selection_parity="exact",
                        outputs={p.name: vp0.sha256(p) for p in out.iterdir() if p.name != "manifest.json"})
        vp0.write_json(out / "manifest.json", manifest)
        return summary
    except Exception as exc:
        manifest.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        vp0.write_json(out / "manifest.json", manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--point-only", action="store_true", help="CPU diagnostic; do not emit Gaussian results")
    args = parser.parse_args()
    result = evaluate(args.config, args.out, args.point_only)
    print(json.dumps({k: result[k] for k in ("status", "scene_id", "frames", "backends")}, indent=2))


if __name__ == "__main__":
    main()
