"""Compare fixed 3DGS B3/B4/selective B4 on exactly the same held-out pixels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP5_gaussian_render.evaluate_gaussians import load_frame, targets


MATCH = (
    "patch_manifest_sha256", "camera_path_sha256", "scales_in_input_pixel_widths",
    "tangent_footprint", "tangent_scale_multiplier", "opacity", "eps2d",
    "coverage_alpha_threshold", "background", "geometry_code_sha256", "code_sha256",
    "torch", "gsplat", "cuda", "gpu", "capability",
)
EXPECTED = {"tangent_footprint": "source-pixel", "tangent_scale_multiplier": 1.5,
            "opacity": .9, "eps2d": .3, "coverage_alpha_threshold": .5, "background": "black"}


def measure(truth, renders):
    """Return scalar errors, separating shared-mask RGB from screen coverage."""
    masks = {}
    for label, (rgb, buf) in renders.items():
        v = buf["valid"]
        if truth.ndim != 3 or truth.shape[-1] != 3 or rgb.shape != truth.shape:
            raise ValueError(f"Incompatible RGB shape: {label}")
        if v.dtype != np.bool_ or v.shape != truth.shape[:2]:
            raise ValueError(f"Incompatible validity mask: {label}")
        masks[label] = v
    common = np.logical_and.reduce(list(masks.values()))
    pair = masks["B3"] & masks["B4"]
    changed = common & (renders["B3"][1]["source_id"] != renders["B4"][1]["source_id"])
    row = {"common_fraction": float(common.mean()), "baseline_pair_fraction": float(pair.mean()),
           "baseline_source_changed_on_common_px": int(changed.sum())}
    for label, (rgb, buf) in renders.items():
        valid = masks[label]
        delta = np.abs(rgb.astype(np.int16) - truth).mean(axis=-1)
        row.update({f"coverage_{label}_pct": 100 * float(valid.mean()),
                    f"common_mae_{label}": float(delta[common].mean()) if common.any() else None,
                    f"changed_source_mae_{label}": float(delta[changed].mean()) if changed.any() else None,
                    f"full_mae_{label}": float(np.where(valid, delta, 255).mean())})
        if label in ("B3", "B4"):
            row[f"baseline_pair_mae_{label}"] = float(delta[pair].mean()) if pair.any() else None
        if label not in ("B3", "B4"):
            chosen = buf["selected_observation"]
            b3 = renders["B3"][1]["selected_observation"]
            b4 = renders["B4"][1]["selected_observation"]
            if chosen.shape != b3.shape or b4.shape != b3.shape or not ((chosen == b3) | (chosen == b4)).all():
                raise ValueError(f"{label} must use one of the existing observations for each cell")
            only_one = (b3 >= 0) ^ (b4 >= 0)
            if (chosen[only_one] < 0).any():
                raise ValueError(f"{label} dropped a cell with only one valid observation")
            row[f"disagreements_using_B4_{label}"] = int(((b3 >= 0) & (b4 >= 0) & (b3 != b4) & (chosen == b4)).sum())
            row[f"B4_only_fill_{label}"] = int(((b3 < 0) & (b4 >= 0) & (chosen == b4)).sum())
    return row


def read_case(case):
    scene = case["scene"]
    ref_path = Path(case["reference"])
    ref = json.loads(ref_path.read_text())
    camera = ref_path.parent / "camera_path.json"
    if ref["status"] != "passed_real_holdout" or ref["camera_path_sha256"] != vp0.sha256(camera):
        raise ValueError(f"Wrong holdout reference: {scene}")
    frames = json.loads(camera.read_text())["frames"]
    if not frames or len(frames) != len(ref["targets"]):
        raise ValueError(f"Reference count mismatch: {scene}")
    render_roots = {label: Path(case[label]) for label in ("B3", "B4", "S4", "M4") if label in case}
    if not {"B3", "B4", "S4"} <= render_roots.keys():
        raise ValueError(f"B3, B4 and S4 are required: {scene}")
    files = {label: root / "manifest.json" for label, root in render_roots.items()}
    manifests = {label: json.loads(path.read_text()) for label, path in files.items()}
    base = manifests["B4"]
    for label, manifest in manifests.items():
        if (manifest["status"] != "passed" or manifest["stage"] != "VP5"
                or manifest["variant"] != "fixed point centers, RGB, opacity and scales"
                or manifest["method"] != ("B3" if label == "B3" else "B4")
                or manifest["camera_path_sha256"] != ref["camera_path_sha256"]
                or any(manifest[k] != base[k] for k in MATCH)
                or any(manifest[k] != value for k, value in EXPECTED.items())):
            raise ValueError(f"Incompatible fixed 3DGS render: {scene} {label}")
    if manifests["B3"]["point_render_manifest_sha256"] != base["point_render_manifest_sha256"]:
        raise ValueError(f"B3/B4 must come from one baseline VP2 run: {scene}")
    candidate_inputs = [manifests[label]["point_render_manifest_sha256"] for label in render_roots if label not in ("B3", "B4")]
    if len({base["point_render_manifest_sha256"], *candidate_inputs}) != 1 + len(candidate_inputs):
        raise ValueError(f"Each candidate must use its own VP2 selection run: {scene}")
    rows = []
    hashes = {str(p): vp0.sha256(p) for p in (ref_path, camera, *files.values())}
    for i, frame in enumerate(frames):
        stem = f'{frame["index"]:03d}'
        truth = targets(ref_path.parent, ref, stem, i)["rgb"]
        label = ref["targets"][i]["id"]
        renders = {method: load_frame(folder, stem, 5) for method, folder in render_roots.items()}
        rows.append({"scene": scene, "target": label, **measure(truth, renders)})
        for folder in render_roots.values():
            for path in (folder / "VP5_rgb" / f"{stem}.png", folder / "VP5_buffers" / f"{stem}.npz"):
                hashes[str(path)] = vp0.sha256(path)
    return rows, hashes


def assess(rows):
    """Predeclared primary criterion; negative/undefined results remain reportable."""
    scenes = sorted({row["scene"] for row in rows})
    by_scene = {}
    for scene in scenes:
        group = [r for r in rows if r["scene"] == scene]
        by_scene[scene] = (float(np.mean([r["common_mae_B4"] - r["common_mae_S4"] for r in group]))
                           if all(r["common_mae_S4"] is not None for r in group) else None)
    mean = float(np.mean(list(by_scene.values()))) if None not in by_scene.values() else None
    support = all(r["common_fraction"] >= .5 for r in rows)
    worst_loss = max(r["coverage_B4_pct"] - r["coverage_S4_pct"] for r in rows)
    comparison = {}
    for label in ("B3", "M4"):
        if f"common_mae_{label}" not in rows[0]:
            continue
        differences = [
            float(np.mean([row[f"common_mae_{label}"] - row["common_mae_S4"]
                           for row in rows if row["scene"] == scene]))
            for scene in scenes
        ] if mean is not None else []
        comparison[f"equal_scene_mean_{label}_minus_S4"] = float(np.mean(differences)) if differences else None
    return {**comparison, "scene_mean_B4_minus_S4": by_scene, "equal_scene_mean_B4_minus_S4": mean,
            "min_common_fraction": min(r["common_fraction"] for r in rows),
            "max_coverage_loss_vs_B4_pp": worst_loss,
            "B4_disagreements_retained": sum(r["disagreements_using_B4_S4"] for r in rows),
            "meets_predeclared_threshold": bool(support and mean is not None and mean >= .25 and worst_loss <= 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True, help="JSON list of scene/reference/B3/B4/S4 and optional M4")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    if not isinstance(cases, list) or not cases or len({c["scene"] for c in cases}) != len(cases):
        parser.error("Provide a nonempty case list with unique scene IDs")
    if len({"M4" in c for c in cases}) != 1:
        parser.error("Include M4 for either all or none of a case list")
    rows, hashes = [], {str(args.cases): vp0.sha256(args.cases)}
    for case in cases:
        records, inputs = read_case(case)
        rows.extend(records)
        hashes.update(inputs)
    summary = assess(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "per_target.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary.update(targets=len(rows), inputs_sha256=hashes, evaluator_sha256=vp0.sha256(__file__))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
