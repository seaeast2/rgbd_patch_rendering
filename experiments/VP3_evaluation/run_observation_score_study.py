"""Run a preregistered, scene-disjoint observation-score study.

No command downloads data, regenerates a partition, trains Gaussians, or invents
missing measurements. Evaluation requires a lock selected from development runs.
Run from the repository root with ``python -m ...run_observation_score_study``.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
MASKS = {"N": (0, 0, 0), "D": (1, 0, 0), "C": (0, 1, 0),
         "A": (0, 0, 1), "DC": (1, 1, 0), "DA": (1, 0, 1),
         "CA": (0, 1, 1), "DCA": (1, 1, 1)}
FIXED_RENDERER = {"point_footprint": "nearest", "normal_checks": True, "hysteresis": 0.,
                  "reverse": False, "gaussian_footprint": "source-pixel", "gaussian_scale": 1.5,
                  "opacity": .9, "eps2d": .3, "coverage_alpha_threshold": .5, "training": False}
CODE_FILES = (
    "experiments/VP0_data/freeze_manifest.py",
    "experiments/VP1_patches/patch_statistics.py",
    "experiments/VP2_render/voxel.py",
    "experiments/VP2_render/render.py",
    "experiments/VP2_render/render_patches.py",
    "experiments/VP2_render/render_patch_priority.py",
    "experiments/VP2_render/observation_scoring.py",
    "experiments/VP3_evaluation/evaluate.py",
    "experiments/VP3_evaluation/evaluate_observation_scores.py",
    "experiments/VP3_evaluation/run_observation_score_study.py",
    "experiments/VP5_gaussian_render/gaussian_geometry.py",
    "experiments/VP5_gaussian_render/render_gaussians.py",
    "experiments/VP5_gaussian_render/evaluate_gaussians.py",
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def absolute(path):
    p = Path(path)
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def code_hashes():
    return {name: digest(ROOT / name) for name in CODE_FILES}


def runtime_fingerprint():
    """Called only after GPU preflight; lock the development execution stack."""
    import platform
    import numpy
    import scipy
    import PIL
    import torch
    import gsplat
    return {"python": platform.python_version(), "numpy": numpy.__version__,
            "scipy": scipy.__version__, "pillow": PIL.__version__, "torch": torch.__version__,
            "gsplat": gsplat.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability())}


def validated_config(path):
    config = read(path)
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported study schema")
    if config.get("incidence") not in ("target", "source"):
        raise ValueError("Specify target or source incidence before development")
    if config.get("fixed_renderer") != FIXED_RENDERER:
        raise ValueError("Renderer settings must match the frozen 010 protocol")
    for key in ("mae_atol", "coverage_fraction_atol"):
        value = config["historical_baseline"][key]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Historical reproduction tolerance must be finite and nonnegative: {key}")
    scales = config.get("factor_weights", [])
    if len(scales) != 3 or any(not math.isfinite(x) or x <= 0 for x in scales):
        raise ValueError("Three positive finite factor weights are required")
    variants = config.get("variants", [])
    if len(variants) != 8 or {v["id"] for v in variants} != set(MASKS):
        raise ValueError("Expected the complete eight-cell D/C/A factorial design")
    for v in variants:
        expected = [a * b for a, b in zip(scales, MASKS[v["id"]])]
        if v.get("weights") != expected:
            raise ValueError(f"Weights differ from factorial mask: {v['id']}")
    scenes = config.get("scenes", [])
    ids, groups, images = set(), set(), set()
    for scene in scenes:
        name, group = scene["id"], scene["physical_scene"]
        if not re.fullmatch(r"[a-z0-9_]+", name) or name in ids or group in groups:
            raise ValueError("Each physical scene must occur exactly once; use a safe unique ID")
        if scene.get("split") not in ("development", "evaluation"):
            raise ValueError("Scene split must be development or evaluation")
        sources, targets = scene["input_ids"], scene["target_ids"]
        if (not sources or not targets or len(set(sources)) != len(sources)
                or len(set(targets)) != len(targets) or set(sources) & set(targets)):
            raise ValueError(f"Input/target leakage or duplicate IDs in {name}")
        image_keys = {(scene["dataset"], x) for x in sources + targets}
        if images & image_keys:
            raise ValueError("An image occurs in more than one physical scene/split")
        ids.add(name)
        groups.add(group)
        images |= image_keys
    if {s["split"] for s in scenes} != {"development", "evaluation"}:
        raise ValueError("Both development and evaluation scenes are required")
    policy = config["selection"]
    if (policy.get("backend") != "gaussian" or policy.get("baseline") != "D"
            or policy.get("exclude") != ["N"]):
        raise ValueError("Selection must use fixed Gaussian, baseline D, and exclude N")
    for key in ("max_coverage_loss_pp", "minimum_common_fraction"):
        if not math.isfinite(policy[key]) or policy[key] < 0:
            raise ValueError(f"Invalid selection threshold: {key}")
    if policy["minimum_common_fraction"] > 1:
        raise ValueError("Common fraction must be <= 1")
    return config


def selected_scenes(config, split):
    return [s for s in config["scenes"] if split == "all" or s["split"] == split]


def preflight(config, split, check_gpu=True):
    """Collect every blocking input error, without modifying or loading GT RGB."""
    errors, checked = [], {}

    def check(path, expected=None):
        path = absolute(path)
        if not path.is_file():
            errors.append({"kind": "missing_file", "path": str(path)})
            return False
        value = digest(path)
        checked[str(path)] = value
        if expected and value != expected:
            errors.append({"kind": "hash_mismatch", "path": str(path), "expected": expected,
                           "observed": value})
            return False
        return True

    for filename, expected in config["frozen_implementation_sha256"].items():
        check(filename, expected)
    check(config["historical_baseline"]["path"], config["historical_baseline"]["sha256"])
    for scene in selected_scenes(config, split):
        patch_dir, ref_file, path_file = map(absolute, (scene["patches"], scene["reference"], scene["path"]))
        p_ok = check(patch_dir / "manifest.json", scene["patch_manifest_sha256"])
        r_ok = check(ref_file, scene["reference_sha256"])
        check(path_file, scene["camera_path_sha256"])
        views_ok = check(patch_dir / "views.json")
        if p_ok:
            patch = read(patch_dir / "manifest.json")
            if patch.get("status") != "passed" or patch.get("intersection") != "footprint":
                errors.append({"kind": "wrong_patch_policy", "scene": scene["id"]})
            for name in ("points.npz", "observations.npz", "pieces.npz"):
                check(patch_dir / name, patch["output_sha256"][name])
            check(patch["vp0_manifest"], patch["vp0_manifest_sha256"])
        if r_ok:
            ref = read(ref_file)
            if (ref.get("status") != "passed_real_holdout" or not ref.get("input_only_fit")
                    or [v["id"] for v in ref["views"]] != scene["input_ids"]
                    or [v["id"] for v in ref["targets"]] != scene["target_ids"]):
                errors.append({"kind": "reference_or_split_mismatch", "scene": scene["id"]})
            if views_ok and read(patch_dir / "views.json") != ref["views"]:
                errors.append({"kind": "views_metadata_mismatch", "scene": scene["id"]})
            for i, target in enumerate(ref["targets"]):
                check(ref_file.parent / "VP0_gt" / f"{i:03d}.png", target["rgb_sha256"])
            # Statistics require original confidence and depth, unless provided intact.
            if not scene.get("statistics"):
                for view in ref["views"]:
                    check(view["prediction"], view["prediction_sha256"])
        if scene.get("statistics"):
            stat = absolute(scene["statistics"])
            if check(stat / "manifest.json"):
                sm = read(stat / "manifest.json")
                if sm.get("patch_manifest_sha256") != scene["patch_manifest_sha256"]:
                    errors.append({"kind": "statistics_for_other_patches", "scene": scene["id"]})
                check(stat / "patch_statistics.npz", sm["statistics_sha256"])
    for mod in ("numpy", "scipy", "PIL", "torch", "gsplat"):
        if importlib.util.find_spec(mod) is None:
            errors.append({"kind": "missing_python_module", "module": mod})
    if check_gpu and importlib.util.find_spec("torch") is not None:
        import torch
        if not torch.cuda.is_available():
            errors.append({"kind": "cuda_unavailable"})
    return {"status": "ready" if not errors else "blocked", "split": split,
            "performance_experiment_executed": False, "errors": errors, "checked_inputs": checked}


def command(module, *args):
    return [sys.executable, "-m", module, *(str(x) for x in args)]


def invoke(argv, log):
    with Path(log).open("w", encoding="utf-8") as stream:
        subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def check_feature_support(statistics):
    """A wholly missing factor is unavailable, not an observed zero effect."""
    import numpy as np
    with np.load(Path(statistics) / "patch_statistics.npz", allow_pickle=False) as arrays:
        confidence = arrays["mean_confidence_percentile"]
        normals = arrays["normal_valid"]
        result = {"native_patches": len(confidence),
                  "finite_confidence_patches": int(np.isfinite(confidence).sum()),
                  "valid_normal_patches": int(normals.sum())}
    if not result["finite_confidence_patches"] or not result["valid_normal_patches"]:
        raise ValueError(f"Cannot test a wholly missing confidence or normal factor: {result}")
    return result


def scene_commands(config, scene, out):
    """Return concrete argv lists; no shell interpolation is used."""
    folder = out / scene["id"]
    statistics = absolute(scene["statistics"]) if scene.get("statistics") else folder / "statistics"
    tasks = []
    if not scene.get("statistics"):
        tasks.append(("statistics", command("experiments.VP1_patches.patch_statistics", "--patches",
                                           absolute(scene["patches"]), "--out", statistics)))
    variants = []
    for variant in config["variants"]:
        dest = folder / variant["id"]
        point = dest / "point"
        options = ["--patches", absolute(scene["patches"]), "--statistics", statistics,
                   "--path", absolute(scene["path"]), "--weights", *variant["weights"],
                   "--incidence", config["incidence"], "--out", point]
        if scene.get("alternate_path_manifest"):
            options += ["--alternate-path-manifest", absolute(scene["alternate_path_manifest"])]
        tasks.append((variant["id"] + "_point", command("experiments.VP2_render.observation_scoring", *options)))
        record = {"id": variant["id"], "weights": variant["weights"], "point": str(point)}
        for method in ("B3", "B4"):
            gs = dest / ("gaussian_" + method)
            record["gaussian_" + method] = str(gs)
            tasks.append((variant["id"] + "_" + method, command(
                "experiments.VP5_gaussian_render.render_gaussians", "--patches", absolute(scene["patches"]),
                "--path", absolute(scene["path"]), "--point-render", point, "--method", method,
                "--footprint", "source-pixel", "--scale", "1.5", "--out", gs)))
        variants.append(record)
    evaluation = {"scene_id": scene["id"], "path": str(absolute(scene["path"])),
                  "reference": str(absolute(scene["reference"])), "baseline_id": "D", "variants": variants}
    return tasks, evaluation


def csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    value = row.get(key)
    if value is None or value == "":
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def validate_rows(config, rows, split):
    """Reject partial/duplicate targets and any evidence from the other split."""
    expected = {(s["id"], target, str(frame), backend, variant["id"], method)
                for s in selected_scenes(config, split)
                for frame, target in enumerate(s["target_ids"])
                for backend in ("point", "gaussian")
                for variant in config["variants"] for method in ("B3", "B4")}
    keys = [(r["scene_id"], r["target_id"], str(r["frame"]), r["backend"], r["variant"], r["method"])
            for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Metrics must contain the exact split, target, variant, backend and method matrix")
    for row in rows:
        for key in ("coverage", "common_fraction", "pairwise_common_fraction"):
            value = number(row, key)
            if value is None or not 0 <= value <= 1:
                raise ValueError(f"Invalid metric fraction: {key}")


def baseline_reproduction(config, scenes, out):
    """Check the stored 010 per-target record, not rounded thesis display numbers."""
    baseline_file = absolute(config["historical_baseline"]["path"])
    if digest(baseline_file) != config["historical_baseline"]["sha256"]:
        raise ValueError("Historical baseline CSV changed")
    legacy = {(r["scene"], r["target"], r["backend"]): r for r in csv_rows(baseline_file)}
    checks = []
    for scene in scenes:
        for row in csv_rows(out / scene["id"] / "evaluation" / "metrics.csv"):
            if row["variant"] != "D":
                continue
            old = legacy[(scene["id"], row["target_id"], row["backend"])]
            current_mae = number(row, "pairwise_common_mae")
            current_coverage = number(row, "coverage")
            mae_diff = None if current_mae is None else abs(current_mae - float(old["common_mae_" + row["method"]]))
            coverage_diff = None if current_coverage is None else abs(current_coverage - float(old["coverage_" + row["method"] + "_pct"]) / 100)
            passed = (mae_diff is not None and coverage_diff is not None
                      and mae_diff <= config["historical_baseline"]["mae_atol"]
                      and coverage_diff <= config["historical_baseline"]["coverage_fraction_atol"])
            checks.append({"scene": scene["id"], "target": row["target_id"], "backend": row["backend"],
                           "method": row["method"], "mae_abs_difference": mae_diff,
                           "coverage_abs_difference": coverage_diff, "passed": passed})
    expected = sum(len(s["target_ids"]) for s in scenes) * 4
    passed = len(checks) == expected and all(x["passed"] for x in checks)
    result = {"status": "passed" if passed else "failed", "checks": checks,
              "source": str(baseline_file), "source_sha256": digest(baseline_file)}
    write(out / "baseline_reproduction.json", result)
    if not passed:
        raise ValueError("Distance baseline does not reproduce 010; inspect baseline_reproduction.json")
    return result


def aggregate_rows(config, rows):
    """Target means, then equal scene means, with B3 and B4 kept separate."""
    result = {}
    fields = ("common_mae", "full_mae", "coverage", "common_fraction", "score_gain_pct_vs_D",
              "score_coverage_delta_pp_vs_D", "granularity_gain_pct", "granularity_coverage_delta_pp")
    for variant in config["variants"]:
        result[variant["id"]] = {}
        for backend in ("point", "gaussian"):
            result[variant["id"]][backend] = {}
            for method in ("B3", "B4"):
                subset = [r for r in rows if r["variant"] == variant["id"]
                          and r["backend"] == backend and r["method"] == method]
                scenes = sorted({r["scene_id"] for r in subset})
                scene_means = {}
                for scene in scenes:
                    records = [r for r in subset if r["scene_id"] == scene]
                    scene_means[scene] = {}
                    for key in fields:
                        values = [number(r, key) for r in records]
                        # Never silently omit an empty-mask target from a scene mean.
                        scene_means[scene][key] = mean(values) if values and all(x is not None for x in values) else None
                balanced = {}
                for key in fields:
                    values = [scene_means[s][key] for s in scenes]
                    balanced[key] = mean(values) if values and all(x is not None for x in values) else None
                result[variant["id"]][backend][method] = {"scenes": scene_means, "scene_balanced": balanced}
    return result


def aggregate_factorial(scenes, out):
    """Keep scenes as the independent aggregation units for factorial effects."""
    terms = ("D", "C", "A", "DC", "DA", "CA", "DCA")
    scene_tables = {}
    for scene in scenes:
        rows = csv_rows(out / scene["id"] / "evaluation" / "factorial.csv")
        expected = {(b, m, str(f), metric, term) for b in ("point", "gaussian")
                    for m in ("B3", "B4") for f in range(len(scene["target_ids"]))
                    for metric in ("common_mae", "full_mae") for term in terms}
        keys = [(r["backend"], r["method"], r["frame"], r["metric"], r["term"]) for r in rows]
        if len(set(keys)) != len(keys) or set(keys) != expected:
            raise ValueError("Factorial evidence is missing, duplicated, or incomplete")
        scene_tables[scene["id"]] = rows
    result = {"definition": "finite differences in MAE; negative is beneficial; equal scene weighting",
              "statistical_significance": "not_tested", "effects": []}
    for backend in ("point", "gaussian"):
        for metric in ("common_mae", "full_mae"):
            for term in terms:
                record = {"backend": backend, "metric": metric, "term": term}
                for method in ("B3", "B4"):
                    means = {}
                    for scene, rows in scene_tables.items():
                        values = [number(r, "delta_mae") for r in rows
                                  if (r["backend"], r["method"], r["metric"], r["term"]) ==
                                  (backend, method, metric, term)]
                        means[scene] = mean(values) if values and all(x is not None for x in values) else None
                    vals = list(means.values())
                    record[method] = {"scene_means": means, "scene_balanced_delta_mae":
                                      mean(vals) if vals and all(x is not None for x in vals) else None}
                b3, b4 = (record[m]["scene_balanced_delta_mae"] for m in ("B3", "B4"))
                record["B4_minus_B3_effect"] = b4 - b3 if b3 is not None and b4 is not None else None
                result["effects"].append(record)
    return result


def choose_policy(config, rows):
    """Select once using development RGB, not the B4/B3 ratio alone."""
    validate_rows(config, rows, "development")
    scores, policy = [], config["selection"]
    aggregate = aggregate_rows(config, rows)
    for order, variant in enumerate(config["variants"]):
        name = variant["id"]
        if name in policy["exclude"]:
            continue
        subset = [r for r in rows if r["variant"] == name and r["backend"] == policy["backend"]]
        valid = bool(subset)
        for row in subset:
            gain = number(row, "score_gain_pct_vs_D")
            delta = number(row, "score_coverage_delta_pp_vs_D")
            common = number(row, "common_fraction")
            valid &= (gain is not None and delta is not None and common is not None
                      and delta >= -policy["max_coverage_loss_pp"]
                      and common >= policy["minimum_common_fraction"])
        method_gains = [aggregate[name][policy["backend"]][m]["scene_balanced"]["score_gain_pct_vs_D"]
                        for m in ("B3", "B4")]
        valid &= all(x is not None for x in method_gains)
        score = mean(method_gains) if valid else None
        scores.append({"variant": name, "eligible": bool(valid), "objective": score,
                       "active_factors": sum(MASKS[name]), "order": order})
    eligible = [r for r in scores if r["eligible"]]
    if not eligible:
        raise ValueError("No development policy passed coverage/common-mask gates; do not inspect evaluation to fix it")
    # Round only for deterministic near-tie decisions; reported objectives are unrounded.
    selected = min(eligible, key=lambda r: (-round(r["objective"], 12), r["active_factors"], r["order"]))
    return selected["variant"], scores


def verify_run(config, config_path, out, split):
    manifest_path = out / "manifest.json"
    manifest = read(manifest_path)
    expected_scenes = [s["id"] for s in selected_scenes(config, split)]
    if (manifest.get("status") != "passed" or manifest.get("split") != split
            or manifest.get("config_sha256") != digest(config_path)
            or manifest.get("code_sha256") != code_hashes()
            or manifest.get("scenes") != expected_scenes):
        raise ValueError("Run is incomplete, from another split/config, or code changed")
    for file, sha in manifest["evidence_sha256"].items():
        if digest(out / file) != sha:
            raise ValueError(f"Run evidence changed: {file}")
    for scene in selected_scenes(config, split):
        folder = out / scene["id"] / "evaluation"
        evaluated = read(folder / "manifest.json")
        if evaluated.get("status") != "passed" or evaluated.get("point_only") is not False:
            raise ValueError("A complete Gaussian evaluation is required before locking")
        for file, sha in {**evaluated["inputs"], **evaluated["frame_file_sha256"]}.items():
            if digest(file) != sha:
                raise ValueError(f"Evaluation provenance changed: {file}")
        for name, sha in evaluated["outputs"].items():
            if digest(folder / name) != sha:
                raise ValueError(f"Evaluation output changed: {name}")
    if read(out / "baseline_reproduction.json")["status"] != "passed":
        raise ValueError("Distance reproduction has not passed")
    rows = [r for scene in selected_scenes(config, split)
            for r in csv_rows(out / scene["id"] / "evaluation" / "metrics.csv")]
    validate_rows(config, rows, split)
    return manifest


def verify_lock(config, config_path, lock_path):
    lock = read(lock_path)
    if (lock.get("status") != "frozen_from_development" or lock.get("config_sha256") != digest(config_path)
            or lock.get("code_sha256") != code_hashes()):
        raise ValueError("Evaluation requires a matching development lock and unchanged code/config")
    development = Path(lock["development_run"])
    development_manifest = verify_run(config, config_path, development, "development")
    if lock.get("runtime") != development_manifest.get("runtime"):
        raise ValueError("Locked runtime differs from the development execution record")
    if digest(development / "manifest.json") != lock["development_manifest_sha256"]:
        raise ValueError("Development manifest changed since locking")
    rows = [r for s in selected_scenes(config, "development")
            for r in csv_rows(development / s["id"] / "evaluation" / "metrics.csv")]
    chosen, _ = choose_policy(config, rows)
    if chosen != lock["selected_variant"]:
        raise ValueError("Locked selection does not match development evidence")
    return lock


def run(config, args):
    out = args.out.resolve()
    if out.exists():
        raise ValueError("Output directory already exists; results are never overwritten")
    lock = verify_lock(config, args.config, args.lock) if args.split == "evaluation" else None
    readiness = preflight(config, args.split)
    if readiness["status"] != "ready":
        print(json.dumps(readiness, indent=2))
        raise ValueError("Preflight blocked; restore required inputs/environment before running")
    runtime = runtime_fingerprint()
    if lock is not None and lock.get("runtime") != runtime:
        raise ValueError("Evaluation environment differs from the locked development runtime")
    out.mkdir(parents=True)
    write(out / "preflight.json", readiness)
    scenes = selected_scenes(config, args.split)
    manifest = {"status": "started", "stage": "observation_score_study", "split": args.split,
                "config_sha256": digest(args.config), "code_sha256": code_hashes(), "runtime": runtime,
                "scenes": [s["id"] for s in scenes], "lock_sha256": digest(args.lock) if lock else None,
                "selected_variant": lock["selected_variant"] if lock else None,
                "evaluation_character": "retrospective, previously reported scenes"}
    write(out / "manifest.json", manifest)
    try:
        for scene in scenes:
            folder = out / scene["id"]
            (folder / "logs").mkdir(parents=True)
            tasks, evaluation = scene_commands(config, scene, out)
            statistics = absolute(scene["statistics"]) if scene.get("statistics") else folder / "statistics"
            if scene.get("statistics"):
                write(folder / "feature_support.json", check_feature_support(statistics))
            for label, argv in tasks:
                print(f"{scene['id']}: {label}", flush=True)
                invoke(argv, folder / "logs" / (label + ".log"))
                if label == "statistics":
                    write(folder / "feature_support.json", check_feature_support(statistics))
            eval_config = folder / "evaluation_config.json"
            write(eval_config, evaluation)
            invoke(command("experiments.VP3_evaluation.evaluate_observation_scores", "--config", eval_config,
                           "--out", folder / "evaluation"), folder / "logs" / "evaluation.log")
        rows = [r for s in scenes for r in csv_rows(out / s["id"] / "evaluation" / "metrics.csv")]
        validate_rows(config, rows, args.split)
        baseline_reproduction(config, scenes, out)
        write(out / "scene_balanced_summary.json", aggregate_rows(config, rows))
        write(out / "scene_balanced_factorial.json", aggregate_factorial(scenes, out))
        evidence = [out / "baseline_reproduction.json", out / "scene_balanced_summary.json",
                    out / "scene_balanced_factorial.json"]
        for scene in scenes:
            folder = out / scene["id"] / "evaluation"
            evidence += [folder / name for name in ("manifest.json", "metrics.csv", "summary.json")]
            evidence.append(out / scene["id"] / "feature_support.json")
        manifest.update(status="passed", evidence_sha256={str(p.relative_to(out)): digest(p) for p in evidence})
        write(out / "manifest.json", manifest)
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write(out / "manifest.json", manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--split", choices=("development", "evaluation", "all"), default="all")
    p.add_argument("--out", type=Path)
    p = sub.add_parser("plan")
    p.add_argument("--split", choices=("development", "evaluation"), required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--split", choices=("development", "evaluation"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lock", type=Path)
    p = sub.add_parser("freeze")
    p.add_argument("--development-run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = validated_config(args.config)
    if args.action == "preflight":
        result = preflight(config, args.split)
        if args.out:
            if args.out.exists():
                raise ValueError("Preflight output already exists")
            write(args.out, result)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "ready" else 2
    if args.action == "plan":
        if args.out.exists():
            raise ValueError("Plan output already exists")
        result = {"status": "planned_only", "performance_experiment_executed": False,
                  "config_sha256": digest(args.config), "split": args.split, "scenes": {}}
        for scene in selected_scenes(config, args.split):
            tasks, evaluation = scene_commands(config, scene, args.run_root.resolve())
            result["scenes"][scene["id"]] = {"commands": tasks, "evaluation_config": evaluation}
        write(args.out, result)
        print(f"Planned commands saved to {args.out}; no rendering executed")
        return 0
    if args.action == "freeze":
        if args.out.exists():
            raise ValueError("Lock output already exists")
        development = args.development_run.resolve()
        development_manifest = verify_run(config, args.config, development, "development")
        rows = [r for scene in selected_scenes(config, "development")
                for r in csv_rows(development / scene["id"] / "evaluation" / "metrics.csv")]
        chosen, candidates = choose_policy(config, rows)
        lock = {"status": "frozen_from_development", "config_sha256": digest(args.config),
                "code_sha256": code_hashes(), "runtime": development_manifest["runtime"],
                "development_run": str(development),
                "development_manifest_sha256": digest(development / "manifest.json"),
                "selected_variant": chosen, "candidates": candidates,
                "objective": "equal scenes, then equal B3/B4, target-relative score improvement over D",
                "evaluation_metrics_read_for_selection": False}
        write(args.out, lock)
        print(f"Development selection locked: {chosen}")
        return 0
    if args.split == "evaluation" and args.lock is None:
        parser.error("evaluation requires --lock produced by freeze after development")
    if args.split == "development" and args.lock is not None:
        parser.error("development does not accept an evaluation lock")
    run(config, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
