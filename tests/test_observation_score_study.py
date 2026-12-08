"""Protocol tests on constructed metrics; these are NOT RGB-D experiment results."""

import copy
import csv
from pathlib import Path
import tempfile
import unittest

from experiments.VP3_evaluation import run_observation_score_study as study


CONFIG = study.ROOT / "experiments/VP3_evaluation/configs/observation_score_ablation.json"


def rows_for(config, split="development"):
    rows = []
    for scene in study.selected_scenes(config, split):
        for frame, target in enumerate(scene["target_ids"]):
            for variant in config["variants"]:
                for backend in ("point", "gaussian"):
                    for method in ("B3", "B4"):
                        rows.append({"scene_id": scene["id"], "target_id": target, "frame": str(frame),
                                     "variant": variant["id"], "backend": backend, "method": method,
                                     "common_mae": "10", "full_mae": "12", "coverage": "0.95",
                                     "common_fraction": "0.9", "pairwise_common_fraction": "0.93",
                                     "score_gain_pct_vs_D": "0", "score_coverage_delta_pp_vs_D": "0",
                                     "granularity_gain_pct": "0", "granularity_coverage_delta_pp": "0"})
    return rows


class StudyProtocolTests(unittest.TestCase):
    def setUp(self):
        self.config = study.validated_config(CONFIG)

    def test_known_whole_scene_split_and_complete_factorial(self):
        self.assertEqual([s["id"] for s in study.selected_scenes(self.config, "development")],
                         ["corridor", "pipes", "meadow"])
        self.assertEqual([s["id"] for s in study.selected_scenes(self.config, "evaluation")],
                         ["office", "terrace"])
        self.assertEqual(len(self.config["variants"]), 8)

    def test_same_physical_scene_and_source_target_leakage_rejected(self):
        for kind in ("physical", "image", "factor"):
            c = copy.deepcopy(self.config)
            if kind == "physical":
                c["scenes"][-1]["physical_scene"] = c["scenes"][0]["physical_scene"]
            elif kind == "image":
                c["scenes"][0]["target_ids"] = [c["scenes"][0]["input_ids"][0]]
            else:
                c["variants"][-1]["weights"] = [1, 1, 1]
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "config.json"
                study.write(path, c)
                with self.assertRaises(ValueError):
                    study.validated_config(path)

    def test_distance_wins_exact_tie_and_neutral_is_excluded(self):
        chosen, candidates = study.choose_policy(self.config, rows_for(self.config))
        self.assertEqual(chosen, "D")
        self.assertNotIn("N", [r["variant"] for r in candidates])

    def test_scene_balance_is_not_target_pooling(self):
        rows = rows_for(self.config)
        for row in rows:
            if row["variant"] == "C":
                row["score_gain_pct_vs_D"] = "30" if row["scene_id"] == "corridor" else "0"
        chosen, candidates = study.choose_policy(self.config, rows)
        self.assertEqual(chosen, "C")
        self.assertAlmostEqual(next(x["objective"] for x in candidates if x["variant"] == "C"), 10.)

    def test_coverage_and_empty_mask_gates_prevent_cherry_picking(self):
        rows = rows_for(self.config)
        for row in rows:
            if row["variant"] in ("C", "A", "DC"):
                row["score_gain_pct_vs_D"] = "80"
                if row["variant"] == "C":
                    row["score_coverage_delta_pp_vs_D"] = "-2.01"
                elif row["variant"] == "A":
                    row["common_fraction"] = "0.49"
                else:
                    row["score_gain_pct_vs_D"] = ""
        chosen, _ = study.choose_policy(self.config, rows)
        self.assertEqual(chosen, "D")

    def test_duplicates_missing_rows_and_evaluation_rows_block_selection(self):
        rows = rows_for(self.config)
        for bad in (rows[:-1], rows + [rows[0]], rows + rows_for(self.config, "evaluation")):
            with self.assertRaises(ValueError):
                study.choose_policy(self.config, bad)

    def test_concrete_commands_use_same_weights_and_fixed_gaussians(self):
        with tempfile.TemporaryDirectory() as temp:
            tasks, config = study.scene_commands(self.config, self.config["scenes"][0], Path(temp))
        point = [args for _, args in tasks if "experiments.VP2_render.observation_scoring" in args]
        gs = [args for _, args in tasks if "experiments.VP5_gaussian_render.render_gaussians" in args]
        self.assertEqual(len(point), 8)
        self.assertEqual(len(gs), 16)
        for args in gs:
            self.assertEqual(args[args.index("--footprint") + 1], "source-pixel")
            self.assertEqual(args[args.index("--scale") + 1], "1.5")
        self.assertEqual(config["baseline_id"], "D")
        self.assertEqual(len(config["variants"]), 8)

    def test_missing_lock_and_failed_run_cannot_open_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            study.write(out / "manifest.json", {"status": "failed"})
            with self.assertRaises(ValueError):
                study.verify_run(self.config, CONFIG, out, "development")
            study.write(out / "lock.json", {"status": "planned_only"})
            with self.assertRaises(ValueError):
                study.verify_lock(self.config, CONFIG, out / "lock.json")

    def test_wholly_missing_factor_is_not_an_observed_zero_effect(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            file = folder / "patch_statistics.npz"
            for q, n in (([np.nan, np.nan], [True, False]), ([.2, .7], [False, False])):
                np.savez(file, mean_confidence_percentile=np.array(q), normal_valid=np.array(n))
                with self.assertRaises(ValueError):
                    study.check_feature_support(folder)
            np.savez(file, mean_confidence_percentile=np.array([.2, np.nan]), normal_valid=np.array([True, False]))
            self.assertEqual(study.check_feature_support(folder)["finite_confidence_patches"], 1)

    def test_factorial_aggregation_preserves_scene_balance_and_method_interaction(self):
        scenes = study.selected_scenes(self.config, "development")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for scene in scenes:
                folder = root / scene["id"] / "evaluation"
                folder.mkdir(parents=True)
                records = []
                for backend in ("point", "gaussian"):
                    for method in ("B3", "B4"):
                        for frame in range(len(scene["target_ids"])):
                            for metric in ("common_mae", "full_mae"):
                                for term in ("D", "C", "A", "DC", "DA", "CA", "DCA"):
                                    value = -30. if scene["id"] == "corridor" else 0.
                                    records.append(dict(backend=backend, method=method, frame=frame,
                                                        metric=metric, term=term,
                                                        delta_mae=value * (2 if method == "B4" else 1)))
                with (folder / "factorial.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
            result = study.aggregate_factorial(scenes, root)["effects"][0]
            self.assertAlmostEqual(result["B3"]["scene_balanced_delta_mae"], -10.)
            self.assertAlmostEqual(result["B4_minus_B3_effect"], -10.)
            path = root / scenes[0]["id"] / "evaluation" / "factorial.csv"
            path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
            with self.assertRaises(ValueError):
                study.aggregate_factorial(scenes, root)


if __name__ == "__main__":
    unittest.main()
