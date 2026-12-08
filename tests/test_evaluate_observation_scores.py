"""Synthetic contract tests only; none of these values are research results."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render.render_patches import select
from experiments.VP3_evaluation import evaluate_observation_scores as ev


def image(values):
    return np.repeat(np.array(values, dtype=np.uint8)[..., None], 3, axis=2)


class MetricTests(unittest.TestCase):
    def test_cross_policy_mask_cannot_gain_from_dropping_hard_pixels(self):
        all_pixels = np.ones((2, 2), bool)
        half = np.array([[True, False], [True, False]])
        data = {}
        for method in ("B3", "B4"):
            data[("D", method)] = (image([[10, 100], [10, 100]]),
                                   {"valid": all_pixels, "source_id": np.zeros((2, 2), int)})
            data[("C", method)] = (image([[5, 0], [5, 0]]),
                                   {"valid": half, "source_id": np.ones((2, 2), int)})
        rows = {(r["variant"], r["method"]): r for r in ev.frame_metrics(data, image([[0, 0], [0, 0]]), "D")}
        self.assertEqual(rows[("D", "B3")]["common_mae"], 10.)
        self.assertEqual(rows[("D", "B3")]["pairwise_common_mae"], 55.)
        self.assertEqual(rows[("C", "B3")]["score_gain_pct_vs_D"], 50.)
        self.assertEqual(rows[("C", "B3")]["full_mae"], 130.)
        self.assertEqual(rows[("C", "B3")]["score_coverage_delta_pp_vs_D"], -50.)

    def test_empty_common_and_zero_error_do_not_become_infinite_gain(self):
        empty = np.zeros((2, 2), bool)
        data = {("D", m): (image([[0, 0], [0, 0]]), {"valid": empty, "source_id": np.full((2, 2), -1)})
                for m in ("B3", "B4")}
        rows = ev.frame_metrics(data, image([[0, 0], [0, 0]]), "D")
        self.assertTrue(all(row["common_mae"] is None for row in rows))
        self.assertTrue(all(row["granularity_gain_pct"] is None for row in rows))
        self.assertTrue(all(row["full_mae"] == 255. for row in rows))
        self.assertIsNone(ev.relative_gain(0., 0.))
        self.assertIsNone(ev.relative_gain(float("nan"), 1.))
        summary = ev._means([{**rows[0], "common_mae": 1.}, rows[1]])
        self.assertIsNone(summary["common_mae"])
        self.assertEqual(summary["common_mae_valid_targets"], 1)
        self.assertEqual(summary["full_mae"], 255.)

    def test_factorial_contrasts_separate_additive_and_interaction_terms(self):
        additive = {name: 50. - 2 * bits[0] - 3 * bits[1] - 4 * bits[2]
                    for name, bits in ev.FACTOR_IDS.items()}
        effects = ev.factorial_effects(additive)
        self.assertEqual(effects, {"D": -2., "C": -3., "A": -4., "DC": 0., "DA": 0., "CA": 0., "DCA": 0.})
        interaction = {name: 50. - 5 * bits[0] * bits[1] for name, bits in ev.FACTOR_IDS.items()}
        self.assertEqual(ev.factorial_effects(interaction)["DC"], -5.)
        self.assertIsNone(ev.factorial_effects({"D": 1.}))

    def test_factorial_summary_requires_every_frame_for_each_contrast(self):
        rows = [dict(metric="common_mae", term="D", delta_mae=-2.),
                dict(metric="common_mae", term="D", delta_mae=None),
                dict(metric="full_mae", term="D", delta_mae=-2.),
                dict(metric="full_mae", term="D", delta_mae=-4.)]
        means, counts = ev.summarize_factorial(rows, expected_frames=2)
        self.assertIsNone(means["common_mae"]["D"])
        self.assertEqual(counts["common_mae"]["D"], 1)
        self.assertEqual(means["full_mae"]["D"], -3.)
        self.assertEqual(counts["full_mae"]["D"], 2)


class EvaluationFixture:
    """Tiny saved-array protocol fixture, not a synthetic rendering benchmark."""

    def __init__(self, root):
        self.root = Path(root)
        self.obs = {"piece_id": np.array([0, 0, 1, 1]), "view_id": np.array([0, 1, 0, 1]),
                    "local_patch_id": np.array([0, 0, 0, 1]), "count": np.ones(4, dtype=np.int32)}
        self.pieces = {"piece_id": np.array([0, 1]), "parent_id": np.array([0, 0]),
                       "candidate_first": np.array([0, 2])}
        patches = self.root / "patches"
        patches.mkdir()
        np.savez_compressed(patches / "points.npz", synthetic_fixture=np.zeros(4))
        np.savez_compressed(patches / "observations.npz", **self.obs)
        np.savez_compressed(patches / "pieces.npz", **self.pieces)
        vp0.write_json(patches / "manifest.json", {"status": "passed", "output_sha256": {
            p.name: vp0.sha256(p) for p in patches.glob("*.npz")}})
        reference = self.root / "reference"
        (reference / "VP0_gt").mkdir(parents=True)
        Image.fromarray(image([[0, 0], [0, 0]])).save(reference / "VP0_gt" / "000.png")
        vp0.write_json(reference / "camera_path.json", {"grid_hw": [2, 2], "source_ids": ["input_a", "input_b"],
            "frames": [{"index": 0, "alpha": .5, "target_id": "heldout_c"}]})
        vp0.write_json(reference / "manifest.json", {"status": "passed_real_holdout",
            "camera_path_sha256": vp0.sha256(reference / "camera_path.json"),
            "views": [{"id": "input_a", "grid_hw": [2, 2]}, {"id": "input_b", "grid_hw": [2, 2]}],
            "targets": [{"id": "heldout_c", "rgb_sha256": vp0.sha256(reference / "VP0_gt" / "000.png")}]})
        variants = []
        self.buffers = {}
        for name, weights, scores in (("D", [1., 0., 0.], [0., 1., 0., 1.]),
                                     ("C", [0., 1., 0.], [1., 0., 1., .5])):
            point = self.root / name / "point"
            point.mkdir(parents=True)
            score = np.array(scores, dtype=np.float64)
            available = np.ones(4, bool)
            m = {"status": "passed", "methods": ["B3", "B4"],
                 "camera_path_sha256": vp0.sha256(reference / "camera_path.json"),
                 "normal_checks": True, "footprint": "nearest", "B4_hysteresis": 0., "reverse": False,
                 "scoring": {"weights": weights, "incidence": "target", "confidence": "mean_within_image_percentile",
                             "unit": "original_source_patch"},
                 "patch_manifest_sha256": vp0.sha256(patches / "manifest.json"),
                 "patch_manifest": str(patches / "manifest.json"),
                 "input_sha256": {str(patches / "manifest.json"): vp0.sha256(patches / "manifest.json")},
                 "code_sha256": {str(Path(ev.__file__).resolve()): vp0.sha256(ev.__file__)},
                 "baseline_world_units": 1., "original_patch_mapping_sha256": "fixture_mapping",
                 "score_by_frame": {"000": ev.array_sha(score, np.float64)},
                 "available_by_frame": {"000": ev.array_sha(available, bool)},
                 "selection_by_frame": {"000": {}}, "point_buffer_sha256": {"B3": {}, "B4": {}}}
            for method in ("B3", "B4"):
                folder = point / ("VP2_" + method)
                (folder / "VP2_rgb").mkdir(parents=True)
                (folder / "VP2_buffers").mkdir()
                chosen, fallback = select(method, self.obs, self.pieces, available, None, scores=score)
                mask = np.ones((2, 2), bool)
                rgb = image([[10, 10], [10, 10]]) if name == "D" else image([[5, 5], [5, 5]])
                Image.fromarray(rgb).save(folder / "VP2_rgb" / "000.png")
                buf = {"valid": mask, "winner": np.zeros((2, 2), np.int32),
                       "source_id": np.zeros((2, 2), np.int16), "selected_observation": chosen,
                       "available_observation": available, "observation_score": score, "fallback": fallback}
                bpath = folder / "VP2_buffers" / "000.npz"
                np.savez_compressed(bpath, **buf)
                self.buffers[(name, method)] = bpath
                m["selection_by_frame"]["000"][method] = ev.array_sha(chosen, np.int32)
                m["point_buffer_sha256"][method]["000.npz"] = vp0.sha256(bpath)
            vp0.write_json(point / "manifest.json", m)
            variants.append({"id": name, "weights": weights, "point": str(point)})
        self.config = self.root / "config.json"
        vp0.write_json(self.config, {"scene_id": "synthetic_contract_fixture", "path": str(reference / "camera_path.json"),
            "reference": str(reference / "manifest.json"), "baseline_id": "D", "variants": variants})

    def add_saved_gaussian_fixture(self):
        """Fabricated contract arrays for tests, never a claimed GPU execution."""
        config = json.loads(self.config.read_text())
        code = Path(ev.__file__).parents[1] / "VP5_gaussian_render" / "render_gaussians.py"
        for variant in config["variants"]:
            point = Path(variant["point"])
            metadata = json.loads((point / "manifest.json").read_text())
            for method in ("B3", "B4"):
                folder = self.root / variant["id"] / ("gaussian_" + method)
                (folder / "VP5_rgb").mkdir(parents=True)
                (folder / "VP5_buffers").mkdir()
                point_buffer = self.buffers[(variant["id"], method)]
                with np.load(point_buffer) as arrays:
                    selected = arrays["selected_observation"]
                rgb = image([[10, 10], [10, 10]]) if variant["id"] == "D" else image([[5, 5], [5, 5]])
                Image.fromarray(rgb).save(folder / "VP5_rgb" / "000.png")
                np.savez_compressed(folder / "VP5_buffers" / "000.npz", valid=np.ones((2, 2), bool),
                                    alpha=np.ones((2, 2), np.float32), source_id=np.zeros((2, 2), np.int16),
                                    selected_observation=selected, submitted_count=int((selected >= 0).sum()))
                vp0.write_json(folder / "manifest.json", {
                    **ev.GAUSSIAN_SETTINGS, "status": "passed", "method": method,
                    "fixture_only": "No GPU was executed; this is a saved-array contract test",
                    "torch": "synthetic-fixture", "gsplat": "synthetic-fixture", "cuda": "synthetic-fixture",
                    "camera_path_sha256": metadata["camera_path_sha256"],
                    "patch_manifest_sha256": metadata["patch_manifest_sha256"],
                    "point_render_manifest_sha256": vp0.sha256(point / "manifest.json"),
                    "geometry_code_sha256": vp0.sha256(code.with_name("gaussian_geometry.py")),
                    "code_sha256": vp0.sha256(code), "scales_in_input_pixel_widths": [.825, .825, .18],
                    "point_buffer_sha256": {"000.npz": vp0.sha256(point_buffer)}})
                variant["gaussian_" + method] = str(folder)
        vp0.write_json(self.config, config)


class ProtocolTests(unittest.TestCase):
    def test_point_only_is_explicit_and_reads_full_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = EvaluationFixture(temp)
            summary = ev.evaluate(fixture.config, Path(temp) / "evaluation", point_only=True)
            self.assertEqual(summary["status"], "passed_point_only")
            self.assertEqual(summary["gaussian_execution"], "not_run")
            self.assertEqual(summary["backends"], ["point"])
            self.assertEqual(summary["variants"]["C"]["point"]["B4"]["score_gain_pct_vs_D"], 50.)
            self.assertTrue((Path(temp) / "evaluation" / "selection.csv").exists())

    def test_changed_buffer_fails_without_result_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = EvaluationFixture(temp)
            np.savez_compressed(fixture.buffers[("C", "B4")], changed=np.zeros(1))
            output = Path(temp) / "failed_eval"
            with self.assertRaisesRegex(ValueError, "Changed point buffer"):
                ev.evaluate(fixture.config, output, point_only=True)
            self.assertEqual(json.loads((output / "manifest.json").read_text())["status"], "failed")
            self.assertFalse((output / "summary.json").exists())

    def test_input_target_leakage_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = EvaluationFixture(temp)
            file = Path(temp) / "reference" / "manifest.json"
            reference = json.loads(file.read_text())
            reference["targets"][0]["id"] = "input_a"
            vp0.write_json(file, reference)
            with self.assertRaisesRegex(ValueError, "overlap"):
                ev.checked_inputs(fixture.config, point_only=True)

    def test_fake_full_run_cannot_silently_skip_gaussians(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = EvaluationFixture(temp)
            with self.assertRaises(KeyError):
                ev.evaluate(fixture.config, Path(temp) / "full_eval", point_only=False)

    def test_saved_gaussian_contract_checks_and_scores_both_backends(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = EvaluationFixture(temp)
            fixture.add_saved_gaussian_fixture()
            summary = ev.evaluate(fixture.config, Path(temp) / "saved_array_eval")
            self.assertEqual(summary["backends"], ["point", "gaussian"])
            self.assertEqual(summary["variants"]["C"]["gaussian"]["B4"]["score_gain_pct_vs_D"], 50.)

    def test_gaussian_renderer_setting_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = EvaluationFixture(temp)
            fixture.add_saved_gaussian_fixture()
            file = Path(temp) / "C" / "gaussian_B4" / "manifest.json"
            metadata = json.loads(file.read_text())
            metadata["tangent_scale_multiplier"] = 1.
            vp0.write_json(file, metadata)
            with self.assertRaisesRegex(ValueError, "fixed 010 protocol"):
                ev.checked_inputs(fixture.config)

    def test_gaussian_runtime_change_across_variants_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = EvaluationFixture(temp)
            fixture.add_saved_gaussian_fixture()
            file = Path(temp) / "C" / "gaussian_B4" / "manifest.json"
            metadata = json.loads(file.read_text())
            metadata["gsplat"] = "different-synthetic-fixture-version"
            vp0.write_json(file, metadata)
            with self.assertRaisesRegex(ValueError, "runtime/backend differs"):
                ev.checked_inputs(fixture.config)


if __name__ == "__main__":
    unittest.main()
