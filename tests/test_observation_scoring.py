"""CPU contracts, using constructed arrays only; these are not scene results."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import observation_scoring as scoring
from experiments.VP2_render import render_patches as legacy
from experiments.VP2_render.render_patch_priority import patch_score, patch_score_components


def example_tables():
    view = np.array([0, 1, 0, 1, 0, 2], np.int32)
    local = np.array([10, 20, 10, 21, 10, 30], np.int32)
    piece = np.repeat(np.arange(3), 2).astype(np.int32)
    world = np.array([[.1*p+dx, dy, 2.] for p in piece for dx, dy in ((-.08, -.08), (.08, .08))])
    pixels = np.array([0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 0, 1], np.int32)
    points = dict(world_xyz=world, source_frame=np.repeat(view, 2), source_pixel=pixels,
                  local_patch_id=np.repeat(local, 2),
                  rgb=np.array([[20+v*70, 150-v*40, 80] for v in np.repeat(view, 2)], np.uint8))
    obs = dict(view_id=view, local_patch_id=local, piece_id=piece,
               first=np.arange(0, 12, 2, dtype=np.int64), count=np.full(6, 2, np.int64),
               center=world.reshape(6, 2, 3).mean(axis=1),
               aabb_min=world.reshape(6, 2, 3).min(axis=1),
               aabb_max=world.reshape(6, 2, 3).max(axis=1),
               normal=np.tile([0., 0., -1.], (6, 1)), normal_valid=np.ones(6, bool))
    pieces = dict(piece_id=np.arange(3), parent_id=np.zeros(3, np.int32),
                  candidate_first=np.array([0, 2, 4]), candidate_count=np.full(3, 2))
    native = np.repeat([0, 1, 0, 2, 0, 3], 2).astype(np.int64)
    table = dict(view_id=np.array([0, 1, 1, 2]), local_patch_id=np.array([10, 20, 21, 30]),
                 point_patch_id=native, point_count=np.bincount(native),
                 mean_confidence_percentile=np.array([.2, .9, .7, np.nan]),
                 mean_world_xyz=np.array([world[native == i].mean(axis=0) for i in range(4)]),
                 mean_normal_world=np.array([[0., 0., -1.]]*3+[[np.nan]*3]),
                 normal_valid=np.array([True, True, True, False]))
    centers = np.array([[0., 0., 0.], [.2, 0., 0.], [.4, 0., 0.]])
    return points, obs, pieces, table, centers


class ScoreTests(unittest.TestCase):
    def test_legacy_formula_exact_and_missing_policy(self):
        points, obs, pieces, table, centers = example_tables()
        camera = np.array([.18, 0., 0.])
        baseline = .2
        distance = np.linalg.norm(centers[table["view_id"]]-camera, axis=1)/baseline
        reliability = np.nan_to_num(table["mean_confidence_percentile"], nan=.5)
        towards = camera-table["mean_world_xyz"]
        length = np.linalg.norm(towards, axis=1)
        cosine = np.divide(np.sum(towards*table["mean_normal_world"], axis=1), length,
                           out=np.ones_like(length), where=table["normal_valid"] & (length > 0))
        expected = distance+(1-reliability)+.25*(1-np.clip(cosine, 0, 1))
        np.testing.assert_array_equal(patch_score(table, camera, centers, baseline), expected)
        costs = patch_score_components(table, camera, centers, baseline)
        self.assertEqual(costs["confidence"][-1], .5)
        self.assertEqual(costs["incidence"][-1], 0.)
        original = scoring.observation_patch_mapping(points, obs, pieces, table, 3)
        score, _ = scoring.score_observations(table, camera, centers, baseline, original, (1., 1., .25))
        np.testing.assert_array_equal(score, expected[original])

    def test_target_and_capture_incidence_are_distinct(self):
        table = dict(view_id=np.array([0]), mean_confidence_percentile=np.array([1.]),
                     mean_world_xyz=np.array([[0., 0., 0.]]),
                     mean_normal_world=np.array([[0., 0., 1.]]), normal_valid=np.array([True]))
        centers = np.array([[0., 0., 2.], [1., 0., 2.]])
        target = patch_score_components(table, np.array([2., 0., 0.]), centers, 1., "target")
        source = patch_score_components(table, np.array([2., 0., 0.]), centers, 1., "source")
        self.assertEqual(target["incidence"][0], 1.)
        self.assertEqual(source["incidence"][0], 0.)
        np.testing.assert_array_equal(target["distance"], source["distance"])

    def test_all_factor_masks_and_deterministic_ties(self):
        points, obs, pieces, table, centers = example_tables()
        original = scoring.observation_patch_mapping(points, obs, pieces, table, 3)
        available = np.ones(len(obs["count"]), bool)
        for bits in range(8):
            weights = (float(bool(bits & 4)), float(bool(bits & 2)), .25*bool(bits & 1))
            score, costs = scoring.score_observations(table, [.18, 0., 0.], centers, .2, original, weights)
            expected = sum(w*costs[k] for w, k in zip(weights, scoring.COMPONENTS))[original]
            np.testing.assert_array_equal(score, expected)
            self.assertTrue(np.isfinite(score).all())
        zero = np.zeros(len(available))
        for method in ("B3", "B4"):
            chosen, fallback = legacy.select(method, obs, pieces, available, None, scores=zero)
            np.testing.assert_array_equal(chosen, [0, 2, 4])
            self.assertFalse(fallback.any())

    def test_all_points_are_checked_for_native_patch_mapping(self):
        points, obs, pieces, table, centers = example_tables()
        table["point_patch_id"][1] = 1
        with self.assertRaisesRegex(ValueError, "more than one native"):
            scoring.observation_patch_mapping(points, obs, pieces, table, 3)

    def test_source_key_and_contiguous_run_mismatch_rejected(self):
        points, obs, pieces, table, centers = example_tables()
        points["source_frame"][1] = 2
        with self.assertRaisesRegex(ValueError, "Source identifiers disagree"):
            scoring.observation_patch_mapping(points, obs, pieces, table, 3)
        points, obs, pieces, table, centers = example_tables()
        obs["first"][1] += 1
        with self.assertRaisesRegex(ValueError, "partition the complete"):
            scoring.observation_patch_mapping(points, obs, pieces, table, 3)

    def test_malformed_weights_and_features_rejected(self):
        for weights in ((-1, 0, 0), (1, float("nan"), 0), (1, 2), (1, 0, float("inf"))):
            with self.assertRaises(ValueError):
                scoring.checked_weights(weights)
        _, _, _, table, _ = example_tables()
        scoring.validate_features(table, 3)
        table["mean_confidence_percentile"][0] = 1.01
        with self.assertRaisesRegex(ValueError, "Confidence percentiles"):
            scoring.validate_features(table, 3)
        _, _, _, table, _ = example_tables()
        table["mean_normal_world"][0, 2] = -2.
        with self.assertRaisesRegex(ValueError, "unit vectors"):
            scoring.validate_features(table, 3)


def save_fixture(root):
    points, obs, pieces, table, centers = example_tables()
    patches, statistics = root / "patches", root / "statistics"
    patches.mkdir()
    statistics.mkdir()
    views = [dict(id=f"synthetic_source_{i}", center=center.tolist(), grid_hw=[5, 5])
             for i, center in enumerate(centers)]
    frame = dict(center=[.18, 0., 0.], K=[[3., 0., 2.], [0., 3., 2.], [0., 0., 1.]],
                 world_to_camera=[[1., 0., 0., -.18], [0., 1., 0., 0.], [0., 0., 1., 0.]])
    path_file = root / "camera_path.json"
    vp0.write_json(path_file, dict(grid_hw=[5, 5], source_ids=[v["id"] for v in views],
                                  frames=[dict(frame, index=0, alpha=.25), dict(frame, index=1, alpha=.75)]))
    source_manifest = root / "source.json"
    vp0.write_json(source_manifest, dict(status="passed_synthetic_generation", views=views,
                                        camera_path_sha256=vp0.sha256(path_file)))
    for name, arrays in (("points", points), ("observations", obs), ("pieces", pieces)):
        np.savez_compressed(patches / f"{name}.npz", **arrays)
    vp0.write_json(patches / "views.json", views)
    vp0.write_json(patches / "manifest.json", dict(
        status="passed", vp0_manifest=str(source_manifest), vp0_manifest_sha256=vp0.sha256(source_manifest),
        output_sha256={f"{name}.npz":vp0.sha256(patches / f"{name}.npz")
                       for name in ("points", "observations", "pieces")}))
    np.savez_compressed(statistics / "patch_statistics.npz", **table)
    vp0.write_json(statistics / "manifest.json", dict(
        status="passed", patch_manifest_sha256=vp0.sha256(patches / "manifest.json"),
        statistics_sha256=vp0.sha256(statistics / "patch_statistics.npz")))
    return patches, statistics, path_file


class PipelineTests(unittest.TestCase):
    def test_distance_only_matches_existing_renderer_images_and_all_buffers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            patches, statistics, path_file = save_fixture(root)
            before = {p:vp0.sha256(p) for p in root.rglob("*") if p.is_file()}
            new, old = root / "new", root / "old"
            with patch.object(vp0, "runtime", return_value={"fixture": "constructed CPU arrays"}):
                summary = scoring.run(patches, statistics, path_file, new, (1., 0., 0.))
                with patch("sys.argv", ["render_patches", "--patches", str(patches),
                                        "--path", str(path_file), "--out", str(old)]), contextlib.redirect_stdout(io.StringIO()):
                    legacy.main()
            self.assertEqual(summary["distance_baseline_selection_parity"], "exact")
            manifest = json.loads((new / "manifest.json").read_text())
            for stem in ("000", "001"):
                buffers = []
                for method in ("B3", "B4"):
                    relative = Path(f"VP2_{method}")
                    with Image.open(new / relative / "VP2_rgb" / f"{stem}.png") as new_image:
                        with Image.open(old / relative / "VP2_rgb" / f"{stem}.png") as old_image:
                            np.testing.assert_array_equal(np.array(new_image), np.array(old_image))
                    with np.load(new / relative / "VP2_buffers" / f"{stem}.npz") as new_buf:
                        with np.load(old / relative / "VP2_buffers" / f"{stem}.npz") as old_buf:
                            for key in old_buf.files:
                                np.testing.assert_array_equal(new_buf[key], old_buf[key], err_msg=key)
                        buffers.append(dict(new_buf))
                        self.assertEqual(scoring.array_sha256(new_buf["observation_score"]), manifest["score_by_frame"][stem])
                        self.assertEqual(scoring.array_sha256(new_buf["selected_observation"]),
                                         manifest["selection_by_frame"][stem][method])
                np.testing.assert_array_equal(buffers[0]["observation_score"], buffers[1]["observation_score"])
                np.testing.assert_array_equal(buffers[0]["available_observation"], buffers[1]["available_observation"])
            for file, checksum in before.items():
                self.assertEqual(vp0.sha256(file), checksum)

    def test_modified_statistics_rejected_before_any_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            patches, statistics, path_file = save_fixture(root)
            with (statistics / "patch_statistics.npz").open("ab") as handle:
                handle.write(b"tamper")
            out = root / "result"
            with self.assertRaisesRegex(ValueError, "Statistics must match"):
                scoring.run(patches, statistics, path_file, out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
