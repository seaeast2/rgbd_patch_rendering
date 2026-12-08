"""CPU tests for the selective B4 policy and baseline-compatible replay."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from experiments.VP0_data import freeze_manifest as vp0
from experiments.VP2_render import selective_b4 as sb4


class SelectiveB4Tests(unittest.TestCase):
    def test_selection_cases(self):
        b3 = np.array([0, -1, 2, 3, 4, 5, 6, 7, -1])
        b4 = np.array([0, 1, -1, 8, 9, 10, 11, 12, -1])
        scores = np.array([0., 0., 3., 1., 3., 3., 3., 2., 1., 1., 1., 1., 1.75])
        decisions = {9: (4, -1, 0, 0), 10: (5, 1, 8, 1), 11: (6, 2, 10, 9)}
        result, reasons, _, _, _, gain = sb4.selective(b3, b4, scores, 0.5, decisions.__getitem__)
        np.testing.assert_array_equal(result, [0, 1, 2, 3, 4, 5, 11, 7, -1])
        np.testing.assert_array_equal(reasons, [0, 1, 2, 3, 4, 5, 6, 3, 0])
        self.assertAlmostEqual(gain[7], 0.25)
        result, _, *_ = sb4.selective(b3, b4, scores, 0.5)
        np.testing.assert_array_equal(result, [0, 1, 2, 3, 9, 10, 11, 7, -1])

    def test_distinct_donor_and_unique_pixels(self):
        world = np.array([[0., 0., 2.], [0.2, 0., 2.], [2., 0., 2.]])
        source = (np.array([[2., 2.]]), np.eye(3), np.eye(3, 4))
        donor = (np.array([[2., 4.]]), np.eye(3), np.eye(3, 4))
        self.assertEqual(sb4.check_depth(world, 0, [source], 0.03, 1, 0.5, 0.5), (4, -1, 0, 0))
        self.assertEqual(sb4.check_depth(world, 0, [source, donor], 0.03, 2, 0.5, 0.5), (6, 1, 2, 1))
        self.assertEqual(sb4.check_depth(world, 0, [source, donor], 0.03, 2, 0.5, 0.8), (5, 1, 2, 1))
        self.assertEqual(sb4.check_depth(world, 0, [source, donor], 0.03, 3, 0.5, 0.5), (4, -1, 0, 0))

    def test_empty_donor_is_not_disagreement(self):
        world = np.array([[0., 0., 2.]])
        absent = (np.array([[np.nan]]), np.eye(3), np.eye(3, 4))
        self.assertEqual(sb4.check_depth(world, 0, [absent, absent], 0.03, 1, 0.5, 0.8), (4, -1, 0, 0))

    def test_cli_replays_and_outputs_gaussian_input(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            patch = root / "patch"
            patch.mkdir()
            shape = [3, 6]
            k = np.array([[2., 0., 0.], [0., 2., 0.], [0., 0., 1.]])
            views = []
            for j in range(2):
                e = np.eye(3, 4)
                e[0, 3] = -j
                views.append(dict(id=f"v{j}", grid_hw=shape, K=k.tolist(), world_to_camera=e.tolist(),
                                  center=[float(j), 0., 0.]))
            vp0_file = root / "vp0.json"
            vp0.write_json(patch / "views.json", views)
            path = root / "path.json"
            vp0.write_json(path, dict(grid_hw=shape, source_ids=["v0", "v1"],
                                     frames=[dict(index=30, alpha=.5, **{key: views[1][key]
                                         for key in ("K", "world_to_camera", "center")})]))
            vp0.write_json(vp0_file, dict(views=views, camera_path_sha256=vp0.sha256(path)))
            xyz = np.array([[2., 1., 2.], [2., 1., 2.], [4., 1., 2.], [4., 1., 2.]])
            np.savez(patch / "points.npz", world_xyz=xyz, source_depth=[2., 2., 2., 2.],
                     source_frame=[0, 1, 0, 1], source_pixel=[8, 7, 10, 9],
                     local_patch_id=[0, 10, 0, 11],
                     rgb=np.array([[12, 12, 12], [30, 0, 0], [0, 20, 0], [0, 0, 40]], np.uint8))
            np.savez(patch / "observations.npz", piece_id=[0, 0, 1, 1], view_id=[0, 1, 0, 1],
                     local_patch_id=[0, 10, 0, 11], first=np.arange(4), count=np.ones(4, int),
                     normal_valid=np.zeros(4, bool), normal=np.zeros_like(xyz), center=xyz,
                     aabb_min=xyz, aabb_max=xyz)
            np.savez(patch / "pieces.npz", piece_id=[0, 1], parent_id=[0, 0], candidate_first=[0, 2])
            vp0.write_json(patch / "manifest.json", dict(status="passed", vp0_manifest=str(vp0_file),
                           vp0_manifest_sha256=vp0.sha256(vp0_file),
                           output_sha256={f.name: vp0.sha256(f) for f in patch.glob("*.npz")}))
            baseline, trial = root / "baseline", root / "trial"
            args = ["--patches", str(patch), "--path", str(path)]
            subprocess.run([sys.executable, "-B", "-m", "experiments.VP2_render.render_patches",
                            *args, "--out", str(baseline)], check=True)
            invocation = [sys.executable, "-B", "-m", "experiments.VP2_render.selective_b4", *args,
                          "--point-render", str(baseline), "--min-depth-samples", "1"]
            subprocess.run(invocation + ["--out", str(trial)], check=True)
            with np.load(trial / "VP2_B4/VP2_buffers/030.npz", allow_pickle=False) as out:
                np.testing.assert_array_equal(out["b3_selection"], [1, 2])
                np.testing.assert_array_equal(out["b4_selection"], [1, 3])
                np.testing.assert_array_equal(out["selected_observation"], [1, 3])
                np.testing.assert_array_equal(out["selection_reason"], [0, 6])
                self.assertEqual(int(out["depth_witness_view"][1]), 0)
            with Image.open(trial / "VP2_B4/VP2_rgb/030.png") as im:
                self.assertEqual(im.getpixel((3, 1)), (0, 0, 40))
            self.assertEqual(json.loads((trial / "manifest.json").read_text())["status"], "passed")
            self.assertIn("both_valid_different", (trial / "selection.csv").read_text())
            buffer_file = baseline / "VP2_B4/VP2_buffers/030.npz"
            with np.load(buffer_file) as rows:
                arrays = dict(rows)
            arrays["selected_observation"] = np.array([1, 2])
            np.savez(buffer_file, **arrays)
            fail = subprocess.run(invocation + ["--out", str(root / "fail")], capture_output=True, text=True)
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn("baseline selection or visibility did not reproduce", fail.stderr)


if __name__ == "__main__":
    unittest.main()
