import unittest

import numpy as np

from experiments.VP3_evaluation.evaluate_selective_b4 import assess, measure


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.truth = np.zeros((2, 2, 3), np.uint8)
        self.b3 = self.render([2, 50, 4, 2], [1, 1, 1, 1], [0, -1], 0)
        self.b4 = self.render([8, 6, 4, 2], [1, 1, 1, 1], [1, 2], 1)
        self.s4 = self.render([2, 9, 4, 2], [1, 0, 1, 1], [0, 2], 0)

    def render(self, values, mask, selections, source):
        rgb = np.broadcast_to(np.array(values, np.uint8).reshape(2, 2, 1), self.truth.shape)
        return rgb, {"valid": np.array(mask, bool).reshape(2, 2),
                     "source_id": np.full((2, 2), source),
                     "selected_observation": np.array(selections)}

    def test_shared_mask_and_coverage(self):
        row = measure(self.truth, {"B3": self.b3, "B4": self.b4, "S4": self.s4})
        self.assertEqual(row["baseline_pair_fraction"], 1)
        self.assertEqual(row["common_fraction"], .75)
        self.assertAlmostEqual(row["common_mae_B4"], 14/3)
        self.assertAlmostEqual(row["common_mae_S4"], 8/3)
        self.assertEqual(row["full_mae_S4"], 263/4)
        self.assertEqual(row["B4_only_fill_S4"], 1)
        self.assertFalse(assess([{**row, "scene": "a"}])["meets_predeclared_threshold"])

    def test_no_common(self):
        self.s4[1]["valid"][:] = False
        row = measure(self.truth, {"B3": self.b3, "B4": self.b4, "S4": self.s4})
        self.assertIsNone(row["common_mae_S4"])
        self.assertIsNone(assess([{**row, "scene": "a"}])["equal_scene_mean_B4_minus_S4"])

    def test_reject_third_observation(self):
        self.s4[1]["selected_observation"][0] = 9
        with self.assertRaises(ValueError):
            measure(self.truth, {"B3": self.b3, "B4": self.b4, "S4": self.s4})

    def test_equal_scene_weight(self):
        row = measure(self.truth, {"B3": self.b3, "B4": self.b4, "S4": self.s4})
        row["coverage_S4_pct"] = 100
        a = {**row, "scene": "a", "common_mae_S4": row["common_mae_B4"] - 1}
        b = {**row, "scene": "b", "common_mae_S4": row["common_mae_B4"] + .5}
        answer = assess([a, a, a, b])
        self.assertAlmostEqual(answer["equal_scene_mean_B4_minus_S4"], .25)
        self.assertTrue(answer["meets_predeclared_threshold"])


if __name__ == "__main__":
    unittest.main()
