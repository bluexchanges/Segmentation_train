import copy
from support import ContractCase


def complete_rows():
    rows = []
    for seed, a, b in [(42, 0.2, 0.25), (43, 0.3, 0.28), (44, 0.4, 0.46)]:
        rows += [{"seed": seed, "mode": "head_only", "status": "completed", "test_miou": a},
                 {"seed": seed, "mode": "full_finetune", "status": "completed", "test_miou": b}]
    return rows


class ReportingTests(ContractCase):
    requires = ("fpn_experiment.reporting",)

    def test_three_seeds_use_sample_sd(self):
        result = self.module("reporting").summarize(complete_rows())
        self.assertTrue(result["complete"])
        a = result["modes"]["head_only"]
        self.assertEqual(a["n"], 3)
        self.assertAlmostEqual(a["mean"], 0.3)
        self.assertAlmostEqual(a["std"], 0.1)

    def test_deltas_are_joined_by_seed_not_row_position(self):
        rows = complete_rows()
        rows = rows[::2] + list(reversed(rows[1::2]))
        result = self.module("reporting").summarize(rows)
        deltas = result["paired"]["deltas"]
        self.assertEqual(set(deltas), {42, 43, 44})
        for seed, expected in [(42, 0.05), (43, -0.02), (44, 0.06)]:
            self.assertAlmostEqual(deltas[seed], expected)
        self.assertAlmostEqual(result["paired"]["mean"], 0.03)
        self.assertAlmostEqual(result["paired"]["std"], (0.0019) ** 0.5)

    def test_outlier_seed_is_retained(self):
        rows = complete_rows()
        rows[0]["test_miou"] = 0.0
        result = self.module("reporting").summarize(rows)
        self.assertEqual(result["modes"]["head_only"]["n"], 3)
        self.assertAlmostEqual(result["modes"]["head_only"]["mean"], 0.7 / 3)

    def test_failed_run_does_not_masquerade_as_complete(self):
        rows = complete_rows()
        rows[-1].update(status="failed", test_miou=None)
        result = self.module("reporting").summarize(rows)
        self.assertFalse(result["complete"])
        self.assertEqual(result["modes"]["full_finetune"]["n"], 2)
        self.assertEqual(set(result["paired"]["deltas"]), {42, 43})

    def test_duplicate_mode_seed_rejected(self):
        rows = complete_rows()
        rows.append(copy.deepcopy(rows[0]))
        with self.assertRaises(ValueError):
            self.module("reporting").summarize(rows)

    def test_nonfinite_completed_result_rejected(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                rows = complete_rows()
                rows[0]["test_miou"] = value
                with self.assertRaises(ValueError):
                    self.module("reporting").summarize(rows)

    def test_single_seed_does_not_get_a_fake_zero_sd(self):
        rows = complete_rows()[:2]
        result = self.module("reporting").summarize(rows)
        self.assertFalse(result["complete"])
        self.assertIsNone(result["modes"]["head_only"]["std"])
        self.assertIsNone(result["paired"]["std"])
