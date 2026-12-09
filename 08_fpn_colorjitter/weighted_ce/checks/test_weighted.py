"""Numerical and integration checks; no VOC downloads or full training."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import trial
import torch
from torch.nn import functional as F

torch.set_num_threads(1)


class WeightedLossTests(unittest.TestCase):
    def test_weights_use_train_only_and_are_bounded(self):
        counts = [100000, 1, 30, 100, 50, 80, 90]
        rows = [dict(image_id="train", pixels=counts),
                dict(image_id="val", pixels=[10**9] * 7)]
        splits = dict(train=["train"], val=["val"])
        manifest = dict(stats=dict(train=dict(pixel_counts=counts)))
        weights = trial.weights_from_training(splits, rows, manifest)
        rows[1]["pixels"] = [1] * 7
        self.assertEqual(weights, trial.weights_from_training(splits, rows, manifest))
        self.assertEqual(weights[0], 1 / 3)
        self.assertEqual(weights[1], 3)
        self.assertTrue(all(1 / 3 <= w <= 3 for w in weights))
        with self.assertRaises(ValueError):
            trial.class_weights([1, 0, 1, 1, 1, 1, 1])
        manifest["stats"]["train"]["pixel_counts"] = [1] * 7
        with self.assertRaisesRegex(ValueError, "disagree"):
            trial.weights_from_training(splits, rows, manifest)

    def test_weighted_mean_matches_manual_value_and_ignores_void_gradient(self):
        logits = torch.tensor([[[[2., 0., 20.]], [[0., 1., -20.]]]], requires_grad=True)
        target = torch.tensor([[[0, 1, 255]]])
        loss_sum, mass = trial.weighted_loss_sum(logits, target, [1., 3.])
        manual = (-F.log_softmax(logits, dim=1)[0, 0, 0, 0]
                  - 3 * F.log_softmax(logits, dim=1)[0, 1, 0, 1]) / 4
        self.assertEqual(mass.item(), 4)
        torch.testing.assert_close(loss_sum / mass, manual)
        (loss_sum / mass).backward()
        self.assertTrue(torch.equal(logits.grad[:, :, :, 2], torch.zeros(1, 2, 1)))

    def test_uniform_weights_reproduce_unweighted_ce_and_padding_has_no_effect(self):
        torch.manual_seed(7)
        logits = torch.randn(2, 7, 3, 5, requires_grad=True)
        target = torch.randint(0, 7, (2, 3, 5))
        target[0, 0, 0] = 255
        a, mass = trial.weighted_loss_sum(logits, target, [1.] * 7)
        torch.testing.assert_close(a / mass, F.cross_entropy(logits, target, ignore_index=255))
        padded = F.pad(logits, (0, 4, 0, 3))
        gt = F.pad(target, (0, 4, 0, 3), value=255)
        b, bmass = trial.weighted_loss_sum(padded, gt, [1.] * 7)
        torch.testing.assert_close(a / mass, b / bmass)
        with self.assertRaisesRegex(ValueError, "All-void"):
            trial.weighted_loss_sum(logits, torch.full_like(target, 255), [1.] * 7)

    def test_training_updates_parameters_and_rejects_nonfinite(self):
        model = torch.nn.Conv2d(3, 7, 1)
        before = model.weight.detach().clone()
        batch = dict(images=torch.rand(2, 3, 5, 7), targets=torch.randint(0, 7, (2, 5, 7)))
        result = trial.train_epoch(model, [batch], optimizer=torch.optim.SGD(model.parameters(), lr=.1),
                                   device="cpu", weights=[1, 2, 3, 1, 2, 3, 1])
        self.assertEqual(result["valid_pixels"], 70)
        self.assertFalse(torch.equal(model.weight, before))
        batch["images"][0, 0, 0, 0] = float("nan")
        with self.assertRaises(FloatingPointError):
            trial.train_epoch(model, [batch], optimizer=torch.optim.SGD(model.parameters(), lr=.1),
                              device="cpu", weights=[1] * 7)


class IntegrationTests(unittest.TestCase):
    def test_config_changes_only_loss_protocol_and_environment(self):
        manifest = dict(actual_train_count=700, stats=dict(train=dict(pixel_counts=[100, 2, 3, 4, 5, 6, 7])))
        before = trial.color_experiment.make_config(trial.MODE, manifest)
        after = trial.make_config(trial.MODE, manifest)
        additions = set(after) - set(before)
        self.assertEqual(additions, {"training_loss", "class_weights", "class_weight_source",
                                     "class_weight_bounds", "loss_normalization", "evaluation_loss"})
        for key in set(before) - {"protocol"}:
            self.assertEqual(before[key], after[key], key)
        with self.assertRaises(ValueError):
            trial.make_config("head_only", manifest)

    def test_engine_is_isolated_and_keeps_unweighted_evaluator(self):
        manifest = dict(actual_train_count=1, stats=dict(train=dict(pixel_counts=[1] * 7)))
        prepared = (dict(train=["a"]), [dict(image_id="a", pixels=[1] * 7)], manifest)
        with patch.object(trial, "_ENGINE", None), patch.object(trial, "protocol_hashes", return_value={}), \
                patch.object(trial.color_data.native, "verify_prepared", return_value=prepared):
            engine = trial.engine()
            self.assertIsNot(engine, trial.reference)
            self.assertEqual(engine.ROOT, ROOT)
            self.assertNotEqual(trial.reference.ROOT, ROOT)
            self.assertIs(engine.loader, trial.color_data.loader)
            self.assertIs(engine.make_config, trial.make_config)
            self.assertEqual(engine.evaluate_native.__code__.co_code,
                             trial.reference.evaluate_native.__code__.co_code)
            self.assertIsNot(engine.train_epoch, trial.reference.train_epoch)

    def test_changed_frozen_08_is_rejected(self):
        with patch.object(trial.color_experiment, "protocol_hashes", return_value={"color_code": "changed"}):
            with self.assertRaisesRegex(ValueError, "Frozen experiment 08"):
                trial.protocol_hashes()

    def test_report_uses_best_epoch_and_retained_08_reference(self):
        spec = importlib.util.spec_from_file_location("weighted_report_test", ROOT / "report.py")
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        baseline = dict(comparison=dict(colorjitter_val_miou=.58, val_iou=[.58] * 7,
                                        best_epoch=14, colorjitter_gap=.3))
        history = [dict(epoch=i, val_miou=v, val_iou=[v] * 7, train_val_gap=.2)
                   for i, v in ((1, .6), (2, .5))]
        status = dict(best_epoch=1, best_val_miou=.6, epoch=2, stop_reason="early_stopping")
        result = report.compare(history, status, baseline)
        self.assertEqual(result["best_epoch"], 1)
        self.assertAlmostEqual(result["delta_val_miou"], .02)
        status["best_val_miou"] = .7
        with self.assertRaisesRegex(ValueError, "disagree"):
            report.compare(history, status, baseline)

    def test_entrypoint_status_does_not_import_training(self):
        spec = importlib.util.spec_from_file_location("weighted_run_test", ROOT / "run.py")
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        with patch.object(trial, "engine", side_effect=AssertionError("training")), \
                patch("builtins.print"):
            self.assertEqual(run.main(["status"]), 0)


if __name__ == "__main__":
    unittest.main()
