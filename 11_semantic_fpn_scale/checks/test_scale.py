"""Geometry/config contracts; never run real-model backward or train."""
from contextlib import ExitStack
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scale_data as data
import scale_experiment as trial
import scale_report as report
import run
import numpy as np
from PIL import Image
import torch
from fpn_experiment.io import json_write
from fpn_experiment.training import build_optimizer

torch.set_num_threads(1)


class GeometryTests(unittest.TestCase):
    def test_scale_preserves_labels_void_corners_and_aspect(self):
        target = torch.zeros(20, 30, dtype=torch.long)
        target[:10, 15:] = 2
        target[10:, :15] = 5
        target[10:, 15:] = 255
        image = target.float().expand(3, -1, -1).clone()
        for factor, size in ((.8, (16, 24)), (1.2, (24, 36))):
            x, y = data.resize_pair(image, target, factor)
            self.assertEqual(tuple(y.shape), size)
            self.assertEqual(tuple(x.shape), (3, *size))
            self.assertEqual(set(y.unique().tolist()), {0, 2, 5, 255})
            self.assertEqual(y.dtype, torch.long)
            for row, col, value in ((0, 0, 0), (0, -1, 2), (-1, 0, 5), (-1, -1, 255)):
                self.assertEqual(y[row, col].item(), value)
                self.assertAlmostEqual(x[0, row, col].item(), value, places=4)
            self.assertAlmostEqual(y.shape[1] / y.shape[0], 1.5)

    def test_identity_small_images_and_invalid_geometry(self):
        x, y = torch.rand(3, 3, 5), torch.zeros(3, 5, dtype=torch.long)
        same_x, same_y = data.resize_pair(x, y, 1.)
        self.assertTrue(torch.equal(x, same_x))
        self.assertTrue(torch.equal(y, same_y))
        small_x, small_y = data.resize_pair(x[:, :1, :1], y[:1, :1], .8)
        self.assertEqual(tuple(small_y.shape), (1, 1))
        for factor in (.79, 1.21, float("nan")):
            with self.assertRaises(ValueError):
                data.resize_pair(x, y, factor)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            data.resize_pair(x, y[:, :3], .8)
        with self.assertRaises(ValueError):
            data.ScaleDataset(["x"], training=False, scale_override=1.2)

    def test_sample_scales_repeat_by_id_epoch_without_global_rng_changes(self):
        py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
        first = {i: data.sample_scale(seed=42, epoch=3, image_id=i) for i in ("a", "b", "c")}
        reverse = {i: data.sample_scale(seed=42, epoch=3, image_id=i) for i in ("c", "b", "a")}
        self.assertEqual(first, reverse)
        self.assertTrue(all(.8 <= value <= 1.2 for value in first.values()))
        self.assertNotEqual(first["a"], data.sample_scale(seed=42, epoch=4, image_id="a"))
        self.assertNotEqual(first["a"], data.sample_scale(seed=43, epoch=3, image_id="a"))
        self.assertEqual(random.getstate(), py_state)
        new_np = np.random.get_state()
        self.assertEqual(new_np[0], np_state[0])
        self.assertTrue(np.array_equal(new_np[1], np_state[1]))
        self.assertEqual(new_np[2:], np_state[2:])
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))

    def test_real_file_loader_native_eval_and_train_pair_padding(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            voc = Path(temp)
            (voc / "JPEGImages").mkdir()
            (voc / "SegmentationClass").mkdir()
            ids, rows = ["a", "b"], []
            for image_id, (h, w) in zip(ids, ((41, 65), (55, 39))):
                pixels = (np.arange(h * w).reshape(h, w) % 7).astype(np.uint8)
                labels = np.array([0, 5, 9, 11, 16, 18, 20], dtype=np.uint8)[pixels]
                labels[:5, :5] = 255
                Image.fromarray(labels).save(voc / "SegmentationClass" / f"{image_id}.png")
                Image.new("RGB", (w, h), (60, 90, 120)).save(voc / "JPEGImages" / f"{image_id}.jpg")
                rows.append(dict(image_id=image_id, height=h, width=w))
            stack.enter_context(patch.object(data.reference_data.color, "VOC", voc))
            for training in (False, True):
                before = next(iter(data.reference_data.loader(ids, rows, torch.Generator().manual_seed(42),
                                                              training=training, seed=42, epoch=3)))
                after = next(iter(data.loader(ids, rows, torch.Generator().manual_seed(42),
                                              training=training, seed=42, epoch=3,
                                              **({"scale_override": 1.2} if training else {}))))
                self.assertEqual(before["image_ids"], after["image_ids"])
                if not training:
                    for key in ("images", "targets"):
                        self.assertTrue(torch.equal(before[key], after[key]))
                    self.assertEqual(before["sizes"], after["sizes"])
                else:
                    for i, (h, w) in enumerate(before["sizes"]):
                        self.assertEqual(after["sizes"][i], (round(h * 1.2), round(w * 1.2)))
                        expected_x, expected_y = data.resize_pair(before["images"][i, :, :h, :w],
                                                                 before["native_targets"][i], 1.2)
                        ah, aw = after["sizes"][i]
                        self.assertTrue(torch.equal(expected_y, after["native_targets"][i]))
                        self.assertTrue(torch.equal(expected_x, after["images"][i, :, :ah, :aw]))
                        self.assertTrue((after["targets"][i, ah:, :] == 255).all())
                        self.assertTrue((after["targets"][i, :, aw:] == 255).all())
                        self.assertIn(255, after["native_targets"][i].unique().tolist())
                self.assertEqual(after["images"].shape[-1] % 32, 0)
                self.assertEqual(after["images"].shape[-2] % 32, 0)
            with self.assertRaisesRegex(ValueError, "must not be rescaled"):
                data.loader(ids, rows, torch.Generator(), scale_override=1.2)

    def test_complete_epoch_order_same_as_baseline_and_resume_stable(self):
        ids = [f"id{i}" for i in range(23)]
        rows = [dict(image_id=i, width=30 + j, height=45) for j, i in enumerate(ids)]
        for epoch in (1, 5):
            batches = data.loader(ids, rows, torch.Generator().manual_seed(42), training=True, seed=42, epoch=epoch)
            original = data.reference_data.loader(ids, rows, torch.Generator().manual_seed(42),
                                                   training=True, seed=42, epoch=epoch)
            self.assertEqual(list(batches.batch_sampler), list(original.batch_sampler))
            self.assertEqual(sorted(index for batch in batches.batch_sampler for index in batch), list(range(23)))
            again = data.ScaleDataset(ids, training=True, seed=42, epoch=epoch)
            self.assertEqual(again.epoch, epoch)


class ConfigurationTests(unittest.TestCase):
    def config_pair(self):
        with patch.object(trial.reference.color_experiment.reference, "environment", return_value={"test": True}):
            return (trial.reference.make_config(trial.MODE, {"actual_train_count": 700}),
                    trial.make_config(trial.MODE, {"actual_train_count": 700}))

    def test_scale_only_with_original_learning_rates_and_optimizer(self):
        before, after = self.config_pair()
        trial.validate_comparison_configs(before, after)
        differences = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
        self.assertEqual(differences, trial._CONFIG_CHANGES)
        model = torch.nn.Module()
        model.head, model.backbone = torch.nn.Linear(2, 3), torch.nn.Linear(2, 2)
        optimizer = build_optimizer(model, after)
        self.assertEqual([g["lr"] for g in optimizer.param_groups], [1e-3, 1e-4])
        self.assertEqual(after["loss_backend"], before["loss_backend"])
        self.assertEqual(after["scale_augmentation"]["range"], [.8, 1.2])
        with self.assertRaisesRegex(ValueError, "full_finetune only"):
            trial.make_config("head_only", {"actual_train_count": 700})

    def test_other_changes_or_low_lr_are_rejected(self):
        before, after = self.config_pair()
        for key, value in (("head_lr", 3e-4), ("seed", 43), ("backbone_lr", 3e-5),
                           ("augmentation", "other"), ("scale_augmentation", {}), ("geometry", "square")):
            with self.assertRaises(ValueError):
                trial.validate_comparison_configs(before, dict(after, **{key: value}))

    def test_engine_and_hashes_are_isolated_from_previous_experiments(self):
        before = trial.reference.protocol_hashes()
        original, isolated = trial.reference.engine(), trial.engine()
        self.assertIsNot(original, isolated)
        self.assertEqual(original.ROOT, trial.PARENT)
        self.assertEqual(isolated.ROOT, ROOT)
        self.assertIs(isolated.build_model, original.build_model)
        self.assertIs(isolated.loader, data.loader)
        self.assertIs(original.loader, data.reference_data.loader)
        self.assertEqual(isolated.WEIGHTS, original.WEIGHTS)
        self.assertEqual(trial.reference.protocol_hashes(), before)
        hashes = trial.protocol_hashes()
        self.assertIn("scale_code", hashes)
        self.assertTrue(all(hashes[k] == v for k, v in before.items()))

    def test_cli_defaults_and_report_do_not_start_training(self):
        self.assertEqual(Path(run.__file__).parent, ROOT)
        with patch.object(run, "train") as train:
            run.main(["train", "--seed", "42", "--resume"])
            train.assert_called_once_with(resume=True)
        with patch.object(report, "render") as render, patch.object(run, "train") as train:
            run.main(["report"])
            render.assert_called_once_with()
            train.assert_not_called()

    def test_fresh_train_dispatch_and_missing_resume(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root, parent = Path(temp) / "11", Path(temp) / "09"
            baseline = parent / "runs/seed_42/full_finetune"
            baseline.mkdir(parents=True)
            before, _ = self.config_pair()
            json_write(baseline / "config.json", before)
            json_write(baseline / "status.json", dict(status="completed"))
            stack.enter_context(patch.object(trial.reference.color_experiment.reference, "environment", return_value={"test": True}))
            stack.enter_context(patch.object(trial, "PARENT", parent))
            stack.enter_context(patch.object(run, "ROOT", root))
            stack.enter_context(patch.object(trial.native, "verify_prepared", return_value=({}, [], {"actual_train_count": 700})))
            runner = MagicMock()
            stack.enter_context(patch.object(trial, "engine", return_value=runner))
            stack.enter_context(patch.object(trial, "preflight_is_current", return_value=True))
            preflight = stack.enter_context(patch.object(trial, "preflight"))
            stack.enter_context(patch.object(run, "check"))
            run.train()
            runner.fit.assert_called_once_with("full_finetune", resume=False)
            preflight.assert_not_called()
            with self.assertRaisesRegex(FileNotFoundError, "No experiment 11 checkpoint"):
                run.train(resume=True)


if __name__ == "__main__":
    unittest.main()
