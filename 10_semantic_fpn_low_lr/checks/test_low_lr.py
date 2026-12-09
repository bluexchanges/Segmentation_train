"""Contract checks only: no real-model backward, optimizer update or training."""
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import low_lr_experiment as trial
import low_lr_report as report
import run
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from fpn_experiment.io import json_read, json_write
from fpn_experiment.training import build_optimizer

torch.set_num_threads(1)


class ConfigurationTests(unittest.TestCase):
    def config_pair(self):
        with patch.object(trial.reference.color_experiment.reference, "environment", return_value={"test": True}):
            return (trial.reference.make_config(trial.MODE, {"actual_train_count": 700}),
                    trial.make_config(trial.MODE, {"actual_train_count": 700}))

    def test_only_backbone_lr_and_protocol_change(self):
        before, after = self.config_pair()
        trial.validate_comparison_configs(before, after)
        self.assertEqual({k for k in set(before) | set(after) if before.get(k) != after.get(k)},
                         {"backbone_lr", "protocol"})
        self.assertEqual(before["backbone_lr"], 1e-4)
        self.assertEqual(after["backbone_lr"], 3e-5)
        self.assertEqual(after["head_lr"], 1e-3)
        with self.assertRaisesRegex(ValueError, "full_finetune only"):
            trial.make_config("head_only", {"actual_train_count": 700})

    def test_unexpected_augmentation_or_head_lr_change_is_rejected(self):
        before, after = self.config_pair()
        for key, value in (("head_lr", 3e-4), ("augmentation", "changed"), ("seed", 43)):
            with self.assertRaisesRegex(ValueError, "Unexpected change"):
                trial.validate_comparison_configs(before, dict(after, **{key: value}))

    def test_actual_optimizer_assigns_new_lr_to_backbone_only(self):
        _, config = self.config_pair()
        model = torch.nn.Module()
        model.head, model.backbone = torch.nn.Linear(2, 3), torch.nn.Linear(2, 2)
        optimizer = build_optimizer(model, config)
        self.assertEqual([g["lr"] for g in optimizer.param_groups], [1e-3, 3e-5])
        self.assertEqual({id(p) for p in optimizer.param_groups[0]["params"]}, {id(p) for p in model.head.parameters()})
        self.assertEqual({id(p) for p in optimizer.param_groups[1]["params"]}, {id(p) for p in model.backbone.parameters()})
        self.assertEqual(optimizer.defaults["weight_decay"], 1e-4)

    def test_reference_engine_model_loader_and_hashes_remain_unchanged(self):
        before = trial.reference.protocol_hashes()
        original = trial.reference.engine()
        isolated = trial.engine()
        self.assertIsNot(isolated, original)
        self.assertEqual(original.ROOT, trial.PARENT)
        self.assertEqual(isolated.ROOT, ROOT)
        self.assertIs(isolated.build_model, original.build_model)
        self.assertIs(isolated.loader, original.loader)
        self.assertEqual(isolated.WEIGHTS, original.WEIGHTS)
        self.assertIs(isolated.make_config, trial.make_config)
        self.assertEqual(trial.reference.protocol_hashes(), before)
        hashes = trial.protocol_hashes()
        self.assertIn("low_lr_code", hashes)
        self.assertTrue(all(hashes[k] == v for k, v in before.items()))

    def test_cli_defaults_to_full_and_routes_report_without_training(self):
        self.assertEqual(Path(run.__file__).parent, ROOT)
        with patch.object(run, "train") as train:
            run.main(["train", "--seed", "42"])
            train.assert_called_once_with(resume=False)
        with patch.object(report, "render") as render, patch.object(run, "train") as train:
            run.main(["report", "--mode", "full_finetune"])
            render.assert_called_once_with()
            train.assert_not_called()

    def test_train_dispatch_is_fresh_and_does_not_reuse_09_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            parent = root / "09"
            folder = parent / "runs/seed_42/full_finetune"
            folder.mkdir(parents=True)
            stack.enter_context(patch.object(trial.reference.color_experiment.reference, "environment", return_value={"test": True}))
            config = trial.reference.make_config(trial.MODE, {"actual_train_count": 700})
            json_write(folder / "config.json", config)
            json_write(folder / "status.json", {"status": "completed"})
            stack.enter_context(patch.object(trial, "PARENT", parent))
            stack.enter_context(patch.object(run, "ROOT", root / "10"))
            stack.enter_context(patch.object(trial.native, "verify_prepared", return_value=({}, [], {"actual_train_count": 700})))
            runner = MagicMock()
            stack.enter_context(patch.object(trial, "engine", return_value=runner))
            stack.enter_context(patch.object(trial, "preflight_is_current", return_value=True))
            preflight = stack.enter_context(patch.object(trial, "preflight"))
            stack.enter_context(patch.object(run, "check"))
            run.train(resume=False)
            runner.fit.assert_called_once_with("full_finetune", resume=False)
            preflight.assert_not_called()
            with self.assertRaisesRegex(FileNotFoundError, "No experiment 10 checkpoint"):
                run.train(resume=True)


def validation_fixture():
    targets = [(torch.arange(h * w) % 7).reshape(h, w) for h, w in ((17, 23), (32, 33))]
    for target in targets:
        target[0, 0] = 255
    items = [dict(image=torch.zeros(3, *target.shape), target=target, image_id=image_id)
             for image_id, target in zip(("a", "b"), targets)]
    batch = trial.native.collate_native(items)
    logits = torch.full((2, 7, 32, 64), -20.)
    logits[:, 6] = 20  # Wrong predictions in padding must never affect scoring.
    for i, target in enumerate(targets):
        h, w = target.shape
        safe = target.clone()
        safe[safe == 255] = 0
        logits[i, :, :h, :w] = F.one_hot(safe, 7).permute(2, 0, 1).float() * 40 - 20

    class Fixed(torch.nn.Module):
        def forward(self, images):
            if images.shape != batch["images"].shape:
                raise AssertionError("Validation batch geometry changed")
            return logits

        def load_state_dict(self, state, strict=True):
            pass

    return batch, targets, Fixed


class EvaluationTests(unittest.TestCase):
    def test_full_batch_geometry_crop_void_and_confusion_are_consistent(self):
        batch, targets, model = validation_fixture()
        result = report.validation_predictions(model(), [batch], description="Synthetic validation")
        self.assertEqual(result["metrics"]["miou"], 1)
        self.assertEqual(result["metrics"]["valid_pixels"], sum(int((t != 255).sum()) for t in targets))
        self.assertEqual(result["predictions"]["a"].shape, (17, 23))
        self.assertEqual(result["predictions"]["b"].shape, (32, 33))
        self.assertEqual(result["sofa"]["precision"], 1)
        self.assertEqual(result["sofa"]["recall"], 1)
        self.assertEqual(sum(map(sum, result["confusion"])), result["metrics"]["valid_pixels"])

    def test_sofa_precision_recall_distinguish_false_positives_and_misses(self):
        cm = torch.zeros(7, 7, dtype=torch.long)
        cm[5, 5], cm[0, 5], cm[5, 0] = 60, 20, 40
        result = report.sofa_scores(cm)
        self.assertEqual(result["precision"], .75)
        self.assertEqual(result["recall"], .6)
        self.assertEqual(result["iou"], .5)

    def test_replay_mismatch_is_rejected(self):
        run_data = {"best": {"val_miou": .69, "val_loss": .37}}
        report.assert_replay({"metrics": {"miou": .69, "loss": .37}}, run_data)
        with self.assertRaisesRegex(ValueError, "Validation replay differs"):
            report.assert_replay({"metrics": {"miou": .5, "loss": .37}}, run_data)

    def test_non_improvement_retains_initial_reference(self):
        lines = report.recommendations({"val_miou": .69}, {"val_miou": .68, "stop_reason": "early_stopping"})
        self.assertTrue(any("retain the initial 09B" in line for line in lines))
        self.assertTrue(any("Increasing the epoch limit alone" in line for line in lines))

    def test_report_exports_comparison_sofa_panels_and_masks_without_test(self):
        batch, targets, model = validation_fixture()
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            base = Path(temp)
            parent, root, voc = base / "09", base / "10", base / "voc"
            old_hashes, new_hashes = {"semantic_code": "reference"}, {"semantic_code": "reference", "low_lr_code": "new"}
            split_hashes = dict(train="train", val="val", test="test")
            manifest = dict(selected_data_sha256="data", split_hashes=split_hashes)
            stack.enter_context(patch.object(trial.reference.color_experiment.reference, "environment", return_value={"test": True}))
            for directory, hashes, factory in ((parent, old_hashes, trial.reference.make_config), (root, new_hashes, trial.make_config)):
                folder = directory / "runs/seed_42/full_finetune"
                folder.mkdir(parents=True)
                config = factory(trial.MODE, {"actual_train_count": 700})
                source_hashes = dict(hashes, data="data", **split_hashes)
                json_write(directory / "experiment.lock.json", dict(
                    config={k: v for k, v in config.items() if k not in ("mode", "seed")}, source_hashes=source_hashes))
                json_write(folder / "config.json", config)
                json_write(folder / "status.json", dict(status="completed", best_epoch=2, best_val_miou=1.,
                           epoch=3, stop_reason="early_stopping", elapsed_seconds=1., trainable_params=1))
                json_write(folder / "history.json", [dict(epoch=i, val_miou=value, val_loss=0.,
                           val_iou=[value] * 7, train_eval_miou=1., train_val_gap=1. - value)
                           for i, value in ((1, .5), (2, 1.), (3, .8))])
                torch.save(dict(epoch=2, model={}, config=config, source_hashes=source_hashes), folder / "best.pt")
            (voc / "JPEGImages").mkdir(parents=True)
            (voc / "SegmentationClass").mkdir()
            rows = []
            for image_id, target in zip(("a", "b"), targets):
                h, w = target.shape
                Image.new("RGB", (w, h), (30, 60, 90)).save(voc / "JPEGImages" / f"{image_id}.jpg")
                labels = np.array([0, 5, 9, 11, 16, 18, 20], dtype=np.uint8)
                safe = target.numpy().copy()
                void = safe == 255
                safe[void] = 0
                raw = labels[safe]
                raw[void] = 255
                Image.fromarray(raw).save(voc / "SegmentationClass" / f"{image_id}.png")
                rows.append(dict(image_id=image_id, width=w, height=h, pixels=[1] * 7))
            stack.enter_context(patch.object(report, "ROOT", root))
            stack.enter_context(patch.object(report, "PARENT", parent))
            stack.enter_context(patch.object(report, "VOC", voc))
            stack.enter_context(patch.object(report, "configure"))
            stack.enter_context(patch.object(report, "protocol_hashes", return_value=new_hashes))
            stack.enter_context(patch.object(trial.reference, "protocol_hashes", return_value=old_hashes))
            stack.enter_context(patch.object(trial.native, "verify_prepared", return_value=(
                {"val": ["a", "b"], "test": ["must_not_be_evaluated"]}, rows, manifest)))
            stack.enter_context(patch.object(report, "loader", return_value=[batch]))
            stack.enter_context(patch.object(report, "build_model", side_effect=lambda **kw: model()))
            report.render()
            output = root / "report/full_finetune"
            comparison = json_read(output / "comparison.json")
            self.assertEqual(comparison["delta_val_miou"], 0)
            self.assertTrue(comparison["validation_replay_matches_history"])
            self.assertFalse(comparison["test_evaluated"])
            self.assertEqual(comparison["sofa_ids"], ["a", "b"])
            for name in ("REPORT.md", "learning_curves.png", "qualitative_val.png", "sofa_val.png",
                         "sofa_diagnostics.json", "overlays/a_overlay.png", "overlays/b_mask.png"):
                self.assertTrue((output / name).exists(), name)
            self.assertFalse((root / "runs/seed_42/head_only").exists())


if __name__ == "__main__":
    unittest.main()
