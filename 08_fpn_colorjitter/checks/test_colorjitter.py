"""Small CPU contracts only: no CNN training or checkpoint mutation."""
from pathlib import Path
from contextlib import ExitStack
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import torch
import color_data as data
import experiment
import expanded_train as reference

torch.set_num_threads(1)


class ColorJitterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "JPEGImages").mkdir()
        (self.root / "SegmentationClass").mkdir()
        rgb = (np.arange(37 * 59 * 3).reshape(37, 59, 3) % 200 + 20).astype(np.uint8)
        Image.fromarray(rgb).save(self.root / "JPEGImages/a.jpg")
        mask = np.zeros((37, 59), dtype=np.uint8)
        mask[:, 10:20], mask[0, 0] = 5, 255
        Image.fromarray(mask).save(self.root / "SegmentationClass/a.png")
        for module in (data, data.native):
            context = patch.object(module, "VOC", self.root)
            context.start()
            self.addCleanup(context.stop)

    def test_validation_exactly_matches_reference_without_sampling_color(self):
        with patch.object(data, "sample_color_parameters", side_effect=AssertionError("eval jitter")):
            actual = data.ColorDataset(["a"], training=False)[0]
        expected = data.native.NativeDataset(["a"], training=False)[0]
        self.assertTrue(torch.equal(actual["image"], expected["image"]))
        self.assertTrue(torch.equal(actual["target"], expected["target"]))

    def test_color_changes_rgb_but_preserves_native_mask_and_flip(self):
        params = dict(applied=True, factors=dict(brightness=.85, contrast=1.15, saturation=.9),
                      order=["brightness", "contrast", "saturation"])
        for epoch in range(1, 5):
            with patch.object(data, "sample_color_parameters", return_value=params):
                actual = data.ColorDataset(["a"], training=True, epoch=epoch)[0]
            expected = data.native.NativeDataset(["a"], training=True, epoch=epoch)[0]
            self.assertEqual(actual["image"].shape, (3, 37, 59))
            self.assertTrue(torch.equal(actual["target"], expected["target"]))
            self.assertEqual(int((actual["target"] == 255).sum()), 1)
            self.assertFalse(torch.equal(actual["image"], expected["image"]))

    def test_skipping_jitter_exactly_matches_reference_training(self):
        with patch.object(data, "sample_color_parameters", return_value={"applied": False}):
            actual = data.ColorDataset(["a"], training=True, epoch=3)[0]
        expected = data.native.NativeDataset(["a"], training=True, epoch=3)[0]
        self.assertTrue(torch.equal(actual["image"], expected["image"]))
        self.assertTrue(torch.equal(actual["target"], expected["target"]))

    def test_replay_is_independent_of_global_rng_and_epoch_changes_treatment(self):
        random.seed(73)
        torch.manual_seed(73)
        np.random.seed(73)
        state = random.getstate(), torch.get_rng_state().clone(), np.random.get_state()
        params = data.sample_color_parameters(seed=42, epoch=3, image_id="a")
        first = data.ColorDataset(["a"], training=True, epoch=3)[0]
        self.assertEqual(random.getstate(), state[0])
        self.assertTrue(torch.equal(torch.get_rng_state(), state[1]))
        self.assertTrue(np.array_equal(np.random.get_state()[1], state[2][1]))
        random.random()
        torch.rand(20)
        np.random.random(20)
        second = data.ColorDataset(["a"], training=True, epoch=3)[0]
        self.assertTrue(torch.equal(first["image"], second["image"]))
        self.assertEqual(params, data.sample_color_parameters(seed=42, epoch=3, image_id="a"))
        self.assertNotEqual(params, data.sample_color_parameters(seed=42, epoch=4, image_id="a"))
        for i in range(40):
            sampled = data.sample_color_parameters(seed=42, epoch=i, image_id="a")
            for name, factor in sampled["factors"].items():
                self.assertLessEqual(abs(factor - 1), data.COLOR_JITTER[name] + 1e-12)

    def test_loader_retains_order_shapes_and_padding_contract(self):
        rows = [dict(image_id="a", width=59, height=37)]
        actual = next(iter(data.loader(["a"], rows, torch.Generator().manual_seed(42), training=True, epoch=4)))
        expected = next(iter(data.native.loader(["a"], rows, torch.Generator().manual_seed(42), training=True, epoch=4)))
        self.assertEqual(actual["image_ids"], expected["image_ids"])
        self.assertEqual(actual["sizes"], [(37, 59)])
        self.assertEqual(actual["images"].shape, (1, 3, 64, 64))
        self.assertTrue(torch.equal(actual["targets"], expected["targets"]))
        self.assertTrue(torch.all(actual["images"][:, :, 37:, :] == 0))
        self.assertTrue(torch.all(actual["targets"][:, 37:, :] == 255))


class IntegrationTests(unittest.TestCase):
    def test_entrypoint_import_resolves_to_new_experiment(self):
        import run
        self.assertEqual(Path(run.__file__).resolve().parent, ROOT)

    def test_configuration_changes_only_photometric_treatment(self):
        manifest = {"actual_train_count": 700}
        with patch.object(reference, "environment", return_value={"fixed": "test"}):
            for mode in ("head_only", "full_finetune"):
                before, after = reference.make_config(mode, manifest), experiment.make_config(mode, manifest)
                ignored = {"augmentation", "protocol", "color_jitter"}
                self.assertEqual({k: v for k, v in before.items() if k not in ignored},
                                 {k: v for k, v in after.items() if k not in ignored})

    def test_engine_is_isolated_and_parent_code_is_unchanged(self):
        before = data.native.protocol_hashes()
        engine = experiment.engine()
        self.assertIsNot(engine, reference)
        self.assertEqual(engine.ROOT, ROOT)
        self.assertEqual(reference.ROOT, data.PARENT)
        self.assertEqual(data.native.ROOT, data.PARENT)
        self.assertIs(engine.loader, data.loader)
        self.assertIs(engine.make_config, experiment.make_config)
        self.assertEqual(before, data.native.protocol_hashes())
        experiment.protocol_hashes()  # Also compare current parent hashes with its frozen lock.

    def test_parent_change_is_rejected(self):
        with patch.object(data.native, "protocol_hashes", return_value={
                "base_code": "changed", "expanded_code": "changed", "pretrained": "changed"}):
            with self.assertRaisesRegex(ValueError, "Frozen parent source changed"):
                experiment.protocol_hashes()

    def test_report_uses_raw_best_epoch_not_last_epoch(self):
        from report import completed_run, compare_results, recommendations
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "runs/seed_42/full_finetune"
            folder.mkdir(parents=True)
            from fpn_experiment.io import json_write
            json_write(folder / "status.json", dict(status="completed", best_epoch=2, epoch=3,
                       best_val_miou=.56, elapsed_seconds=20, stop_reason="early_stopping"))
            history = [dict(epoch=i, val_miou=score, train_val_gap=.3, val_iou=[score] * 7)
                       for i, score in ((1, .5), (2, .56), (3, .54))]
            json_write(folder / "history.json", history)
            run = completed_run(root, "full_finetune")
            result = compare_results("full_finetune", run, run)
            self.assertEqual(result["best_epoch"], 2)
            self.assertEqual(result["colorjitter_val_miou"], .56)
            self.assertEqual(result["delta_val_miou"], 0)
            self.assertTrue(any("did not improve" in line for line in recommendations(result)))
            self.assertTrue(any("Raising the epoch limit alone" in line for line in recommendations(result)))

    def test_report_exports_comparison_and_overlays_without_test_inference(self):
        import report
        from fpn_experiment.io import json_write, json_read

        class BackgroundModel(torch.nn.Module):
            def load_state_dict(self, state, strict=True):
                pass

            def forward(self, images):
                return torch.zeros(images.shape[0], 7, *images.shape[-2:])

        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            base = Path(temp)
            old, new, voc = base / "07", base / "08", base / "voc"
            hashes = dict(base_code="a", expanded_code="b", pretrained="c", color_code="d")
            old_hashes = {k: v for k, v in hashes.items() if k != "color_code"}
            for root, source_hashes, score in ((old, old_hashes, .55), (new, hashes, .56)):
                folder = root / "runs/seed_42/full_finetune"
                folder.mkdir(parents=True)
                json_write(root / "experiment.lock.json", dict(source_hashes=source_hashes))
                json_write(folder / "config.json", dict(mode="full_finetune", augmentation=root.name))
                json_write(folder / "status.json", dict(status="completed", best_epoch=2, epoch=3,
                           best_val_miou=score, elapsed_seconds=20, stop_reason="early_stopping"))
                json_write(folder / "history.json", [dict(epoch=2, val_miou=score,
                           train_val_gap=.3, val_iou=[score] * 7, train_eval_miou=score + .3,
                           val_loss=.4)])
                (folder / "best.pt").write_bytes(b"synthetic trusted checkpoint")
            (voc / "JPEGImages").mkdir(parents=True)
            (voc / "SegmentationClass").mkdir()
            Image.new("RGB", (23, 17), (40, 80, 120)).save(voc / "JPEGImages/a.jpg")
            Image.fromarray(np.full((17, 23), 5, dtype=np.uint8)).save(voc / "SegmentationClass/a.png")
            for module, name, value in ((report, "ROOT", new), (report, "PARENT", old),
                                        (report, "VOC", voc), (data.native, "VOC", voc)):
                stack.enter_context(patch.object(module, name, value))
            stack.enter_context(patch.object(report, "configure"))
            stack.enter_context(patch.object(report, "protocol_hashes", return_value=hashes))
            stack.enter_context(patch.object(data.native, "verify_prepared", return_value=(
                {"val": ["a"], "test": ["must_not_be_loaded"]}, [], {"split_hashes": {"val": "v"}})))
            stack.enter_context(patch.object(report, "build_model", side_effect=lambda **kw: BackgroundModel()))
            stack.enter_context(patch.object(report, "read_checkpoint", side_effect=lambda path: dict(
                epoch=2, model={}, source_hashes=old_hashes if path.is_relative_to(old) else hashes)))
            report.render("full_finetune")
            output = new / "report/full_finetune"
            self.assertFalse(json_read(output / "comparison.json")["test_evaluated"])
            for name in ("REPORT.md", "learning_curves.png", "qualitative_val.png", "overlays/a_overlay.png"):
                self.assertTrue((output / name).is_file(), name)
            with Image.open(output / "overlays/a_mask.png") as mask:
                self.assertEqual(mask.size, (23, 17))


if __name__ == "__main__":
    unittest.main()
