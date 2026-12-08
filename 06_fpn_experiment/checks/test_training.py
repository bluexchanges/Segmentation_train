import importlib
import math
from unittest.mock import patch
from support import ContractCase, assert_nested_equal


class TrainingIntegrationTests(ContractCase):
    group = "integration"
    requires = ("torch", "fpn_experiment.training")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.torch = importlib.import_module("torch")
        cls.torch.set_num_threads(1)

    def model(self):
        t = self.torch
        return t.nn.Sequential(t.nn.Conv2d(3, 7, 1), t.nn.BatchNorm2d(7),
                               t.nn.Dropout(p=0.1))

    def batch(self, count=2):
        return {"images": self.torch.randn(count, 3, 4, 4),
                "targets": self.torch.randint(0, 7, (count, 4, 4))}

    def test_train_processes_all_140_samples_including_last_four(self):
        t = self.torch
        observed = []
        model = self.model()
        model.register_forward_pre_hook(lambda m, args: observed.append(args[0].shape[0]))
        batches = [self.batch(n) for n in [8] * 17 + [4]]
        optimizer = t.optim.AdamW(model.parameters(), lr=1e-3)
        result = self.module("training").train_epoch(
            model, batches, optimizer=optimizer, device="cpu")
        self.assertEqual(observed, [8] * 17 + [4])
        self.assertEqual(result["valid_pixels"], 140 * 16)
        self.assertTrue(math.isfinite(result["loss"]))

    def test_nonfinite_loss_stops_before_optimizer_step(self):
        t = self.torch
        model = self.model()
        batch = self.batch()
        batch["images"].fill_(float("nan"))
        optimizer = t.optim.AdamW(model.parameters(), lr=1e-3)
        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            with self.assertRaises(FloatingPointError):
                self.module("training").train_epoch(
                    model, [batch], optimizer=optimizer, device="cpu")
            step.assert_not_called()

    def test_nonfinite_gradient_stops_before_optimizer_step(self):
        t = self.torch
        model = self.model()
        parameter = next(model.parameters())
        hook = parameter.register_hook(lambda grad: t.full_like(grad, float("inf")))
        optimizer = t.optim.AdamW(model.parameters(), lr=1e-3)
        try:
            with patch.object(optimizer, "step", wraps=optimizer.step) as step:
                with self.assertRaises(FloatingPointError):
                    self.module("training").train_epoch(
                        model, [self.batch()], optimizer=optimizer, device="cpu")
                step.assert_not_called()
        finally:
            hook.remove()

    def test_eval_is_native_resolution_and_preserves_model_state(self):
        t = self.torch
        model = self.model()
        model.eval()
        images = t.randn(2, 3, 4, 4)
        targets = [(t.arange(35) % 7).reshape(5, 7),
                   (t.arange(33) % 7).reshape(3, 11)]
        targets[0][0, 0] = 255
        before = {k: v.clone() for k, v in model.state_dict().items()}
        expected_loss, valid = 0.0, 0
        with t.no_grad():
            lowres = model(images)
            for logits, target in zip(lowres, targets):
                native = t.nn.functional.interpolate(
                    logits.unsqueeze(0), size=target.shape, mode="bilinear",
                    align_corners=False)
                expected_loss += t.nn.functional.cross_entropy(
                    native, target.unsqueeze(0), ignore_index=255, reduction="sum").item()
                valid += (target != 255).sum().item()
        result = self.module("training").evaluate(
            model, [{"images": images, "targets": targets, "image_ids": ["a", "b"]}],
            device="cpu")
        self.assertAlmostEqual(result["loss"], expected_loss / valid, places=6)
        self.assertEqual(result["valid_pixels"], valid)
        assert_nested_equal(self, before, model.state_dict())
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_parameter_overflow_after_optimizer_step_is_detected(self):
        t = self.torch
        model = self.model()
        optimizer = t.optim.AdamW(model.parameters(), lr=1e-3)
        original_step = optimizer.step

        def overflowing_step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            with t.no_grad():
                next(model.parameters()).view(-1)[0] = float("inf")
            return result

        with patch.object(optimizer, "step", side_effect=overflowing_step):
            with self.assertRaises(FloatingPointError):
                self.module("training").train_epoch(
                    model, [self.batch()], optimizer=optimizer, device="cpu")

    def test_eval_aggregation_is_independent_of_batch_boundaries(self):
        t = self.torch
        model = self.model()
        model.eval()
        images = t.randn(3, 3, 4, 4)
        targets = [(t.arange(h * w) % 7).reshape(h, w)
                   for h, w in [(3, 7), (5, 9), (2, 14)]]
        api = self.module("training")
        whole = api.evaluate(model, [{"images": images, "targets": targets}], device="cpu")
        parts = api.evaluate(
            model, [{"images": images[:1], "targets": targets[:1]},
                    {"images": images[1:], "targets": targets[1:]}], device="cpu")
        self.assertAlmostEqual(whole["loss"], parts["loss"], places=6)
        self.assertAlmostEqual(whole["miou"], parts["miou"], places=6)
        self.assertEqual(whole["valid_pixels"], parts["valid_pixels"])
