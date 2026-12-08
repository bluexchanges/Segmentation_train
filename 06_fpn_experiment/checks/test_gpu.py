import importlib
import math
from support import ContractCase


class GPUPreflightTests(ContractCase):
    group = "gpu"
    needs_cuda = True
    requires = ("torch", "torchvision", "fpn_experiment.model",
                "fpn_experiment.config", "fpn_experiment.training")

    def test_both_modes_support_real_baseline_backward_with_strict_determinism(self):
        t = importlib.import_module("torch")
        old_deterministic = t.are_deterministic_algorithms_enabled()
        old_warn_only = t.is_deterministic_algorithms_warn_only_enabled()
        old_benchmark = t.backends.cudnn.benchmark
        t.use_deterministic_algorithms(True)
        t.backends.cudnn.benchmark = False
        try:
            for mode in ("head_only", "full_finetune"):
                with self.subTest(mode=mode):
                    model = self.module("model").build_model(
                        mode=mode, seed=42, weights_path=None).cuda()
                    cfg = self.module("config").baseline_config(mode=mode, seed=42)
                    optimizer = self.module("training").build_optimizer(model, cfg)
                    t.cuda.reset_peak_memory_stats()
                    model.train()
                    images = t.randn(8, 3, 320, 320, device="cuda", dtype=t.float32)
                    target = t.randint(0, 7, (8, 320, 320), device="cuda")
                    result = self.module("training").train_epoch(
                        model, [{"images": images, "targets": target}],
                        optimizer=optimizer, device="cuda")
                    self.assertTrue(math.isfinite(result["loss"]))
                    self.assertEqual(result["valid_pixels"], 8 * 320 * 320)
                    self.assertTrue(all(t.isfinite(p.grad).all().item()
                                        for p in model.parameters() if p.grad is not None))
                    t.cuda.synchronize()
                    self.assertGreater(t.cuda.max_memory_allocated(), 0)
                    self.assertTrue(all(t.isfinite(p).all().item() for p in model.parameters()))
                    del result, images, target, optimizer, model
                    t.cuda.empty_cache()
        finally:
            t.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)
            t.backends.cudnn.benchmark = old_benchmark
