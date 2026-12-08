import copy
from support import ContractCase


class BaselineConfigTests(ContractCase):
    requires = ("fpn_experiment.config",)

    def test_default_baseline_matches_spec(self):
        api = self.module("config")
        for mode in ("head_only", "full_finetune"):
            with self.subTest(mode=mode):
                cfg = api.baseline_config(mode=mode, seed=42)
                expected = {
                    "mode": mode, "seed": 42, "split_seed": 42, "num_classes": 7,
                    "image_size": 320, "batch_size": 8, "drop_last": False,
                    "max_epochs": 50, "patience": 10, "min_delta": 0.001,
                    "head_type": "fpn", "head_lr": 1e-3, "weight_decay": 1e-4,
                    "precision": "float32", "amp": False,
                    "gradient_accumulation": 1, "gradient_clipping": None,
                    "pretrained_weights": "IMAGENET1K_V1",
                }
                for key, value in expected.items():
                    self.assertEqual(cfg[key], value, key)
                self.assertEqual(tuple(cfg["betas"]), (0.9, 0.999))
                self.assertEqual(cfg["eps"], 1e-8)
                self.assertEqual(cfg["eta_min"], 0)
                if mode == "full_finetune":
                    self.assertEqual(cfg["backbone_lr"], 1e-4)
                api.validate_config(cfg)

    def test_mode_seed_instances_are_independent(self):
        api = self.module("config")
        first = api.baseline_config(mode="head_only", seed=42)
        saved = copy.deepcopy(first)
        other = api.baseline_config(mode="full_finetune", seed=43)
        other["batch_size"] = 1
        self.assertEqual(first, saved)

    def test_configurable_epoch_budget_is_allowed(self):
        api = self.module("config")
        cfg = api.baseline_config(mode="head_only", seed=42)
        cfg["max_epochs"] = 80
        api.validate_config(cfg)

    def test_invalid_values_are_rejected(self):
        api = self.module("config")
        for key, value in [("mode", "demo"), ("max_epochs", 0),
                           ("patience", 0), ("min_delta", -0.01),
                           ("min_delta", float("nan"))]:
            with self.subTest(key=key, value=value):
                cfg = api.baseline_config(mode="head_only", seed=42)
                cfg[key] = value
                with self.assertRaises(ValueError):
                    api.validate_config(cfg)

    def test_run_plan_has_exactly_six_unique_pairs(self):
        plan = self.module("config").run_plan()
        self.assertEqual(len(plan), 6)
        self.assertEqual({(r["mode"], r["seed"]) for r in plan},
                         {(m, s) for m in ("head_only", "full_finetune")
                          for s in (42, 43, 44)})
