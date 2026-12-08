import importlib
from support import ContractCase


class OptimizerTests(ContractCase):
    requires = ("torch", "torchvision", "fpn_experiment.model",
                "fpn_experiment.config", "fpn_experiment.training")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.torch = importlib.import_module("torch")
        cls.torch.set_num_threads(1)

    def setup_mode(self, mode):
        cfg = self.module("config").baseline_config(mode=mode, seed=42)
        model = self.module("model").build_model(mode=mode, seed=42, weights_path=None)
        optimizer = self.module("training").build_optimizer(model, cfg)
        return cfg, model, optimizer

    def test_head_only_optimizer_excludes_backbone(self):
        cfg, model, optimizer = self.setup_mode("head_only")
        selected = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual({id(p) for p in selected}, {id(p) for p in model.head.parameters()})
        self.assertEqual(len(selected), len({id(p) for p in selected}))
        self.assertTrue(all(group["lr"] == 1e-3 for group in optimizer.param_groups))

    def test_full_optimizer_assigns_correct_lr_without_duplicates(self):
        _, model, optimizer = self.setup_mode("full_finetune")
        rates = {}
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                self.assertNotIn(id(parameter), rates)
                rates[id(parameter)] = group["lr"]
        self.assertEqual(set(rates), {id(p) for p in model.parameters()})
        self.assertTrue(all(rates[id(p)] == 1e-3 for p in model.head.parameters()))
        self.assertTrue(all(rates[id(p)] == 1e-4 for p in model.backbone.parameters()))

    def test_adamw_hyperparameters_apply_to_all_groups(self):
        _, _, optimizer = self.setup_mode("full_finetune")
        self.assertIsInstance(optimizer, self.torch.optim.AdamW)
        for group in optimizer.param_groups:
            self.assertEqual(group["weight_decay"], 1e-4)
            self.assertEqual(tuple(group["betas"]), (0.9, 0.999))
            self.assertEqual(group["eps"], 1e-8)

    def test_cosine_scheduler_has_configured_budget_and_group_ratio(self):
        cfg, _, optimizer = self.setup_mode("full_finetune")
        cfg["max_epochs"] = 4
        scheduler = self.module("training").build_scheduler(optimizer, cfg)
        initial = [g["lr"] for g in optimizer.param_groups]
        for _ in range(2):
            optimizer.step()
            scheduler.step()
        for group, lr in zip(optimizer.param_groups, initial):
            self.assertAlmostEqual(group["lr"], lr * 0.5)
        for _ in range(2):
            optimizer.step()
            scheduler.step()
        self.assertTrue(all(abs(g["lr"]) < 1e-15 for g in optimizer.param_groups))
