import importlib
from support import ContractCase, WEIGHTS, assert_nested_equal


class ModelTests(ContractCase):
    requires = ("torch", "torchvision", "fpn_experiment.model")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.torch = importlib.import_module("torch")
        cls.torch.set_num_threads(1)

    def build(self, mode="head_only", seed=42):
        # No download: None means untrained backbone in technical checks only.
        return self.module("model").build_model(mode=mode, seed=seed, weights_path=None)

    def test_feature_shapes_and_output_shape_for_spec_input(self):
        model = self.build()
        model.eval()
        with self.torch.no_grad():
            x = self.torch.zeros(1, 3, 320, 320)
            features = model.extract_features(x)
            self.assertEqual([tuple(t.shape) for t in features],
                             [(1, 64, 80, 80), (1, 128, 40, 40),
                              (1, 256, 20, 20), (1, 512, 10, 10)])
            self.assertEqual(tuple(model(x).shape), (1, 7, 320, 320))

    def test_fpn_uses_all_four_feature_levels(self):
        model = self.build()
        model.head.eval()
        features = [self.torch.randn(2, c, s, s, requires_grad=True)
                    for c, s in [(64, 16), (128, 8), (256, 4), (512, 2)]]
        model.head(features).square().mean().backward()
        for feature in features:
            self.assertIsNotNone(feature.grad)
            self.assertGreater(feature.grad.abs().sum().item(), 0)

    def test_head_is_light_and_contains_no_transposed_convolutions(self):
        model = self.build()
        count = sum(p.numel() for p in model.head.parameters())
        self.assertGreater(count, 540_000)
        self.assertLess(count, 600_000)
        self.assertFalse(any(isinstance(m, self.torch.nn.ConvTranspose2d)
                             for m in model.head.modules()))

    def test_head_only_preserves_backbone_parameters_and_bn_buffers(self):
        model = self.build()
        before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
        head_before = {k: v.clone() for k, v in model.head.state_dict().items()}
        model.train()
        model.eval()
        model.train()  # Trainer must restore the freeze after validation.
        self.assertTrue(model.head.training)
        self.assertFalse(any(p.requires_grad for p in model.backbone.parameters()))
        for module in model.backbone.modules():
            if isinstance(module, self.torch.nn.BatchNorm2d):
                self.assertFalse(module.training)
        optimizer = self.torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3)
        target = self.torch.randint(0, 7, (2, 64, 64))
        loss = self.torch.nn.functional.cross_entropy(
            model(self.torch.randn(2, 3, 64, 64)), target)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        optimizer.step()
        assert_nested_equal(self, before, model.backbone.state_dict())
        self.assertTrue(any(not self.torch.equal(v, model.head.state_dict()[k])
                            for k, v in head_before.items()))

    def test_full_finetune_updates_backbone_and_trains_bn(self):
        model = self.build("full_finetune")
        model.train()
        self.assertTrue(all(p.requires_grad for p in model.backbone.parameters()))
        batchnorms = [m for m in model.backbone.modules()
                      if isinstance(m, self.torch.nn.BatchNorm2d)]
        self.assertTrue(batchnorms)
        self.assertTrue(all(m.training for m in batchnorms))
        parameter = next(model.backbone.parameters())
        before = parameter.detach().clone()
        optimizer = self.torch.optim.AdamW(model.parameters(), lr=1e-4)
        loss = model(self.torch.randn(2, 3, 64, 64)).square().mean()
        loss.backward()
        self.assertIsNotNone(parameter.grad)
        self.assertGreater(parameter.grad.abs().sum().item(), 0)
        optimizer.step()
        self.assertFalse(self.torch.equal(before, parameter))
        self.assertTrue(any(m.num_batches_tracked.item() > 0 for m in batchnorms))

    def test_same_seed_initializes_both_modes_identically(self):
        a = self.build("head_only", seed=42)
        self.torch.rand(50)
        b = self.build("full_finetune", seed=42)
        assert_nested_equal(self, a.head.state_dict(), b.head.state_dict())
        assert_nested_equal(self, a.backbone.state_dict(), b.backbone.state_dict())

    def test_full_finetune_remains_trainable_after_validation(self):
        model = self.build("full_finetune")
        model.train()
        model.eval()
        model.train()
        self.assertTrue(all(p.requires_grad for p in model.backbone.parameters()))
        batchnorms = [m for m in model.backbone.modules()
                      if isinstance(m, self.torch.nn.BatchNorm2d)]
        self.assertTrue(batchnorms)
        self.assertTrue(all(m.training for m in batchnorms))

    def test_eval_does_not_update_buffers_and_is_repeatable(self):
        model = self.build("full_finetune")
        model.eval()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        x = self.torch.randn(2, 3, 64, 64)
        with self.torch.no_grad():
            first, second = model(x), model(x)
        self.assertTrue(self.torch.equal(first, second))
        assert_nested_equal(self, before, model.state_dict())

    def test_local_pretrained_backbone_is_loaded_without_modification(self):
        self.assertTrue(WEIGHTS.is_file(), f"Missing local pretrained file: {WEIGHTS}")
        state = self.torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        model = self.module("model").build_model(
            mode="head_only", seed=42, weights_path=WEIGHTS)
        expected = importlib.import_module("torchvision.models").resnet18(weights=None)
        expected.load_state_dict(state)
        expected_features = self.torch.nn.Sequential(*list(expected.children())[:-2])
        expected_features.eval()
        model.eval()
        x = self.torch.randn(1, 3, 64, 64)
        with self.torch.no_grad():
            self.torch.testing.assert_close(
                model.extract_features(x)[-1], expected_features(x), rtol=0, atol=0)
