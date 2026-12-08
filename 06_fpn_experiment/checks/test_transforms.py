import importlib
from unittest.mock import patch
from support import ContractCase


class TransformTests(ContractCase):
    requires = ("numpy", "PIL.Image", "torch", "fpn_experiment.transforms",
                "fpn_experiment.data")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.np = importlib.import_module("numpy")
        cls.torch = importlib.import_module("torch")
        cls.Image = importlib.import_module("PIL.Image")
        cls.torch.set_num_threads(1)

    def fixture(self, height=320, width=320):
        mask = self.np.ones((height, width), dtype=self.np.uint8)
        mask[:, width // 2:] = 2
        image = self.np.zeros((height, width, 3), dtype=self.np.uint8)
        image[:, width // 2:, 0] = 255
        return self.Image.fromarray(image), self.Image.fromarray(mask)

    def transform(self, scale=1.0, top=0, left=0, flip=False):
        image, mask = self.fixture()
        return self.module("transforms").apply_train_transform(
            image, mask, {"scale": scale, "top": top, "left": left, "flip": flip})

    def test_voc_mapping_preserves_void_and_maps_other_objects_to_background(self):
        raw = self.np.arange(21, dtype=self.np.uint8).reshape(3, 7)
        raw = self.np.concatenate([raw, self.np.full((1, 7), 255, dtype=self.np.uint8)])
        result = self.module("data").remap_mask(raw)
        expected = self.np.array(
            [[0, 0, 0, 0, 0, 1, 0], [0, 0, 2, 0, 3, 0, 0],
             [0, 0, 4, 0, 5, 0, 6], [255] * 7], dtype=self.np.uint8)
        self.np.testing.assert_array_equal(result, expected)

    def test_remap_does_not_modify_input(self):
        raw = self.np.array([[5, 9, 255, 15]], dtype=self.np.uint8)
        before = raw.copy()
        self.module("data").remap_mask(raw)
        self.np.testing.assert_array_equal(raw, before)

    def test_train_shapes_dtypes_and_normalization(self):
        out = self.transform()
        self.assertEqual(tuple(out["image"].shape), (3, 320, 320))
        self.assertEqual(tuple(out["target"].shape), (320, 320))
        self.assertEqual(out["image"].dtype, self.torch.float32)
        self.assertEqual(out["target"].dtype, self.torch.long)
        self.assertAlmostEqual(out["image"][0, 50, 50].item(), -0.485 / 0.229, places=5)
        self.assertAlmostEqual(out["image"][0, 50, 250].item(), (1 - 0.485) / 0.229, places=5)

    def test_padding_is_void_and_zero_after_normalization(self):
        out = self.transform(scale=0.75)
        valid = out["target"] != 255
        self.assertEqual(valid.sum().item(), 240 * 240)
        self.assertTrue(self.torch.all(out["target"][240:, :] == 255))
        self.assertTrue(self.torch.all(out["target"][:, 240:] == 255))
        self.assertTrue(self.torch.all(out["image"][:, ~valid] == 0))

    def test_flip_applies_to_image_and_mask_together(self):
        normal = self.transform()
        flipped = self.transform(flip=True)
        self.assertTrue(self.torch.equal(flipped["image"], normal["image"].flip(-1)))
        self.assertTrue(self.torch.equal(flipped["target"], normal["target"].flip(-1)))

    def test_crop_uses_same_coordinates_and_does_not_create_class_ids(self):
        out = self.transform(scale=1.25, top=23, left=80)
        # Boundary at scaled x=200; crop starts at x=80, hence x=120.
        self.assertTrue(self.torch.all(out["target"][:, :120] == 1))
        self.assertTrue(self.torch.all(out["target"][:, 120:] == 2))
        self.assertLess(out["image"][0, 100, 100].item(), 0)
        self.assertGreater(out["image"][0, 100, 150].item(), 1)
        self.assertEqual(set(out["target"].unique().tolist()), {1, 2})

    def test_eval_retains_original_ground_truth_without_randomness(self):
        image, mask = self.fixture(height=137, width=219)
        api = self.module("transforms")
        first = api.eval_transform(image, mask, image_id="a")
        self.torch.rand(20)
        second = api.eval_transform(image, mask, image_id="a")
        self.assertEqual(tuple(first["image"].shape), (3, 320, 320))
        self.assertEqual(tuple(first["target"].shape), (137, 219))
        self.assertEqual(tuple(first["original_size"]), (137, 219))
        self.np.testing.assert_array_equal(first["target"].numpy(), self.np.asarray(mask))
        self.assertTrue(self.torch.equal(first["image"], second["image"]))

    def test_eval_collate_preserves_different_mask_sizes(self):
        api = self.module("transforms")
        items = [api.eval_transform(*self.fixture(h, w), image_id=str(i))
                 for i, (h, w) in enumerate([(20, 30), (31, 17)])]
        batch = self.module("data").collate_eval(items)
        self.assertEqual(tuple(batch["images"].shape), (2, 3, 320, 320))
        self.assertEqual([tuple(t.shape) for t in batch["targets"]], [(20, 30), (31, 17)])
        self.assertEqual(list(batch["image_ids"]), ["0", "1"])

    def test_train_augmentation_replays_after_model_random_draws(self):
        api = self.module("transforms")
        image, mask = self.fixture()
        first = api.train_transform(image, mask, seed=42, epoch=3, image_id="a")
        self.torch.rand(1000)
        self.np.random.random(100)
        second = api.train_transform(image, mask, seed=42, epoch=3, image_id="a")
        self.assertTrue(self.torch.equal(first["image"], second["image"]))
        self.assertTrue(self.torch.equal(first["target"], second["target"]))

    def test_all_void_crop_has_bounded_retry_and_deterministic_fallback(self):
        api = self.module("transforms")
        image, _ = self.fixture()
        mask = self.np.full((320, 320), 255, dtype=self.np.uint8)
        mask[:4, :4] = 1
        mask = self.Image.fromarray(mask)
        # Every sampled crop excludes the valid top-left corner.
        forced = {"scale": 1.25, "top": 80, "left": 80, "flip": False}
        with patch.object(api, "sample_train_parameters", return_value=forced) as sample:
            out = api.train_transform(image, mask, seed=42, epoch=1, image_id="a")
        self.assertTrue(out["used_fallback"])
        self.assertGreaterEqual(sample.call_count, 1)
        self.assertLessEqual(sample.call_count, 11)
        self.assertEqual(tuple(out["target"].shape), (320, 320))
        self.assertEqual((out["target"] == 1).sum().item(), 16)
