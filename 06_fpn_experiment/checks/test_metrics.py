import importlib
import math
from support import ContractCase


class MetricTests(ContractCase):
    requires = ("torch", "fpn_experiment.metrics")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.torch = importlib.import_module("torch")

    def meter(self):
        return self.module("metrics").SegmentationMetrics(num_classes=7, ignore_index=255)

    def test_perfect_prediction_of_all_seven_classes(self):
        target = self.torch.arange(7).reshape(1, 7)
        meter = self.meter()
        meter.update(target, target)
        result = meter.compute()
        self.assertEqual(result["miou"], 1.0)
        self.assertEqual(result["pixel_accuracy"], 1.0)
        self.assertEqual(list(result["iou"]), [1.0] * 7)
        self.assertTrue(result["valid"])

    def test_global_confusion_matrix_matches_hand_calculation(self):
        target = self.torch.tensor([[0, 0, 1, 1, 2, 3, 4, 5, 6, 255]])
        prediction = self.torch.tensor([[0, 1, 1, 2, 2, 3, 4, 5, 6, 6]])
        meter = self.meter()
        meter.update(prediction, target)
        result = meter.compute()
        expected_iou = [0.5, 1 / 3, 0.5, 1, 1, 1, 1]
        for actual, expected in zip(result["iou"], expected_iou):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(result["miou"], 16 / 21)
        self.assertAlmostEqual(result["pixel_accuracy"], 7 / 9)
        self.assertEqual(int(meter.confusion.sum()), 9)
        self.assertEqual(int(meter.confusion[0, 1]), 1)
        self.assertEqual(int(meter.confusion[1, 2]), 1)

    def test_metric_is_invariant_to_partitioning_updates(self):
        target = self.torch.tensor([0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6])
        prediction = self.torch.tensor([1, 1, 1, 1, 0, 1, 2, 3, 4, 5, 6])
        whole, parts = self.meter(), self.meter()
        whole.update(prediction, target)
        parts.update(prediction[:2], target[:2])
        parts.update(prediction[2:], target[2:])
        self.assertTrue(self.torch.equal(whole.confusion, parts.confusion))
        self.assertAlmostEqual(whole.compute()["miou"], parts.compute()["miou"])

    def test_void_predictions_do_not_affect_metric(self):
        meter = self.meter()
        target = self.torch.cat([self.torch.arange(7), self.torch.tensor([255] * 20)])
        prediction = self.torch.cat([self.torch.arange(7), self.torch.zeros(20, dtype=self.torch.long)])
        meter.update(prediction, target)
        self.assertEqual(meter.compute()["miou"], 1.0)
        self.assertEqual(int(meter.confusion.sum()), 7)

    def test_zero_union_invalidates_seven_class_miou(self):
        meter = self.meter()
        meter.update(self.torch.zeros(3, dtype=self.torch.long),
                     self.torch.zeros(3, dtype=self.torch.long))
        result = meter.compute()
        self.assertFalse(result["valid"])
        self.assertIsNone(result["miou"])
        self.assertIsNone(result["iou"][1])

    def test_all_void_is_not_reported_as_perfect_or_zero(self):
        meter = self.meter()
        meter.update(self.torch.zeros(3, dtype=self.torch.long),
                     self.torch.full((3,), 255, dtype=self.torch.long))
        result = meter.compute()
        self.assertFalse(result["valid"])
        self.assertIsNone(result["miou"])
        self.assertIsNone(result["pixel_accuracy"])

    def test_native_resolution_interpolates_logits_before_argmax(self):
        api = self.module("metrics")
        # Averages of labels cannot produce this decision boundary at x=2.
        logits = self.torch.full((7, 1, 2), -100.0)
        logits[0, 0] = self.torch.tensor([10.0, 0.0])
        logits[1, 0] = self.torch.tensor([0.0, 1.0])
        restored = api.restore_logits(logits, size=(1, 4))
        self.assertEqual(tuple(restored.shape), (7, 1, 4))
        self.assertEqual(restored.argmax(0).tolist(), [[0, 0, 0, 1]])

    def test_cross_entropy_ignores_void_and_aggregates_by_valid_pixels(self):
        api = self.module("metrics")
        logits_a = self.torch.zeros(7, 1, 2)
        logits_b = self.torch.zeros(7, 1, 4)
        logits_b[0] = math.log(6)
        loss_a, count_a = api.cross_entropy_sum(
            logits_a, self.torch.tensor([[0, 255]]))
        loss_b, count_b = api.cross_entropy_sum(
            logits_b, self.torch.tensor([[0, 0, 0, 255]]))
        self.assertEqual(int(count_a), 1)
        self.assertEqual(int(count_b), 3)
        mean = (float(loss_a) + float(loss_b)) / (count_a + count_b)
        self.assertAlmostEqual(float(mean), (math.log(7) + 3 * math.log(2)) / 4, places=6)

    def test_void_pixels_have_zero_loss_gradient(self):
        logits = self.torch.zeros(7, 1, 2, requires_grad=True)
        loss, count = self.module("metrics").cross_entropy_sum(
            logits, self.torch.tensor([[2, 255]]))
        (loss / count).backward()
        self.assertTrue(self.torch.all(logits.grad[:, :, 1] == 0))
        self.assertGreater(logits.grad[:, :, 0].abs().sum().item(), 0)

    def test_invalid_prediction_class_is_rejected(self):
        with self.assertRaises(ValueError):
            self.meter().update(self.torch.tensor([7]), self.torch.tensor([0]))
