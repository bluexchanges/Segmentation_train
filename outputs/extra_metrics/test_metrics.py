import unittest
import numpy as np
from evaluate import frequency_weighted_iou, normalized_counts, object_regions


class ExtraMetricsTests(unittest.TestCase):
    def test_frequency_weighting_is_not_equal_class_mean(self):
        # Class 0: IoU 9/10, class 1: IoU 1/2; GT frequencies 9/11 and 2/11.
        self.assertAlmostEqual(frequency_weighted_iou([[9, 0], [1, 1]]), (9 * .9 + 2 * .5) / 11)

    def test_each_instance_normalized_and_false_positive_not_weighted(self):
        target = np.array([[1] * 10 + [1, 0, 255]])
        instances = np.array([[1] * 10 + [2, 0, 255]])
        prediction = np.array([[1] * 5 + [0] * 5 + [1, 1, 1]])
        averages = [0, 5.5, 0, 0, 0, 0, 0]
        itp, ifn, fp = normalized_counts(prediction, target, instances, averages)
        # Big object's 50% + small object's 100%; each has total normalized area 5.5.
        self.assertAlmostEqual(itp[1], 8.25)
        self.assertAlmostEqual(ifn[1], 2.75)
        self.assertEqual(fp[1], 1)  # Prediction on ignore 255 must not count.
        self.assertAlmostEqual(itp[1] / (itp[1] + ifn[1] + fp[1]), 8.25 / 12)

    def test_wrong_foreground_class_is_a_miss_and_false_positive(self):
        itp, ifn, fp = normalized_counts(np.array([[2]]), np.array([[1]]),
                                        np.array([[1]]), [0, 10, 20, 0, 0, 0, 0])
        self.assertEqual(itp[1], 0)
        self.assertEqual(ifn[1], 10)
        self.assertEqual(fp[2], 1)

    def test_missing_or_inconsistent_instance_ids_rejected(self):
        with self.assertRaises(ValueError):
            list(object_regions(np.array([[1]]), np.array([[0]])))
        with self.assertRaises(ValueError):
            list(object_regions(np.array([[1, 2]]), np.array([[1, 1]])))


if __name__ == "__main__":
    unittest.main()
