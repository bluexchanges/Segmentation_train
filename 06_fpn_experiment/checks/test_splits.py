import copy
from support import ContractCase, QUOTAS, SIZES, VOC_CLASSES, records, valid_splits


class SplitTests(ContractCase):
    requires = ("fpn_experiment.splits",)

    def setUp(self):
        self.api = self.module("splits")
        self.rows = records()
        self.allowed = {r["image_id"] for r in self.rows}

    def assert_valid_independently(self, splits):
        by_id = {r["image_id"]: r for r in self.rows}
        seen = set()
        self.assertEqual(set(splits), set(SIZES))
        for name, size in SIZES.items():
            ids = splits[name]
            self.assertEqual(len(ids), size)
            self.assertEqual(len(set(ids)), size)
            self.assertFalse(seen.intersection(ids))
            seen.update(ids)
            counts = {c: 0 for c in VOC_CLASSES}
            for image_id in ids:
                self.assertIn(image_id, self.allowed)
                pixels = by_id[image_id]["pixel_counts"]
                self.assertTrue(any(pixels.get(c, 0) > 0 for c in VOC_CLASSES))
                for c in VOC_CLASSES:
                    counts[c] += pixels.get(c, 0) > 0
            self.assertTrue(all(v >= QUOTAS[name] for v in counts.values()), counts)
        self.assertEqual(len(seen), 200)

    def test_generator_satisfies_size_quota_source_and_disjointness(self):
        self.assert_valid_independently(self.api.make_splits(self.rows, seed=42))

    def test_generator_repeats_exact_ids_without_mutating_records(self):
        before = copy.deepcopy(self.rows)
        first = self.api.make_splits(self.rows, seed=42)
        self.assertEqual(first, self.api.make_splits(self.rows, seed=42))
        self.assertEqual(self.rows, before)

    def test_one_pixel_objects_are_not_excluded(self):
        rows = [{"image_id": f"small_{i:03d}", "pixel_counts":
                 {0: 100, **{c: 1 for c in VOC_CLASSES}}} for i in range(200)]
        splits = self.api.make_splits(rows, seed=42)
        self.assertEqual(set(sum(splits.values(), [])), {r["image_id"] for r in rows})

    def test_statistics_count_multilabel_images_pixels_and_void(self):
        splits = valid_splits(self.rows)
        stats = self.api.validate_splits(splits, self.rows, self.allowed)
        by_id = {r["image_id"]: r for r in self.rows}
        for name, ids in splits.items():
            expected_images = [0] * 7
            expected_pixels = [0] * 7
            void = 0
            for image_id in ids:
                counts = by_id[image_id]["pixel_counts"]
                mapped = [sum(v for k, v in counts.items()
                              if k not in VOC_CLASSES and k != 255)]
                mapped += [counts.get(c, 0) for c in VOC_CLASSES]
                for i, value in enumerate(mapped):
                    expected_images[i] += value > 0
                    expected_pixels[i] += value
                void += counts.get(255, 0)
            self.assertEqual(stats[name]["size"], len(ids))
            self.assertEqual(list(stats[name]["image_counts"]), expected_images)
            self.assertEqual(list(stats[name]["pixel_counts"]), expected_pixels)
            self.assertEqual(stats[name]["void_pixels"], void)

    def test_duplicate_within_split_rejected(self):
        splits = valid_splits(self.rows)
        splits["train"][-1] = splits["train"][0]
        with self.assertRaises(ValueError):
            self.api.validate_splits(splits, self.rows, self.allowed)

    def test_overlap_between_splits_rejected(self):
        splits = valid_splits(self.rows)
        splits["test"][-1] = splits["train"][0]
        with self.assertRaises(ValueError):
            self.api.validate_splits(splits, self.rows, self.allowed)

    def test_official_val_or_unknown_id_rejected(self):
        splits = valid_splits(self.rows)
        self.allowed.remove(splits["val"][0])
        with self.assertRaises(ValueError):
            self.api.validate_splits(splits, self.rows, self.allowed)

    def test_wrong_size_rejected(self):
        splits = valid_splits(self.rows)
        splits["val"].pop()
        with self.assertRaises(ValueError):
            self.api.validate_splits(splits, self.rows, self.allowed)

    def test_missing_class_is_not_silently_relaxed(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            row["pixel_counts"].pop(20, None)
        with self.assertRaises(ValueError):
            self.api.make_splits(rows, seed=42)

    def test_validator_rejects_quota_violation_even_with_200_unique_ids(self):
        splits = valid_splits(self.rows)
        rows = copy.deepcopy(self.rows)
        for row in rows:
            if row["image_id"] in splits["val"]:
                row["pixel_counts"].pop(5, None)
        with self.assertRaises(ValueError):
            self.api.validate_splits(splits, rows, self.allowed)
