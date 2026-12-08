import hashlib
import importlib
from support import ContractCase, EXPERIMENT, QUOTAS, SIZES, VOC, VOC_CLASSES, WEIGHTS


class SourceAssetTests(ContractCase):
    group = "source"
    artifact_paths = (VOC / "ImageSets" / "Segmentation" / "train.txt",
                      VOC / "ImageSets" / "Segmentation" / "val.txt", WEIGHTS)

    def test_official_train_has_at_least_200_unique_ids(self):
        ids = (VOC / "ImageSets/Segmentation/train.txt").read_text().split()
        self.assertGreaterEqual(len(ids), 200)
        self.assertEqual(len(ids), len(set(ids)))

    def test_official_train_and_val_are_disjoint(self):
        train = set((VOC / "ImageSets/Segmentation/train.txt").read_text().split())
        val = set((VOC / "ImageSets/Segmentation/val.txt").read_text().split())
        self.assertFalse(train & val)

    def test_original_train_images_and_masks_exist(self):
        ids = (VOC / "ImageSets/Segmentation/train.txt").read_text().split()
        missing = [i for i in ids if not (VOC / "JPEGImages" / f"{i}.jpg").is_file()
                   or not (VOC / "SegmentationClass" / f"{i}.png").is_file()]
        self.assertEqual(missing, [])

    def test_local_pretrained_file_matches_its_checksum_prefix(self):
        digest = hashlib.sha256()
        with WEIGHTS.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        self.assertTrue(digest.hexdigest().startswith("f37072fd"), digest.hexdigest())


class GeneratedSplitAssetTests(ContractCase):
    group = "artifacts"
    requires = ("numpy", "PIL.Image")
    artifact_paths = tuple(EXPERIMENT / "splits" / f"{name}.txt" for name in SIZES)

    def setUp(self):
        self.np = importlib.import_module("numpy")
        self.Image = importlib.import_module("PIL.Image")
        self.splits = {name: path.read_text().split()
                       for name, path in zip(SIZES, self.artifact_paths)}
        self.official = set((VOC / "ImageSets/Segmentation/train.txt").read_text().split())

    def test_saved_ids_match_sizes_source_and_disjointness(self):
        seen = set()
        for name, ids in self.splits.items():
            self.assertEqual(len(ids), SIZES[name])
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(set(ids) <= self.official)
            self.assertFalse(seen.intersection(ids))
            seen.update(ids)
        self.assertEqual(len(seen), 200)

    def test_actual_masks_meet_class_quota_and_image_dimensions(self):
        for name, ids in self.splits.items():
            counts = {c: 0 for c in VOC_CLASSES}
            all_present = set()
            for image_id in ids:
                with self.Image.open(VOC / "JPEGImages" / f"{image_id}.jpg") as image:
                    size = image.size
                with self.Image.open(VOC / "SegmentationClass" / f"{image_id}.png") as mask:
                    self.assertEqual(mask.size, size)
                    values = set(self.np.unique(self.np.asarray(mask)).tolist())
                self.assertTrue(values <= set(range(21)) | {255})
                self.assertTrue(values.intersection(VOC_CLASSES))
                for c in VOC_CLASSES:
                    counts[c] += c in values
                mapped = {VOC_CLASSES.index(c) + 1 if c in VOC_CLASSES else 0
                          for c in values if c != 255}
                all_present.update(mapped)
            self.assertTrue(all(v >= QUOTAS[name] for v in counts.values()), (name, counts))
            self.assertEqual(all_present, set(range(7)), name)
