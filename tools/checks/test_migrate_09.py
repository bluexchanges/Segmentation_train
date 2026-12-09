"""Migration integrity tests only: no model, backward, preflight or training."""
import copy
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "migrate_09_environment.py"
spec = importlib.util.spec_from_file_location("migration09", SCRIPT)
migration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migration)


class MigrationTests(unittest.TestCase):
    def test_migration_allows_only_environment_and_retains_original(self):
        original = dict(config=dict(head_lr=.001, device="cpu", environment=dict(python="old")),
                        source_hashes=dict(code="same", data="same"))
        untouched = copy.deepcopy(original)
        candidate = dict(original["config"], mode="head_only", seed=42, environment=dict(python="new"))
        result = migration.environment_only_lock(original, candidate)
        self.assertEqual(original, untouched)
        self.assertEqual(result["source_hashes"], original["source_hashes"])
        self.assertEqual(result["config"]["environment"], dict(python="new"))
        with self.assertRaisesRegex(ValueError, "only environment"):
            migration.environment_only_lock(original, dict(candidate, head_lr=.01))
        with self.assertRaisesRegex(ValueError, "only environment"):
            migration.environment_only_lock(original, dict(candidate, extra=True))

    def test_existing_lock_and_snapshot_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = root / "experiment.lock.json"
            migration.write_once_json(lock, dict(version=1))
            before = lock.read_bytes()
            migration.write_once_json(lock, dict(version=1))
            with self.assertRaisesRegex(ValueError, "kept unchanged"):
                migration.write_once_json(lock, dict(version=2))
            self.assertEqual(lock.read_bytes(), before)
            source, dest = root / "source.py", root / "local/code.py"
            source.write_bytes(b"frozen source\r\n")
            migration.copy_once(source, dest)
            migration.copy_once(source, dest)
            source.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "kept unchanged"):
                migration.copy_once(source, dest)
            self.assertEqual(dest.read_bytes(), b"frozen source\r\n")

    def test_assets_remain_pinned_and_paths_stay_inside_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b"pinned official checkpoint"
            item = dict(path="weights.pkl", sha256=hashlib.sha256(payload).hexdigest())
            manifest = dict(checkpoint=item, official_sources=[])
            self.assertEqual(migration.verify_present_assets(root, manifest), [item])
            (root / item["path"]).write_bytes(payload)
            self.assertEqual(migration.verify_present_assets(root, manifest), [])
            (root / item["path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                migration.verify_present_assets(root, manifest)
            with self.assertRaisesRegex(ValueError, "leaves the snapshot"):
                migration.asset_path(root, "../outside.pkl")

    def test_download_checks_content_before_publishing_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "official.pkl"
            payload = b"official bytes"
            item = dict(url="https://example.test/pinned.pkl", sha256=hashlib.sha256(payload).hexdigest(),
                        bytes=len(payload))
            with patch.object(migration.urllib.request, "urlopen", return_value=io.BytesIO(b"wrong")):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    migration.fetch_asset(item, path)
            self.assertFalse(path.exists())
            with patch.object(migration.urllib.request, "urlopen", return_value=io.BytesIO(payload)):
                migration.fetch_asset(item, path)
            self.assertEqual(path.read_bytes(), payload)
            with patch.object(migration.urllib.request, "urlopen", return_value=io.BytesIO(payload)):
                with self.assertRaises(FileExistsError):
                    migration.fetch_asset(item, path)
            self.assertEqual(path.read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
