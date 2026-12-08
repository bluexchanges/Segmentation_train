import copy
import importlib
from pathlib import Path
import random
import tempfile
from unittest.mock import patch
from support import ContractCase, assert_nested_equal, config


class CheckpointTests(ContractCase):
    group = "integration"
    requires = ("numpy", "torch", "fpn_experiment.checkpoint", "fpn_experiment.stopping")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.t = importlib.import_module("torch")
        cls.np = importlib.import_module("numpy")
        cls.t.set_num_threads(1)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="fpn-checkpoint-")
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "last.pt"
        self.cfg = config(mode="full_finetune")
        self.hashes = {"split": "a" * 64, "pretrained": "b" * 64}

    def make_state(self, seed=42):
        t = self.t
        random.seed(seed)
        self.np.random.seed(seed)
        t.manual_seed(seed)
        model = t.nn.Sequential(t.nn.Linear(4, 8), t.nn.BatchNorm1d(8),
                                t.nn.ReLU(), t.nn.Dropout(0.1), t.nn.Linear(8, 2))
        optimizer = t.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = t.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
        stopper = self.module("stopping").EarlyStopping(patience=10, min_delta=0.001)
        generator = t.Generator().manual_seed(17)
        return model, optimizer, scheduler, stopper, generator

    def train_epochs(self, state, start, end):
        t = self.t
        model, optimizer, scheduler, stopper, generator = state
        model.train()
        for epoch in range(start, end + 1):
            order = t.randperm(12, generator=generator)
            for ids in order.split(4):
                perturbation = random.random() + float(self.np.random.random())
                x = t.randn(len(ids), 4) + ids[:, None] * 0.01 + perturbation
                target = ids.remainder(2)
                optimizer.zero_grad(set_to_none=True)
                t.nn.functional.cross_entropy(model(x), target).backward()
                optimizer.step()
            scheduler.step()
            stopper.update(epoch=epoch, val_miou=0.2 + epoch * 0.0002)

    def save(self, state, epoch=2):
        model, optimizer, scheduler, stopper, generator = state
        self.module("checkpoint").save_checkpoint(
            self.path, model=model, optimizer=optimizer, scheduler=scheduler,
            stopper=stopper, epoch=epoch, config=self.cfg,
            source_hashes=self.hashes, data_generator=generator)

    def load(self, state, cfg=None, hashes=None):
        model, optimizer, scheduler, stopper, generator = state
        return self.module("checkpoint").load_checkpoint(
            self.path, model=model, optimizer=optimizer, scheduler=scheduler,
            stopper=stopper, expected_config=self.cfg if cfg is None else cfg,
            expected_source_hashes=self.hashes if hashes is None else hashes,
            data_generator=generator)

    def snapshot(self, state):
        model, optimizer, scheduler, stopper, generator = state
        return copy.deepcopy({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "stopper": stopper.state_dict(),
            "data_generator": generator.get_state()})

    def test_resume_matches_uninterrupted_training_and_next_random_draws(self):
        uninterrupted = self.make_state()
        self.train_epochs(uninterrupted, 1, 4)
        expected = self.snapshot(uninterrupted)
        expected_draws = (random.random(), float(self.np.random.random()), self.t.rand(3))
        interrupted = self.make_state()
        self.train_epochs(interrupted, 1, 2)
        self.save(interrupted)
        resumed = self.make_state(seed=99)  # Destroy all original initialization/RNG.
        self.assertEqual(self.load(resumed), 2)
        self.train_epochs(resumed, 3, 4)
        assert_nested_equal(self, expected, self.snapshot(resumed))
        actual_draws = (random.random(), float(self.np.random.random()), self.t.rand(3))
        assert_nested_equal(self, expected_draws, actual_draws)

    def test_checkpoint_contains_full_resume_state(self):
        state = self.make_state()
        self.train_epochs(state, 1, 2)
        self.save(state)
        # This is our own freshly written temporary checkpoint, not an untrusted file.
        payload = self.t.load(self.path, map_location="cpu", weights_only=False)
        required = {"model", "optimizer", "scheduler", "stopper", "epoch",
                    "config", "source_hashes", "rng", "data_generator"}
        self.assertTrue(required <= set(payload), required - set(payload))
        self.assertEqual(payload["epoch"], 2)
        self.assertEqual(payload["config"], self.cfg)
        self.assertEqual(payload["source_hashes"], self.hashes)

    def test_changed_config_is_rejected_before_model_mutation(self):
        original = self.make_state()
        self.train_epochs(original, 1, 2)
        self.save(original)
        receiving = self.make_state(seed=99)
        before = self.snapshot(receiving)
        changed = {**self.cfg, "image_size": 160}
        with self.assertRaises(ValueError):
            self.load(receiving, cfg=changed)
        assert_nested_equal(self, before, self.snapshot(receiving))

    def test_changed_split_or_pretrained_hash_is_rejected(self):
        state = self.make_state()
        self.save(state, epoch=0)
        for field in ("split", "pretrained"):
            with self.subTest(field=field):
                hashes = {**self.hashes, field: "c" * 64}
                with self.assertRaises(ValueError):
                    self.load(self.make_state(seed=99), hashes=hashes)

    def test_interrupted_atomic_replace_preserves_previous_checkpoint(self):
        state = self.make_state()
        self.train_epochs(state, 1, 1)
        self.save(state, epoch=1)
        previous = self.path.read_bytes()
        self.train_epochs(state, 2, 2)
        with patch("os.replace", side_effect=OSError("simulated interruption")):
            with self.assertRaises(OSError):
                self.save(state, epoch=2)
        self.assertEqual(self.path.read_bytes(), previous)
        self.assertEqual(self.load(self.make_state(seed=99)), 1)

    def test_missing_checkpoint_is_not_silently_a_fresh_run(self):
        with self.assertRaises(FileNotFoundError):
            self.load(self.make_state())
