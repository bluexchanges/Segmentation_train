import json
import os
import random
import subprocess
import sys
from support import ContractCase, EXPERIMENT


class DataRandomnessTests(ContractCase):
    requires = ("fpn_experiment.randomness",)

    def test_sample_seed_stable_after_unrelated_global_random_draws(self):
        api = self.module("randomness")
        first = api.sample_seed(seed=42, epoch=3, image_id="2007_000001")
        for _ in range(100):
            random.random()
        self.assertEqual(first, api.sample_seed(seed=42, epoch=3, image_id="2007_000001"))

    def test_seed_epoch_and_image_id_all_affect_sample_seed(self):
        api = self.module("randomness")
        seeds = [
            api.sample_seed(seed=42, epoch=1, image_id="a"),
            api.sample_seed(seed=43, epoch=1, image_id="a"),
            api.sample_seed(seed=42, epoch=2, image_id="a"),
            api.sample_seed(seed=42, epoch=1, image_id="b"),
        ]
        self.assertEqual(len(set(seeds)), 4)

    def test_python_hash_randomization_does_not_change_sample_seed(self):
        code = ("import json; from fpn_experiment.randomness import sample_seed; "
                "print(json.dumps(sample_seed(seed=42, epoch=2, image_id='voc_a')))")
        values = []
        for hash_seed in ("1", "9182"):
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = hash_seed
            env["PYTHONPATH"] = os.pathsep.join(
                [str(EXPERIMENT / "src"), env.get("PYTHONPATH", "")])
            output = subprocess.check_output([sys.executable, "-c", code],
                                             env=env, text=True, timeout=30)
            values.append(json.loads(output))
        self.assertEqual(values[0], values[1])

    def test_epoch_order_is_a_reproducible_permutation(self):
        api = self.module("randomness")
        ids = [f"id_{i}" for i in range(140)]
        first = list(api.epoch_order(ids, seed=42, epoch=4))
        self.assertCountEqual(first, ids)
        self.assertEqual(first, list(api.epoch_order(ids, seed=42, epoch=4)))
        self.assertNotEqual(first, list(api.epoch_order(ids, seed=42, epoch=5)))
        self.assertEqual(ids, [f"id_{i}" for i in range(140)])
