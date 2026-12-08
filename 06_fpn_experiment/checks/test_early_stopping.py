from support import ContractCase


class EarlyStoppingTests(ContractCase):
    requires = ("fpn_experiment.stopping",)

    def tracker(self):
        return self.module("stopping").EarlyStopping(patience=10, min_delta=0.001)

    def test_first_finite_value_initializes_best_without_bad_epoch(self):
        tracker = self.tracker()
        result = tracker.update(epoch=1, val_miou=0.2)
        self.assertTrue(result["save_best"])
        self.assertFalse(result["should_stop"])
        state = tracker.state_dict()
        self.assertEqual(state["best_epoch"], 1)
        self.assertEqual(state["bad_epochs"], 0)

    def test_small_improvement_saves_best_but_does_not_reset_patience(self):
        tracker = self.tracker()
        tracker.update(epoch=1, val_miou=0.2)
        result = tracker.update(epoch=2, val_miou=0.2005)
        self.assertTrue(result["save_best"])
        state = tracker.state_dict()
        self.assertEqual(state["best_epoch"], 2)
        self.assertEqual(state["bad_epochs"], 1)
        self.assertAlmostEqual(state["significant_best"], 0.2)

    def test_cumulative_small_gains_can_reset_significant_reference(self):
        tracker = self.tracker()
        tracker.update(epoch=1, val_miou=0.2)
        tracker.update(epoch=2, val_miou=0.2005)
        tracker.update(epoch=3, val_miou=0.2015)
        self.assertEqual(tracker.state_dict()["bad_epochs"], 0)
        self.assertAlmostEqual(tracker.state_dict()["significant_best"], 0.2015)

    def test_ties_keep_earliest_best_epoch(self):
        tracker = self.tracker()
        tracker.update(epoch=1, val_miou=0.3)
        result = tracker.update(epoch=2, val_miou=0.3)
        self.assertFalse(result["save_best"])
        self.assertEqual(tracker.state_dict()["best_epoch"], 1)

    def test_gain_exactly_min_delta_is_not_significant(self):
        tracker = self.tracker()
        tracker.update(epoch=1, val_miou=0.0)
        result = tracker.update(epoch=2, val_miou=0.001)
        self.assertTrue(result["save_best"])
        self.assertEqual(tracker.state_dict()["bad_epochs"], 1)
        self.assertEqual(tracker.state_dict()["significant_best"], 0.0)

    def test_significant_gain_resets_patience_after_nine_bad_epochs(self):
        tracker = self.tracker()
        tracker.update(epoch=1, val_miou=0.2)
        for epoch in range(2, 11):
            tracker.update(epoch=epoch, val_miou=0.1)
        result = tracker.update(epoch=11, val_miou=0.3)
        self.assertFalse(result["should_stop"])
        self.assertEqual(tracker.state_dict()["bad_epochs"], 0)
        for epoch in range(12, 21):
            self.assertFalse(tracker.update(epoch=epoch, val_miou=0.2)["should_stop"])
        self.assertTrue(tracker.update(epoch=21, val_miou=0.2)["should_stop"])

    def test_stops_on_tenth_bad_epoch_not_ninth(self):
        tracker = self.tracker()
        tracker.update(epoch=1, val_miou=0.3)
        for epoch in range(2, 11):
            self.assertFalse(tracker.update(epoch=epoch, val_miou=0.2)["should_stop"])
        self.assertTrue(tracker.update(epoch=11, val_miou=0.2)["should_stop"])

    def test_nonfinite_metric_is_an_error_not_a_bad_epoch(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                tracker = self.tracker()
                tracker.update(epoch=1, val_miou=0.3)
                before = tracker.state_dict().copy()
                with self.assertRaises(ValueError):
                    tracker.update(epoch=2, val_miou=value)
                self.assertEqual(tracker.state_dict(), before)

    def test_resume_restores_both_best_references_and_counter(self):
        first = self.tracker()
        first.update(epoch=1, val_miou=0.3)
        first.update(epoch=2, val_miou=0.3005)
        resumed = self.tracker()
        resumed.load_state_dict(first.state_dict())
        for epoch in range(3, 14):
            value = 0.302 if epoch == 5 else 0.299
            self.assertEqual(first.update(epoch=epoch, val_miou=value),
                             resumed.update(epoch=epoch, val_miou=value))
            self.assertEqual(first.state_dict(), resumed.state_dict())
