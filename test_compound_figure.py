import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class CompoundTests(unittest.TestCase):
    def test_only_pair_predicts_both_yields(self):
        from compound_figure import CONTRASTS, contrast

        self.assertEqual(contrast(CONTRASTS["colour"], 0), 0)
        self.assertEqual(contrast(CONTRASTS["shape"], 1), 0)
        self.assertEqual(contrast(CONTRASTS["pair"], 0), 2)
        self.assertEqual(contrast(CONTRASTS["pair"], 1), -2)

    def test_reversal_keeps_observations_and_draws_fixed(self):
        import torch
        from compound_figure import episode

        features = torch.eye(4).expand(4, -1, -1)
        prior = torch.arange(4).float().expand(4, -1)
        weights = torch.zeros(4, 4)
        sequences = []
        for reverse in (0, 1):
            events, after = episode((features, prior), weights, "frozen", 301, reverse)
            self.assertTrue(torch.equal(after, weights))
            sequences.append([(r["figure"], r["draw"], r["margin"]) for r in events])
            for row in events:
                self.assertEqual(row["figure"], row["margin"])
                if row["pump"]:
                    yield_units = row["conversion_after"] - row["conversion_before"]
                    self.assertEqual(yield_units, 20 if row["figure"] % 2 == reverse else 2)
        self.assertEqual(sequences[0], sequences[1])

    def test_retrieval_uses_vector_and_preserves_prior(self):
        import torch
        from compound_figure import retrieve

        refs = torch.eye(4).expand(4, -1, -1)
        features = torch.nn.functional.pad(refs.roll(1, 1), (0, 1), value=0.6)
        prior = torch.ones(4, 4)
        initial = torch.arange(20).float().reshape(4, 5)
        active, baseline = retrieve(features, prior, initial, refs)
        torch.testing.assert_close(active, refs.roll(1, 1))
        torch.testing.assert_close(baseline, prior + (features * initial[:, None, :]).sum(-1))

    def test_test_set_mean_is_optional(self):
        import torch
        from compound_figure import NAMES, representations

        generator = torch.Generator().manual_seed(7)
        data = {}
        for name in NAMES:
            data[name] = torch.randn(32, 8, generator=generator)
            data[name + "_logits"] = torch.randn(32, 2, generator=generator)
        before = representations(data)
        data["reordered"][2, 0] += 10
        after = representations(data)
        self.assertTrue(torch.equal(before["reordered"][0][0, 0], after["reordered"][0][0, 0]))
        self.assertFalse(torch.equal(before["reordered_recentered"][0][0, 0],
                                     after["reordered_recentered"][0][0, 0]))

    def test_remove_preserves_other_components_and_original_weights(self):
        import torch
        from compound_figure import axes, remove

        initial = torch.arange(16).float().reshape(4, 4)
        directions = axes(torch.eye(4).expand(4, -1, -1))
        trained = initial + 2 * directions["pair"] + directions["colour"]
        torch.testing.assert_close(remove(initial, trained, directions["pair"]),
                                   initial + directions["colour"])

    def test_running_mean_uses_only_preceding_observations_in_same_state(self):
        import torch
        from compound_figure import OnlineMotor

        signals = torch.eye(4).expand(4, -1, -1)
        prior = torch.zeros(4, 4)
        motor = OnlineMotor(signals, torch.zeros(4, 4), prior, torch.zeros(4, 5),
                            signals, torch.eye(4), 1)
        first = motor.decision(2, 3)
        self.assertEqual((first["previous"], first["figure"], first["match"]), (0, 2, 2))
        self.assertEqual(first["margin"], 1.)
        self.assertEqual(motor.decision(1, 0)["previous"], 0)
        self.assertEqual(motor.decision(2, 0)["previous"], 1)
        torch.testing.assert_close(motor.centre[2], (signals[2, 2] + signals[2, 1]) / 2)
        self.assertEqual(motor.counts, [0, 1, 2, 0])
