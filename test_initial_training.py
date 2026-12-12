"""Regression checks for supervision, settlement permutation and two-step payoff."""
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class EpisodeTest(unittest.TestCase):
    def test_control_removes_sign_association_within_each_stratum(self):
        from initial_training import SEEDS, TRAIN, scenes, shuffle_sources
        rows = scenes(TRAIN, "AB")
        for seed in SEEDS:
            sources = shuffle_sources(rows, seed)
            self.assertEqual(sorted(sources), list(range(len(rows))))
            for need in (-1, 1):
                for swap in (False, True):
                    pairs = [(r, rows[j]) for i, (r, j) in enumerate(zip(rows, sources))
                             if r["need"] == need and r["swap"] == swap]
                    for current, other in pairs:
                        self.assertIsNot(current, other)
                        self.assertEqual((other["need"], other["swap"]), (need, swap))
                    for sign in (-1, 1):
                        self.assertEqual(sorted(b["sign"] for a, b in pairs if a["sign"] == sign),
                                         [-1, -1, 1, 1])

    def test_oracle_and_bypass_on_either_mapping(self):
        import torch
        from initial_training import TRANSFER, scenes, scores, targets
        rows = scenes(TRANSFER, "CD")
        oracle = torch.tensor([y for r in rows for y in targets(r, r["sign"])])
        logits = torch.nn.functional.one_hot(oracle, 2).float()
        result = scores(logits, rows)
        self.assertEqual([result[k] for k in ("inspect_ok", "action_ok", "payoff")], [1, 1, 1])
        for i, row in enumerate(rows):
            logits[3*i+1:3*i+3] = torch.tensor([1., 0.] if row["swap"] else [0., 1.])
        self.assertEqual(scores(logits, rows)["payoff"], 0)
