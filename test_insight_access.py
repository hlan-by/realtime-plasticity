import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class AccessTests(unittest.TestCase):
    def test_open_withdraw_reopen_and_tie(self):
        import torch
        from insight_access import Access

        access = Access("accumulate")
        v = torch.tensor([1., 0.])
        for a in (7, 7, 7, 2):
            self.assertEqual(access.add(v, a)[1:3], (None, None))
        self.assertEqual(access.add(v, 7)[1:3], (None, 7))
        self.assertEqual(access.lookup(v), 7)
        self.assertEqual(access.add(v, 2)[1:3], (7, None))
        for _ in range(4):
            self.assertIsNone(access.add(v, 2)[2])
        self.assertEqual(access.add(v, 2)[1:3], (None, 2))
        self.assertIsNone(access.lookup(torch.tensor([0., 1.])))

    def test_link_uses_original_values_without_overwriting_them(self):
        import torch
        from insight_access import Access, Bank, Reader

        bank, access = Bank(), Access("accumulate")
        v = torch.eye(3)
        bank.observe(v[0])
        bank.weights[2, 0] = -1.5
        initial = bank.snapshot()
        reader = Reader(bank, access)
        for signal in v[1:]:
            self.assertEqual(reader.choose(2, signal, 1.)["margin"], 1.)
            for _ in range(4):
                access.add(signal, 0)
            self.assertEqual(reader.choose(2, signal, 1.)["margin"], -0.5)
            self.assertEqual(reader.choose(0, signal, 1.)["margin"], 1.)
        for k, value in initial.items():
            torch.testing.assert_close(bank.snapshot()[k], value)

    def test_temporal_control_preserves_yield_and_partner_frequency(self):
        from insight_access import SEEDS, pair_stream

        for seed in SEEDS:
            signal, control = list(pair_stream(seed)), list(pair_stream(seed, True))
            self.assertEqual([(i, u) for i, _, u in signal], [(i, u) for i, _, u in control])
            for start in range(0, len(signal), 8):
                self.assertEqual(sum(i == j for i, j, _ in signal[start:start+8]), 4)
                for stream in (signal, control):
                    rows = stream[start:start+8]
                    self.assertEqual(sorted(j for _, j, _ in rows), list(range(8)))
                    self.assertTrue(all(i % 2 == j % 2 for i, j, _ in rows))

    def test_no_evidence_and_no_link_control(self):
        import torch
        from insight_access import Access

        access = Access("disconnected")
        v = torch.tensor([1., 0.])
        self.assertIsNone(access.lookup(v))
        for _ in range(10):
            access.add(v, 0)
        self.assertIsNone(access.lookup(v))

    def test_restored_reader_preserves_abstention_and_address_zero(self):
        import torch
        from insight_access import Access

        access = Access("accumulate")
        v = torch.eye(2)
        for _ in range(4):
            access.add(v[0], 0)
        access.add(v[1], 1)
        restored = Access.restore(access.snapshot())
        self.assertEqual(restored.lookup(v[0]), 0)
        self.assertIsNone(restored.lookup(v[1]))

    def test_matched_opposite_and_longer_streams(self):
        from insight_access import ROUNDS, pair_stream

        base = list(pair_stream(501))
        other = list(pair_stream(501, opposite=True))
        self.assertEqual(base, list(pair_stream(501, rounds=ROUNDS*2))[:len(base)])
        for (i, j, u), (a, b, v) in zip(base, other, strict=True):
            self.assertEqual((i, u, i == j), (a, v, a == b))
            if a != b:
                self.assertNotEqual(a % 2, b % 2)
        for start in range(0, len(other), 8):
            self.assertEqual(sorted(b for _, b, _ in other[start:start + 8]), list(range(8)))
