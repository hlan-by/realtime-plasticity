import unittest
from collections import Counter
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class StreamTests(unittest.TestCase):
    def test_interleaving_and_control_preserve_slots(self):
        from stream_access import CHECKS, SEEDS, interleave, permute, timing

        for seed in SEEDS:
            events = interleave(seed)
            self.assertEqual(len(events), CHECKS[-1])
            self.assertEqual(timing(events)["pending"], 0)
            self.assertLess(timing(events)["adjacent"], timing(events)["complete"])
            indices = [i for _, _, i in events]
            other = permute(events, seed)
            for i, j in zip(indices, other, strict=True):
                if i < 8:
                    self.assertLess(j, 8)
                else:
                    self.assertEqual(i, j)
            for start in range(0, len(events), 512):
                self.assertEqual(Counter(indices[start:start+512]), Counter(other[start:start+512]))

    def test_familiar_or_new_can_arrive_first(self):
        import torch
        from prototype_stream import Bank
        from stream_access import TemporalAccess

        a, b = torch.eye(2)
        bank = Bank()
        bank.observe(a)
        for signals in ((a, b), (b, a)):
            access = TemporalAccess()
            for vector in signals:
                access.observe(vector, bank)
            self.assertEqual(access.counts[0], {0: 1})
            self.assertIsNone(access.lookup(b))
        self.assertEqual(bank.counts, [1])

    def test_oldest_signal_expires_before_voting(self):
        import torch
        from prototype_stream import Bank
        from stream_access import TemporalAccess

        vectors = torch.eye(6)
        bank = Bank()
        for v in vectors[:5]:
            bank.observe(v)
        access = TemporalAccess(4)
        for v in vectors:
            access.observe(v, bank)
        self.assertEqual(access.counts[0], {1: 1, 2: 1, 3: 1, 4: 1})

    def test_guard_does_not_open_on_small_relative_lead(self):
        from stream_access import links_at

        self.assertIsNone(links_at(Counter({0: 3}), False))
        self.assertEqual(links_at(Counter({0: 4}), True), 0)
        self.assertEqual(links_at(Counter({0: 43, 1: 40}), False), 0)
        self.assertIsNone(links_at(Counter({0: 43, 1: 40}), True))

    def test_access_snapshot_is_independent_of_future_signals(self):
        import torch
        from insight_access import Access
        from prototype_stream import Bank
        from stream_access import TemporalAccess

        a, b, x = torch.eye(3)
        bank = Bank()
        bank.observe(a)
        bank.observe(b)
        live = TemporalAccess(1)
        for v in (a, x, a, x, a):
            live.observe(v, bank)
        frozen = Access.restore(live.snapshot())
        self.assertEqual(frozen.lookup(x), 0)
        for v in (b, x, b, x, b, x, b, x, b):
            live.observe(v, bank)
        self.assertEqual(live.lookup(x), 1)
        self.assertEqual(frozen.lookup(x), 0)

    def test_declared_control_waits_for_both_signals(self):
        import torch
        from prototype_stream import Bank
        from stream_access import declared

        vectors = torch.eye(17)
        bank = Bank()
        bank.observe(vectors[0])
        events = [(i, i, 16) for i in range(4)] + [(i+4, i, 0) for i in range(4)]
        self.assertIsNone(declared(events[:-1], vectors, bank).lookup(vectors[16]))
        self.assertEqual(declared(events, vectors, bank).lookup(vectors[16]), 0)

    def test_intervals_compare_original_addresses_despite_new_entry_order(self):
        import torch
        from prototype_stream import Bank
        from stream_confirmation import confirm

        v = torch.eye(4)
        bank = Bank()
        bank.observe(v[0])
        bank.observe(v[1])
        left = [0, 2] * 8 + [1, 3] * 8
        right = [1, 3] * 8 + [0, 2] * 8
        _, agreed = confirm(left + right, v, bank)
        self.assertEqual(agreed.lookup(v[2]), 0)
        self.assertEqual(agreed.lookup(v[3]), 1)
        conflicting = [0, 3] * 8 + [1, 2] * 8
        _, disagreed = confirm(left + conflicting, v, bank)
        self.assertIsNone(disagreed.lookup(v[2]))
        self.assertIsNone(disagreed.lookup(v[3]))
