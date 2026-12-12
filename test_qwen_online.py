"""Run with python -m unittest -v test_qwen_online after installing PyTorch."""
import unittest
from importlib.util import find_spec

from qwen_online import Event, WeightOwner, propose


@unittest.skipUnless(find_spec("torch"), "optional Qwen experiment needs PyTorch")
class LocalUpdateTest(unittest.TestCase):
    def test_activity_cases_duplicate_and_overlapping_versions(self):
        import torch
        weights = torch.tensor([[.2, .2, -.2], [.2, .2, .2]])
        owner = WeightOwner(weights)
        # Both decisions saw version zero. Both include source 2, whose first edge is negative.
        first = propose(Event(10, 0, (0, 2), (0,)), owner.eligible)
        second = propose(Event(11, 0, (0,), (1,)), owner.eligible)
        self.assertEqual(owner.commit(first), 1)
        torch.testing.assert_close(weights, torch.tensor([[.210, .2, -.2], [.199, .2, .199]]))
        self.assertEqual(owner.commit(second), 2)
        expected = torch.tensor([[.208950, .2, -.2], [.209050, .2, .199]])
        torch.testing.assert_close(weights, expected)
        self.assertEqual(owner.commit(first), 1)
        self.assertEqual(owner.version, 2)
        torch.testing.assert_close(weights, expected)
