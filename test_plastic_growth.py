import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class SignedPlasticityTest(unittest.TestCase):
    def test_signed_contribution_decay_and_inactive_source(self):
        import torch
        from plastic_growth import PlasticEdges
        layer = torch.nn.Linear(4, 1, bias=False)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[-.2, .2, -.2, .2]]))
            edge = PlasticEdges(layer, [(0, 0, -1), (0, 1, 1), (0, 2, -1), (0, 3, 1)], True)
            x, y = torch.tensor([-1., 1., 1., 0.]), torch.tensor([1.])
            self.assertEqual(edge.commit(layer, x, y, .1, .1), (3, 4))
            torch.testing.assert_close(layer.weight, torch.tensor([[-.21, .21, -.199, .2]]))
            for _ in range(500):
                edge.commit(layer, x, y, .1, .1)
            self.assertTrue((edge.read(layer).abs() <= edge.bounds).all())
            self.assertLess(float(layer.weight[0, 2]), 0)

    def test_new_skip_is_silent_then_sums_two_sources_at_one_destination(self):
        import torch
        from plastic_growth import PlasticEdges
        layer = torch.nn.Linear(2, 1, bias=False)
        x, y = torch.tensor([2., -2.]), torch.tensor([1.])
        with torch.no_grad():
            initial = layer.weight.clone()
            edge = PlasticEdges(layer, [(0, 0, 1), (0, 1, -1)], False)
            self.assertEqual(sum(p.numel() for p in edge.parameters()), 2)
            torch.testing.assert_close(edge.add_skip(y, x), y)
            self.assertEqual(edge.commit(layer, x, y, .1, .1), (3, 0))
            torch.testing.assert_close(edge.values, torch.tensor([.001, -.001]))
            torch.testing.assert_close(edge.add_skip(y, x), torch.tensor([1.004]))
            torch.testing.assert_close(layer.weight, initial)
