import random
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class FigureProbeTest(unittest.TestCase):
    def test_identity_reference_excludes_test_state(self):
        import torch
        from figure_probe import prototypes

        hidden = torch.randn(4, 4, 4, 2, 8, generator=torch.Generator().manual_seed(7))
        before = prototypes(hidden)
        hidden[0, 2].neg_()
        after = prototypes(hidden)
        torch.testing.assert_close(before[2], after[2])
        self.assertFalse(torch.allclose(before[0], after[0]))

    def test_motor_intervention_is_local_to_one_state_and_reversible(self):
        import torch
        from motor_probe import evaluate

        features = torch.eye(4).repeat(4, 1, 1)
        weights = torch.ones(4, 4)
        prior = torch.zeros(4, 4)
        intact = evaluate(features, prior, weights, [[]])
        masked = evaluate(features, prior, weights, [[10], [2, 3]])
        self.assertEqual((masked != intact).nonzero().tolist(), [[0, 2, 2], [1, 0, 2], [1, 0, 3]])
        self.assertTrue(torch.equal(weights, torch.ones_like(weights)))

    def test_masking_two_inputs_to_one_output_and_reverting(self):
        import torch
        from figure_probe import Screen

        screen = Screen.__new__(Screen)
        screen.norm = torch.nn.Identity()
        screen.rows = torch.tensor([2, 0])
        screen.cols = torch.tensor([3, 1])
        screen.values = torch.tensor([[2., -3.], [1., 0.]])
        screen.original = torch.tensor([[1., -3.], [1., 0.]])
        screen.inputs = torch.tensor([[4., 5.]])
        screen.pre_norm = torch.tensor([[7., 8., 9.]])
        masked = screen.hidden([[0, 1], [1, 2]])
        torch.testing.assert_close(masked, torch.tensor([[[7., 8., 16.]], [[3., 8., 24.]]]))
        restored = screen.hidden([[0, 1]], revert=True)
        torch.testing.assert_close(restored, torch.tensor([[[7., 8., 5.]]]))
        self.assertTrue(torch.equal(screen.hidden([[]])[0], screen.pre_norm))

    def test_contrasts_and_specificity(self):
        import torch
        from figure_probe import contrasts, specificity

        gaps = torch.ones(1, 4, 4)
        pump = torch.zeros(1, 4, 4, 4)
        pump[0, :, 2, 2] = torch.tensor([0.75, 0.6, 0.2, 0.5])
        pump[0, 0, 0, 2] = 0.25
        scores = contrasts(gaps, pump)
        torch.testing.assert_close(scores[0, :, 2], torch.tensor([1., 0.5, 0.4, 0.1]))
        torch.testing.assert_close(specificity(scores)[0], torch.tensor([0., 0.5, 0.4, 0.1]))

    def test_matched_controls_exclude_selected_and_keep_sources(self):
        import torch
        from figure_probe import CONTROLS, matched_groups

        chosen = [0, 1, 4, 5]
        groups = matched_groups(torch.arange(64).reshape(16, 4), chosen, random.Random(101))
        self.assertEqual(len(groups), CONTROLS)
        for group in groups:
            self.assertFalse(set(chosen).intersection(group))
            self.assertEqual(len(set(group)), len(chosen))
            self.assertEqual([edge % 4 for edge in group], [edge % 4 for edge in chosen])
