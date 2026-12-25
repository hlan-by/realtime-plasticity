import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class TraceTests(unittest.TestCase):
    def test_trace_has_outcome_clock_and_limits(self):
        import torch
        from trace_probe import update

        trace = torch.zeros(2)
        activity = torch.tensor([1., 0.5])
        update(trace, activity, 28)
        torch.testing.assert_close(trace, torch.tensor([0.125, 0.0625]))
        update(trace, activity, -14)
        torch.testing.assert_close(trace, torch.tensor([-1/64, -1/128]))
        update(trace, activity, 0)
        torch.testing.assert_close(trace, torch.tensor([-7/512, -7/1024]))

    def test_assignment_uses_original_activity_and_only_completed_outcomes(self):
        import torch
        from trace_probe import TraceMotor

        class Net:
            trace = torch.zeros(4)
            motor = torch.zeros(4, 1)
            activity = torch.eye(4)[None]

            def forward(self, trace, groups):
                return trace.view(1, 1, 4).clone(), None

        for arm in ("linked", "shuffled", "off"):
            motor = TraceMotor(Net(), arm, 201)
            rows = [dict(tick=i, state=0, cue=i, reward=2*i+1) for i in range(4)]
            for i, row in enumerate(rows):
                self.assertEqual(motor.version, 0)
                motor.observe(row, i + 3)
            self.assertEqual(sorted(r["source"] for r in rows), list(range(4)))
            for i, row in enumerate(rows):
                self.assertEqual(row["commit_tick"], 6)
                self.assertEqual(row["source"] != i, arm == "shuffled")
                expected = rows[row["source"]]["reward"] / 14 / 8 * (7/8)**(3-i)
                self.assertAlmostEqual(motor.decision(0, i)["margin"], 0 if arm == "off" else expected)
            self.assertFalse(motor.batch)

    def test_identity_across_states_and_rival(self):
        import torch
        from trace_probe import identity

        refs = torch.eye(4).expand(4, -1, -1)
        self.assertTrue((identity(refs[None], refs) == 1).all())
        self.assertTrue((identity(refs.roll(1, 1)[None], refs) == -1).all())

    def test_static_pump_bias_cancels(self):
        import torch
        from trace_probe import interaction, specificity

        margins = torch.zeros(3, 2, 4, 4)
        margins[1] += 3
        margins[2, 1, 2, 2] -= 0.5
        margins[2, 1, 2, 3] -= 0.3
        torch.testing.assert_close(specificity(interaction(margins)), torch.tensor([0., 0.4]))
