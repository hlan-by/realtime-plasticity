import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class InnerLoopTest(unittest.TestCase):
    def test_signed_trace_survives_an_intervening_write(self):
        import torch
        from inner_loop import Projection

        projection = Projection.__new__(Projection)
        projection.layer = torch.nn.Linear(3, 2, bias=False)
        projection.rows = torch.tensor([0, 1])
        projection.cols = torch.tensor([0, 2])
        with torch.no_grad():
            projection.layer.weight.copy_(torch.tensor([[1., 7., -1.], [-1., 8., 1.]]))
            projection.start = projection.read()
            projection.signs = projection.start.sign()
            projection.bounds = 2 * projection.start.abs()
            projection.theta = projection.kappa = 0.1
            projection.inputs = torch.tensor([[1., 0.], [1., 1.]])
            outputs = torch.tensor([[1., -1.], [1., 1.]])
            trace = projection.trace(0, 0, outputs)
            outputs.neg_()
            projection.write(projection.start * 0.5)
            self.assertEqual(projection.commit(trace, 14, 1., 1.), 2)
            torch.testing.assert_close(projection.read(), torch.tensor([[0.575, -0.5], [-0.4975, 0.5]]))
            previous = projection.read()
            self.assertEqual(projection.commit(trace, 0, 1., 1.), 0)
            self.assertTrue(torch.equal(projection.read(), previous))
            projection.commit(trace, -4, 1., 1.25)
            self.assertLess(float(projection.read()[0, 0]), float(previous[0, 0]))
            torch.testing.assert_close(projection.layer.weight[:, 1], torch.tensor([7., 8.]))
            with self.assertRaises(ValueError):
                projection.write(-projection.start)

    def test_shuffled_internal_feedback_preserves_motor_assignment(self):
        import torch
        from inner_loop import AdaptiveMotor

        class FakeProjection:
            def __init__(self):
                self.assignments = []

            def evaluate(self):
                return torch.eye(4).repeat(4, 1, 1), torch.zeros(4, 4), None

            def trace(self, state, cue, outputs):
                return cue

            def commit(self, trace, reward, up, down):
                self.assignments.append((trace, reward))
                return 0

        projection = FakeProjection()
        motor = AdaptiveMotor(projection, "shuffled", 11)
        for cue, reward in enumerate((14, -4, 10, -8)):
            event = dict(state=0, cue=cue, tick=cue, reward=reward, energy=60, tank=48)
            motor.remember(event)
            motor.observe(event, cue + 3)
        torch.testing.assert_close(motor.weights[0], torch.tensor([0.6, -0.6, 0.6, -0.6]))
        self.assertEqual(sorted(value for _, value in projection.assignments), [-8, -4, 10, 14])
        for cue, value in projection.assignments:
            self.assertNotEqual(value, (14, -4, 10, -8)[cue])
        self.assertFalse(motor.traces)
