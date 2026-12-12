import asyncio
import math
import unittest

from plasticity import Network, Observer, STEP, TAU_MS


class OnlineTest(unittest.IsolatedAsyncioTestCase):
    async def test_conflicting_signals_and_cleanup(self):
        net = Network()
        obs = Observer(net)
        tasks = []
        for i in range(1000):
            inputs = [(0, 0), (9, 1)] if i % 2 == 0 else [(0, 1), (11, 0)]
            reply, task = obs.submit(inputs)
            self.assertEqual(reply.version, 0)
            self.assertEqual(reply.output_ms, 1 if i % 2 else 10)
            tasks.append(task)
        await asyncio.gather(*tasks)
        self.assertEqual(obs.peak, 1000)
        self.assertEqual(obs.active, set())
        self.assertEqual(net.version, 1000)
        self.assertAlmostEqual(net.weights[0], 0.30)
        self.assertEqual(net.weights[1], 1.0)

    async def test_next_response_uses_learned_weight(self):
        net = Network()
        net.weights[0] = 0.8 - STEP * math.exp(-10 / TAU_MS) / 2
        obs = Observer(net)
        self.assertIsNone(net.respond(1, [(0, 0)]).output_ms)
        _, task = obs.submit([(0, 0), (9, 1)])
        await task
        self.assertEqual(net.respond(2, [(0, 0)]).output_ms, 1)

    async def test_silent_response(self):
        net = Network()
        obs = Observer(net)
        reply, task = obs.submit([(0, 0)])
        self.assertIsNone(reply.output_ms)
        await task
        self.assertEqual(net.weights, [0.3, 0.9])
        self.assertEqual(net.version, 0)
