import json
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.values = [dict(wait=-30, higher=-26, lower=-34),
                       dict(wait=-32, higher=-47, lower=-37)]
        self.f = dict(pair=[1, 3], lines=[1, 3], fallback=0, flip=False,
                      ranked=["light", "press"],
                      reference={3: {"light": 0, "press": 1}, 1: {"light": 1, "press": 1}})
        self.m = dict(expected={3: 20, 1: 2}, actual={3: 20, 1: 2}, fixtures=[self.f])

    def test_same_memory_reverses_action_in_both_directions(self):
        from online_reliability import Monitor
        agent = Monitor(self.values, .05)
        self.assertEqual(agent.choose(), "higher")
        for _ in range(10):
            agent.update(True)
        self.assertEqual(agent.choose(), "wait")
        for _ in range(30):
            agent.update(False)
        self.assertEqual(agent.choose(), "higher")
        self.assertEqual(agent.count, 40)

    def test_one_observation_even_if_a_paid_sensor_causes_shutdown(self):
        from online_reliability import cycle, PERIOD, PumpRobot
        robot = PumpRobot({}, tank=48, energy=24)
        obs = []
        first = cycle(robot, 0, self.m, self.f, "higher", 1, obs.append)
        self.assertEqual(first["stopped"], 6)
        self.assertEqual(first["backup"], 24)
        self.assertEqual(first["energy"], 0)
        self.assertEqual(first["dumped"], 20)
        self.assertEqual(obs, [True])
        second = cycle(robot, PERIOD, self.m, self.f, "higher", 0, obs.append)
        self.assertEqual(second["energy"], 64)
        self.assertEqual(second["work"], 40)
        self.assertEqual(second["backup"], 0)
        self.assertEqual(obs, [True, False])
        self.assertEqual(robot.levels, {"tank": 48, "energy": 24})
        self.assertFalse(robot.pending)

    def test_continuous_body_matches_finite_emergency_until_tick_18(self):
        from online_reliability import cycle, PumpRobot
        from future_probe import episode
        for role in ("wait", "higher", "lower"):
            for extra in (0, 1):
                for flip in (True, False):
                    f = dict(self.f, flip=flip)
                    single = episode(self.m, f, 24, 3, role, extra_delay=extra)
                    r = cycle(PumpRobot({}, tank=48, energy=24), 0, self.m, f, role, extra)
                    for k in ("value", "stopped", "recovered", "line"):
                        self.assertEqual(single[k], r[k])
                    self.assertEqual(r["missed"], bool(extra))

    def test_no_future_or_current_outcome_in_choice(self):
        from online_reliability import run
        prefix = [0]*20
        a = run(self.m, self.values, 17, prefix+[1]*20)
        b = run(self.m, self.values, 17, prefix+[0]*20)
        self.assertEqual(a[:20], b[:20])
        self.assertEqual(a[20]["forecast"], b[20]["forecast"])
        self.assertEqual(a[20]["role"], b[20]["role"])
        self.assertNotEqual(a[20]["after"], b[20]["after"])
        self.assertNotEqual(a[-1]["role"], b[-1]["role"])

    def test_controls_cannot_use_an_incomplete_block(self):
        from online_reliability import run, BLOCK
        delays = [int(i % 3 == 0) for i in range(3*BLOCK)]
        for mode in ("lagged", "shuffled"):
            events = run(self.m, self.values, 71, delays, mode)
            self.assertTrue(all(e["source"] is None for e in events[:BLOCK]))
            for i in (0, BLOCK):
                src = [e["source"] for e in events[i+BLOCK:i+2*BLOCK]]
                self.assertCountEqual(src, range(i, i+BLOCK))
                self.assertEqual(src == list(range(i, i+BLOCK)), mode == "lagged")

    def test_resuming_at_boundary_keeps_pending_forecast(self):
        from online_reliability import run
        stream = [0, 1, 0, 0]*12
        events = run(self.m, self.values, 77, stream)
        state = dict(seed=77, next=17, monitor=dict(values=self.values, count=17,
                                                   probability=events[16]["after"]))
        loaded = json.loads(json.dumps(state))
        replay = run(self.m, self.values, 77, stream, checkpoint=loaded)
        self.assertEqual(replay, events[17:])
        with self.assertRaises(ValueError):
            run(self.m, self.values, 78, stream, checkpoint=loaded)

    def test_confirmation_does_not_count_interrupted_streak(self):
        from online_reliability import Confirmation
        c = Confirmation()
        for role in ("wait", "higher", "higher", "wait", "higher", "higher"):
            self.assertEqual(c.choose(role), "wait")
        self.assertEqual(c.choose("higher"), "higher")
        self.assertEqual(c.choose("wait"), "higher")

    def test_constant_streams_and_alternating_streams_share_draws(self):
        from online_reliability import schedule, RATES
        reliable, _ = schedule(1001, RATES[0])
        unreliable, _ = schedule(1001, RATES[1])
        actual, segments = schedule(1001)
        self.assertEqual(len(reliable), len(actual))
        self.assertTrue(all(a <= b for a, b in zip(reliable, unreliable)))
        for part in segments:
            start = part["start"]
            stop = start + part["length"]
            source = reliable if part["rate"] == RATES[0] else unreliable
            self.assertEqual(actual[start:stop], source[start:stop])

    def test_delay_requires_three_consecutive_choices_and_counts_misses(self):
        from online_reliability import responses
        segments = [dict(start=0, length=1, rate=.05), dict(start=1, length=6, rate=.65)]
        events = [dict(role=r) for r in ["higher", "higher", "wait", "higher", "wait", "wait", "wait"]]
        self.assertEqual(responses(events, segments, self.values)[0]["delay"], 3)
        events[-1]["role"] = "higher"
        self.assertIsNone(responses(events, segments, self.values)[0]["delay"])


if __name__ == "__main__":
    unittest.main()
