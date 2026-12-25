import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class SupplyTests(unittest.TestCase):
    def fixture(self):
        return dict(seed=900, expected={"0": 20, "1": 2}, actual={"0": 20, "1": 2},
                    fixtures=[dict(pair=[0, 1], lines=[1, 0], fallback=0, flip=False,
                                   ranked=["press", "light"],
                                   reference={"0": {"press": 0, "light": 0},
                                              "1": {"press": 1, "light": 0}})])

    def test_exact_mixture_integrates_both_possible_delays(self):
        from supply_risk import compare, decisions, ReturnTable
        table = ReturnTable()
        report = dict(choices=decisions(table), runs=[dict(memory=self.fixture())])
        rows = compare(report, table, .125)
        r = next(x for x in rows if x["start"] == 24 and x["lag"] == 3)
        self.assertEqual(r["outcomes"]["higher"]["recovery_counts"], [1, 0])
        self.assertEqual(r["outcomes"]["higher"]["expected_recovered"], .875)
        self.assertEqual(r["outcomes"]["wait"]["expected_recovered"], 0)

    def test_replay_updates_only_the_logged_role(self):
        from supply_risk import train, episode, memory
        row = self.fixture()
        m = memory(row)
        base = episode(m, m["fixtures"][0], 24, 3, "higher")
        report = dict(calibration=[row], training=[dict(seed=900, index=0, start=24, lag=3,
                                                       role="higher", value=base["value"])])
        timely, _ = train(report, 0)
        late, n = train(report, 1)
        self.assertEqual(n, 1)
        self.assertEqual(int(late.counts.sum()), 1)
        self.assertEqual(int(late.counts[1, 0, 1]), 1)
        self.assertLess(float(late.values[1, 0, 1]), float(timely.values[1, 0, 1]))


if __name__ == "__main__":
    unittest.main()
