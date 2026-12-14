import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs the Qwen dependencies")
class ChoiceControlsTest(unittest.TestCase):
    def test_body_reversals_and_fee(self):
        from affect_choice import payoff
        self.assertEqual(payoff("F",20,30,48,1),19)
        self.assertEqual(payoff("F",20,30,59,1),-3)
        self.assertEqual(payoff("F",20,70,48,1),-11)
        self.assertEqual(payoff("F",2,30,48,1),1)
        self.assertEqual(payoff("F",2,30,48,6),-4)

    def test_permutation_and_matching(self):
        from affect_choice import cases, permutations
        values=[20,20,2,2]
        orders=permutations(values)
        self.assertTrue(orders)
        for i in range(4):
            self.assertEqual(sum(values[i]==values[o[i]] for o in orders)*2,len(orders))
        rows,trials=cases()
        for trial in trials:
            linked=rows[trial["linked"][0]]
            self.assertEqual(linked["memory"],trial["yield_units"])
            for i in trial["shuffled"]+trial["masked"]:
                self.assertEqual({k:v for k,v in rows[i].items() if k!="memory"},
                                 {k:v for k,v in linked.items() if k!="memory"})
            self.assertEqual(rows[trial["masked"][0]]["memory"],"unknown")
