import json
import unittest
from pathlib import Path

from audit_stream import audit


class StreamReplayTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parent / "experiments/stream-cpu.json"
        self.report = json.loads(path.read_text(encoding="utf-8"))

    def test_published_stream_replays_from_inner_products(self):
        table = audit(self.report)
        self.assertEqual(len(table), 9)
        self.assertTrue(all(row["next_total"] == 84 for row in table))
        linked = [row for row in table if row["arm"] == "linked"]
        self.assertTrue(all(row["immediate_correct_direction"] == 96 for row in linked))

    def test_premature_release_and_wrong_snapshot(self):
        block = self.report["runs"][0]["blocks"][0]
        block["release"] -= 1
        with self.assertRaisesRegex(ValueError, "premature release"):
            audit(self.report)
        block["release"] += 1
        series = self.report["runs"][0]["arms"]["linked"]["records"]
        series[0]["before"] = series[0]["after"]
        with self.assertRaisesRegex(ValueError, "margin replay"):
            audit(self.report)
