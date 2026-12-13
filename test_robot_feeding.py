import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from organism import Action, Measurement, Stimulus, deliver
from robot_feeding import Cartridge, Consumption, DockReflex, Ledger, PumpRobot, run


class RobotTest(unittest.TestCase):
    def test_dual_outcome_and_recovery(self):
        r=run()
        self.assertEqual((r["id_routing_correct"], r["latest_feed_correct"]), (2,1))
        self.assertEqual(r["duplicate_outcomes"], 4)
        self.assertEqual(r["read_versions"], {"S1":0,"S2":0,"S3":1})
        self.assertEqual(r["head_after_retry"], (3,.20905))
        self.assertEqual([(v["figure"],v["improvement"]) for v in r["readings"] if v["channel"]=="energy"],
                         [("M4",8),("K7",12)])
        self.assertEqual(r["readings"][1]["improvement"],-14)

    def test_contact_and_empty_cartridge(self):
        signal=Stimulus("s",0,"empty",())
        self.assertIsNone(DockReflex().respond(signal))
        command=Action("a","s","empty","pump")
        body=PumpRobot({})
        reading,=body.step(0,command)
        self.assertEqual(reading.before,reading.after)
        self.assertEqual(body.step(1,command), ())
        self.assertEqual(body.step(10), ())
        self.assertEqual(body.sense(), {"tank":48,"energy":30})
        with self.assertRaises(ValueError):
            body.step(10,replace(command,figure="other"))

    def test_concurrent_deliveries_and_conflicts(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"db"
            with closing(sqlite3.connect(path)) as db:
                ledger=Ledger(db)
                ledger.register(Stimulus("s",0,"f",()), {}, Action("a","s","f","pump"))
            msg=Measurement("m","a",1,"energy",30,38)
            def worker(_):
                with closing(sqlite3.connect(path)) as db:
                    return deliver(msg,Consumption(),Ledger(db))
            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertEqual(sum(pool.map(worker,range(12))),1)
            with closing(sqlite3.connect(path)) as db:
                ledger=Ledger(db)
                with self.assertRaises(ValueError):
                    deliver(replace(msg,after=40),Consumption(),ledger)
                with self.assertRaises(sqlite3.IntegrityError):
                    deliver(replace(msg,event_id="other",action_id="unknown"),Consumption(),ledger)
                self.assertEqual(len(ledger.memory()),1)

    def test_interruption_on_both_sides_of_commit(self):
        for phase in ("before","after"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as d:
                path=Path(d)/"db"
                with closing(sqlite3.connect(path)) as db:
                    Ledger(db).register(Stimulus("s",0,"f",()),{},None)
                script="""import os,sqlite3,sys
from robot_feeding import Ledger
class StopAtCommit(sqlite3.Connection):
    def commit(self):
        if sys.argv[2]=='after':
            super().commit()
        os._exit(37)
Ledger(sqlite3.connect(sys.argv[1],factory=StopAtCommit)).commit_weight('s','strong')
"""
                res=subprocess.run([sys.executable,"-B","-c",script,str(path),phase],cwd=Path(__file__).parent)
                self.assertEqual(res.returncode,37)
                with closing(sqlite3.connect(path)) as db:
                    ledger=Ledger(db)
                    self.assertEqual(ledger.head()[0], int(phase=="after"))
                    self.assertEqual(ledger.commit_weight("s","strong"),1)
                    self.assertAlmostEqual(ledger.head()[1],.21)
