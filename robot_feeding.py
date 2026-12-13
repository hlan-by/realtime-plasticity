"""Simulated pump-fed robot, a range-regulated drive and a durable episode ledger."""
import argparse
import heapq
import json
import sqlite3
import tempfile
from contextlib import contextmanager, closing
from dataclasses import asdict, dataclass
from pathlib import Path

from organism import Action, Body, Deviation, Drive, Measurement, Reflex, Stimulus, deliver


class DockReflex:
    def respond(self, stimulus):
        if "coupling_closed" in stimulus.features:
            return "pump"
        return None


class Consumption:
    ranges = {"tank": (0, 60), "energy": (50, 80)}

    def deviation(self, channel, value):
        low, high = self.ranges[channel]
        return Deviation(max(0, low-value), max(0, value-high))


@dataclass(frozen=True)
class Cartridge:
    volume: int
    yield_units: int
    delay: int

    def __post_init__(self):
        if min(self.volume, self.yield_units) < 0 or self.delay < 1:
            raise ValueError("Expected nonnegative amounts and a positive delay")
        if not self.volume and self.yield_units:
            raise ValueError("An empty cartridge supplies no energy")


class PumpRobot:
    """One metered portion per cartridge. Only the simulator knows its yield and delay."""
    def __init__(self, cartridges, tank=48, energy=30):
        self.cartridges = dict(cartridges)
        self.levels = {"tank": tank, "energy": energy}
        self.tick = -1
        self.pending = []
        self.executed = {}

    def sense(self):
        return self.levels.copy()

    def change(self, action_id, phase, tick, channel, delta):
        before = self.levels[channel]
        self.levels[channel] += delta
        return Measurement(f"{action_id}/{phase}", action_id, tick, channel, before, self.levels[channel])

    def step(self, tick, action=None):
        if tick < self.tick:
            raise ValueError("Body time must be monotone")
        if action and action.movement != "pump":
            raise ValueError("Unsupported movement")
        if action and self.executed.get(action.action_id, action) != action:
            raise ValueError("Conflicting motor command")
        self.tick = tick
        readings = []
        while self.pending and self.pending[0][0] <= tick:
            due, action_id, portion = heapq.heappop(self.pending)
            readings.append(self.change(action_id, "converted", due, "tank", -portion.volume))
            readings.append(self.change(action_id, "energy", due, "energy", portion.yield_units))
        if action and action.action_id not in self.executed:
            portion = self.cartridges.pop(action.figure, Cartridge(0, 0, 1))
            self.executed[action.action_id] = action
            readings.append(self.change(action.action_id, "intake", tick, "tank", portion.volume))
            if portion.volume:
                heapq.heappush(self.pending, (tick+portion.delay, action.action_id, portion))
        return tuple(readings)


@contextmanager
def writing(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise


class Ledger:
    """One database per session. A committed scalar weight is a transaction witness."""
    def __init__(self, db):
        self.db = db
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS signal(
                id TEXT PRIMARY KEY, stimulus TEXT NOT NULL, state TEXT NOT NULL,
                action_id TEXT UNIQUE, movement TEXT, read_version INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS weight_commit(
                version INTEGER PRIMARY KEY, signal_id TEXT UNIQUE REFERENCES signal(id),
                op TEXT NOT NULL, before REAL NOT NULL, after REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS outcome(
                id TEXT PRIMARY KEY, action_id TEXT NOT NULL REFERENCES signal(action_id),
                tick INTEGER NOT NULL, channel TEXT NOT NULL, before INTEGER NOT NULL,
                after INTEGER NOT NULL, improvement INTEGER NOT NULL);
        """)

    def head(self):
        return self.db.execute("SELECT version,after FROM weight_commit ORDER BY version DESC LIMIT 1").fetchone() or (0, 0.2)

    def register(self, signal, state, action):
        if action and (action.signal_id, action.figure) != (signal.signal_id, signal.figure):
            raise ValueError("Action does not belong to this stimulus")
        payload = (json.dumps(asdict(signal), sort_keys=True), json.dumps(state, sort_keys=True),
                   action.action_id if action else None, action.movement if action else None)
        with writing(self.db):
            row = self.db.execute("SELECT stimulus,state,action_id,movement,read_version FROM signal WHERE id=?",
                                  (signal.signal_id,)).fetchone()
            if row:
                if row[:-1] != payload:
                    raise ValueError("Conflicting signal ID")
                return row[-1]
            version, _ = self.head()
            self.db.execute("INSERT INTO signal VALUES (?,?,?,?,?,?)", (signal.signal_id, *payload, version))
            return version

    def commit_weight(self, signal_id, operation):
        with writing(self.db):
            old = self.db.execute("SELECT op,version FROM weight_commit WHERE signal_id=?", (signal_id,)).fetchone()
            if old:
                if old[0] != operation:
                    raise ValueError("Conflicting operation for the same signal")
                return old[1]
            version, weight = self.head()
            updated = {"strong": weight + .05*(.4-weight), "weak": .995*weight, "hold": weight}[operation]
            self.db.execute("INSERT INTO weight_commit VALUES (?,?,?,?,?)",
                            (version+1, signal_id, operation, weight, updated))
            return version+1

    def record(self, observation, improvement):
        values = (observation.action_id, observation.tick, observation.channel,
                  observation.before, observation.after, improvement)
        with writing(self.db):
            old = self.db.execute("SELECT action_id,tick,channel,before,after,improvement FROM outcome WHERE id=?",
                                  (observation.event_id,)).fetchone()
            if old:
                if old != values:
                    raise ValueError("Conflicting measurement ID")
                return False
            self.db.execute("INSERT INTO outcome VALUES (?,?,?,?,?,?,?)", (observation.event_id, *values))
        return True

    def memory(self):
        rows = self.db.execute("""
            SELECT outcome.id, signal.id, action_id, stimulus, tick, channel, before, after, improvement
            FROM outcome JOIN signal USING(action_id) ORDER BY tick, outcome.id""")
        return [dict(event=e, signal=s, action=a, figure=json.loads(st)["figure"], tick=t,
                     channel=c, before=b, after=v, improvement=i) for e,s,a,st,t,c,b,v,i in rows]


def receive(stimulus: Stimulus, body: Body, reflex: Reflex, ledger: Ledger):
    movement = reflex.respond(stimulus)
    action = Action("act-"+stimulus.signal_id, stimulus.signal_id, stimulus.figure, movement) if movement else None
    ledger.register(stimulus, body.sense(), action)
    return action


def trial(path: Path, body: Body, reflex: Reflex, drive: Drive):
    first = Stimulus("S1", 0, "K7", ("coupling_closed",))
    second = Stimulus("S2", 1, "M4", ("coupling_closed",))
    third = Stimulus("S3", 2, "X", ("edge_visible",))
    with closing(sqlite3.connect(path)) as db:
        ledger = Ledger(db)
        for stimulus in (first, second):
            action = receive(stimulus, body, reflex, ledger)
            for msg in body.step(stimulus.tick, action):
                deliver(msg, drive, ledger)
        # Both signals were read at v0. Deliberately publish their proposals in reverse order.
        ledger.commit_weight("S2", "weak")
        receive(third, body, reflex, ledger)
        ledger.commit_weight("S1", "strong")
        ledger.commit_weight("S3", "hold")
        before_outcomes = ledger.head()
        delayed = (*body.step(4), *body.step(7))
        for msg in reversed(delayed):
            deliver(msg, drive, ledger)
        original = ledger.memory()
    with closing(sqlite3.connect(path)) as db:
        recovered = Ledger(db)
        duplicates = sum(not deliver(m, drive, recovered) for m in delayed)
        version_on_retry = recovered.commit_weight("S1", "strong")
        assert recovered.memory() == original and recovered.head() == before_outcomes
        # The naive rule uses the latest feeding action, excluding the later visual cue.
        energy = [m for m in delayed if m.channel == "energy"]
        return dict(ranges=Consumption.ranges, readings=original,
                    delivery_order=[m.event_id for m in reversed(delayed)],
                    read_versions=dict(db.execute("SELECT id,read_version FROM signal ORDER BY id")),
                    commits=[list(x) for x in db.execute("SELECT * FROM weight_commit ORDER BY version")],
                    head_before_delayed=before_outcomes, head_after_retry=recovered.head(),
                    duplicate_outcomes=duplicates, original_version_on_weight_retry=version_on_retry,
                    latest_feed_correct=sum(m.action_id=="act-S2" for m in energy),
                    id_routing_correct=sum(any(r["event"]==m.event_id and r["figure"]==fig
                                              for r in original) for m,fig in zip(energy, ("M4","K7"))),
                    energy_events=len(energy), final_body=body.sense())


def run():
    with tempfile.TemporaryDirectory() as tmp:
        body = PumpRobot({"K7": Cartridge(12, 20, 7), "M4": Cartridge(14, 8, 3)})
        return trial(Path(tmp)/"episodes.sqlite", body, DockReflex(), Consumption())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
