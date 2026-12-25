"""Costly information seeking when the fallback supply cannot reveal improvement."""
import argparse
import json
import random
from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path
from statistics import mean, median

from online_reliability import (PERIOD, RESERVE, ROOT, PumpRobot, calibrate, cycle, digest,
                                fixtures, memory)


HORIZON = 24
GRID = 1000
SEEDS = tuple(range(1301, 1333))
INTERVALS = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64)
MODES = ("plan", "immediate", "periodic", "shuffled", "always", "never")
GOOD, BAD = .05, .65  # Simulator and evaluator only.


@dataclass(frozen=True)
class Forecast:
    good: float
    bad: float
    switch: float

    def risk(self, belief):
        return self.good + belief*(self.bad-self.good)

    def advance(self, belief, receipt):
        """Probability of the unreliable state. None means no observation."""
        if receipt is not None:
            likelihood = self.bad if receipt else 1-self.bad
            marginal = self.risk(belief) if receipt else 1-self.risk(belief)
            if marginal <= 0:
                raise ValueError("Impossible observation")
            belief = belief*likelihood/marginal
        return self.switch + (1-2*self.switch)*belief


def calibration_bits():
    """Unlabelled timing logs from separate, continuously sampled simulated lines."""
    streams = []
    for seed in range(1201, 1265):
        rng = random.Random(seed+810000)
        poor = rng.randrange(2)
        bits = []
        for _ in range(512):
            bits.append(int(rng.random() < (BAD if poor else GOOD)))
            if rng.random() < .02:
                poor = 1-poor
        streams.append(bits)
    return streams


def fit(streams):
    """Moment estimates for a symmetric, persistent two-state binary observation model."""
    mu = mean(b for stream in streams for b in stream)
    def cov(lag):
        return mean((a-mu)*(b-mu) for s in streams for a, b in zip(s, s[lag:]))
    near, far = cov(1), cov(9)
    if not near > far > 0:
        return Forecast(mu, mu, .5)
    persistence = (far/near)**(1/8)
    width = min(sqrt(near/persistence), mu-.0001, 1-mu-.0001)
    return Forecast(mu-width, mu+width, (1-persistence)/2)


def interpolate(values, x):
    scaled = x * (len(values)-1)
    i = min(int(scaled), len(values)-2)
    return values[i]+(scaled-i)*(values[i+1]-values[i])


class Planner:
    """One current bodily return plus expected future returns, with no curiosity bonus."""
    def __init__(self, model, values, horizon=HORIZON, grid=GRID):
        if horizon < 1 or grid < 2:
            raise ValueError("Invalid planning resolution")
        self.model = model
        self.values = values
        self.horizon = horizon
        self.future = [0.]*(grid+1)
        for _ in range(horizon-1):
            self.future = [max(self.scores(i/grid)) for i in range(grid+1)]

    def scores(self, belief, informative=True):
        p = self.model.risk(belief)
        future = lambda bit: interpolate(self.future, self.model.advance(belief, bit))
        wait = self.values[0]["wait"] + future(None)
        inspect = (1-p)*self.values[0]["higher"] + p*self.values[1]["higher"]
        continuation = (1-p)*future(False)+p*future(True) if informative else future(None)
        return wait, inspect+continuation

    def margin(self, belief, informative=True):
        wait, inspect = self.scores(belief, informative)
        return inspect-wait


def schedule(seed, permanent=False):
    """Hidden switches with random durations. Permanent streams never improve after the fall."""
    lengths = random.Random(seed+820000)
    bits = random.Random(seed+830000)
    segments, delays = [], []
    for i in range(7):
        rate = BAD if i % 2 or (permanent and i) else GOOD
        length = lengths.randint(32, 72)
        segments.append(dict(start=len(delays), length=length, rate=rate))
        delays.extend(int(bits.random() < rate) for _ in range(length))
    return delays, segments


def decide(mode, margin, immediate, idle, interval):
    if mode == "always":
        return True
    if mode == "never":
        return False
    if mode == "periodic":
        return immediate > 0 or idle >= interval
    if mode not in MODES:
        raise ValueError(mode)
    return margin > 0


def run(m, seed, delays, planner, mode, interval=None):
    """Only an actual inspection exposes the experimental line's deadline bit."""
    body = PumpRobot({}, tank=48, energy=RESERVE)
    belief, idle = 0., 0  # Common optimistic initial condition.
    events = []
    for t, (late, (index, f)) in enumerate(zip(delays, fixtures(m["fixtures"], seed, len(delays)),
                                                strict=True)):
        advantage = planner.margin(belief)
        immediate = planner.margin(belief, informative=False)
        paid = decide(mode, advantage, immediate, idle, interval)
        # Waiting uses a punctual fallback line with a random cartridge. No
        # measurement on that line, including bodily payoff, depends on late.
        result = cycle(body, PERIOD*t, m, f, "higher" if paid else "wait", late if paid else 0)
        receipt = result["missed"] if paid else None
        after = planner.model.advance(belief, receipt)
        events.append(dict(tick=t, template=index, belief=belief, risk=planner.model.risk(belief),
                           margin=advantage, immediate=immediate, idle=idle, paid=paid, receipt=receipt,
                           after=after, value=result["value"], recovered=result["recovered"],
                           stopped=result["stopped"], sensor=result["sensor"], line=result["line"]))
        belief, idle = after, 0 if paid else idle+1
    return events


def select_interval(report, greedy):
    """Separate validation on calibration banks. Score the same feasible alternatives."""
    returns = {period: [] for period in INTERVALS}
    for i, original in enumerate(report["calibration"]):
        seed = 1265+i
        m = memory(original)
        delays, _ = schedule(seed)
        options = [run(m, seed, delays, greedy, mode) for mode in ("never", "always")]
        for period in INTERVALS:
            belief, idle = 0., 0
            for wait, inspect in zip(*options, strict=True):
                paid = decide("periodic", 0., greedy.margin(belief), idle, period)
                event = inspect if paid else wait
                returns[period].append(event["value"])
                belief = greedy.model.advance(belief, event["receipt"])
                idle = 0 if paid else idle+1
    scores = {str(k): mean(v) for k, v in returns.items()}
    return int(max(scores, key=scores.get)), scores


def summarize(events, segments):
    probes = [e for e in events if e["paid"]]
    # Require previous avoidance, an immediate disadvantage and a change of
    # choice when the future use of the observation alone is removed.
    retries = [e for e in probes if e["idle"] and e["immediate"] < 0 and e["margin"] > 0]
    changes = []
    for old, new in zip(segments, segments[1:]):
        if new["rate"] >= old["rate"]:
            continue
        i = new["start"]
        part = events[i:i+new["length"]]
        first = next((j for j, e in enumerate(part) if e["paid"]), None)
        sustained = next((j for j in range(len(part)-2) if all(e["paid"] for e in part[j:j+3])), None)
        changes.append(dict(start=i, waiting=not events[i-1]["paid"], first=first, sustained=sustained))
    return dict(n=len(events), probes=len(probes), retries=len(retries),
                lost_now=sum(-e["immediate"] for e in retries),
                recovered=sum(e["recovered"] for e in events),
                distance=-mean(e["value"] for e in events), changes=changes)


def evaluate(report, full):
    values, counts = calibrate(report)
    logs = calibration_bits()
    model = fit(logs)
    randomizer = random.Random(840001)
    for log in logs:
        randomizer.shuffle(log)
    null = fit(logs)
    plan = Planner(model, values)
    greedy = Planner(model, values, horizon=1)
    shuffled = Planner(null, values)
    interval, scores = select_interval(report, greedy)
    result = dict(values=values, counts=counts, model=asdict(model), null=asdict(null),
                  horizon=HORIZON, grid=GRID, interval=interval, validation=scores, runs=[])
    for seed, source in zip(SEEDS, report["runs"], strict=True):
        m = memory(source["memory"])
        for permanent in (False, True):
            delays, segments = schedule(seed, permanent)
            row = dict(seed=seed, memory_seed=m["seed"], permanent=permanent, segments=segments, arms={})
            result["runs"].append(row)
            for mode in MODES:
                planner = {"immediate": greedy, "periodic": greedy, "shuffled": shuffled}.get(mode, plan)
                events = run(m, seed, delays, planner, mode, interval)
                arm = summarize(events, segments)
                if full or seed == SEEDS[0]:
                    arm["events"] = events
                row["arms"][mode] = arm
            # Offline expected performance if the same number of inspections
            # were placed uniformly in this stream. Cycle entry conditions match.
            active, passive = row["arms"]["always"], row["arms"]["never"]
            fraction = row["arms"]["plan"]["probes"]/active["n"]
            row["matched"] = {k: fraction*active[k]+(1-fraction)*passive[k]
                              for k in ("recovered", "distance")}
    return result, plan


def aggregate(result, permanent):
    rows = [r for r in result["runs"] if r["permanent"] == permanent]
    totals = {}
    for mode in MODES:
        arms = [r["arms"][mode] for r in rows]
        out = {k: sum(a[k] for a in arms) for k in ("n", "probes", "recovered")}
        if mode == "plan":
            out["retries"] = sum(a["retries"] for a in arms)
            out["lost_now"] = sum(a["lost_now"] for a in arms)
        out["distance"] = sum(a["distance"]*a["n"] for a in arms)/out["n"]
        changes = [c for a in arms for c in a["changes"] if c["waiting"]]
        out["waiting"] = len(changes)
        for k in ("first", "sustained"):
            delays = [c[k] for c in changes if c[k] is not None]
            out[k] = dict(n=len(delays), median=median(delays) if delays else None)
        totals[mode] = out
    totals["matched"] = dict(recovered=sum(r["matched"]["recovered"] for r in rows),
                             distance=sum(r["matched"]["distance"]*r["arms"]["plan"]["n"]
                                          for r in rows)/totals["plan"]["n"])
    return totals


def experiment(path, output, full):
    output.mkdir(parents=True, exist_ok=False)
    report = json.loads(path.read_bytes())
    result, plan = evaluate(report, full)
    result.update(source_sha256=digest(path), changing=aggregate(result, False),
                  permanent=aggregate(result, True))
    events = result["runs"][0]["arms"]["plan"]["events"]
    state = dict(model=result["model"], values=result["values"], horizon=HORIZON, grid=GRID,
                 belief=events[-1]["after"])
    saved = output / "curiosity-state.json"
    saved.write_text(json.dumps(state, indent=2)+"\n", encoding="utf-8")
    data = json.loads(saved.read_bytes())
    restored = Planner(Forecast(**data["model"]), data["values"], data["horizon"], data["grid"])
    if restored.margin(data["belief"]) != plan.margin(events[-1]["after"]):
        raise AssertionError("Reloaded decision changed")
    result["state_sha256"] = digest(saved)
    file = output / "curiosity.json"
    file.write_text(json.dumps(result, indent=None if full else 2, allow_nan=False)+"\n", encoding="utf-8")
    print(result["model"], result["null"], result["interval"])
    print(result["changing"]["plan"], result["permanent"]["plan"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "future-probe.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    experiment(args.source, args.output, args.full)
