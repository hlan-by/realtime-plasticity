"""Infer how often an unreliable supply recovers from self-selected deadline observations."""
import argparse
import json
import random
from dataclasses import asdict, dataclass
from math import isclose
from pathlib import Path
from statistics import mean, median

from curiosity import BAD, GOOD, GRID, HORIZON, Forecast, Planner, calibration_bits, fit
from online_reliability import (PERIOD, RESERVE, ROOT, PumpRobot, calibrate, cycle, digest,
                                fixtures, memory)


SEEDS = tuple(range(1401, 1433))
LENGTH = 1024
CONDITIONS = {"fast": .08, "slow": .005, "permanent": 0., "late": None}
MULTIPLIERS = (0., .25, 1., 4.)
PRIOR = (.15, .20, .55, .10)  # Same initial mean as the symmetric model.
BINS = 64
WINDOW = 128


@dataclass(frozen=True)
class Asymmetric(Forecast):
    recovery: float

    def advance(self, belief, receipt):
        if receipt is not None:
            p = self.risk(belief)
            belief = (belief*self.bad/p if receipt else belief*(1-self.bad)/(1-p))
        return self.switch + (1-self.switch-self.recovery)*belief


class Filter:
    """Posterior over persistent recovery rates and conditional current states."""
    def __init__(self, base, weights=PRIOR, beliefs=None):
        self.models = [Asymmetric(**asdict(base), recovery=x*base.switch) for x in MULTIPLIERS]
        self.weights = list(weights)
        self.beliefs = [0.]*len(weights) if beliefs is None else list(beliefs)
        if (len(weights) != len(self.models) or len(self.beliefs) != len(weights)
                or not isclose(sum(weights), 1.) or
                any(not 0 <= v <= 1 for v in self.weights+self.beliefs)):
            raise ValueError("Invalid joint posterior")

    @property
    def belief(self):
        return sum(w*b for w, b in zip(self.weights, self.beliefs))

    @property
    def rate(self):
        return sum(w*m.recovery for w, m in zip(self.weights, self.models))

    def observe(self, receipt):
        if receipt is not None:
            risks = [m.risk(b) for m, b in zip(self.models, self.beliefs)]
            mass = [w*(p if receipt else 1-p) for w, p in zip(self.weights, risks)]
            self.weights = [x/sum(mass) for x in mass]
        self.beliefs = [m.advance(b, receipt) for m, b in zip(self.models, self.beliefs)]

    def snapshot(self):
        return dict(weights=self.weights.copy(), beliefs=self.beliefs.copy())


class Decisions:
    """Plan at the posterior mean rate, interpolating between nearby fixed-rate planners."""
    def __init__(self, base, values, bins=BINS, grid=GRID):
        if bins < 4 or bins % 4:
            raise ValueError("Include the old symmetric planner exactly")
        self.base = base
        self.maximum = max(MULTIPLIERS)*base.switch
        self.plans = [Planner(Asymmetric(**asdict(base), recovery=self.maximum*i/bins),
                              values, HORIZON, grid) for i in range(bins+1)]

    def margin(self, belief, rate):
        x = min(len(self.plans)-1, max(0., rate/self.maximum*(len(self.plans)-1)))
        i = min(int(x), len(self.plans)-2)
        a = self.plans[i].margin(belief)
        return a+(x-i)*(self.plans[i+1].margin(belief)-a)

    def transfer(self, weights):
        """Start certainly unreliable, retaining only learned weights, without new evidence."""
        agent = Filter(self.base, weights, [1.]*len(weights))
        for t in range(WINDOW):
            if self.margin(agent.belief, agent.rate) > 0:
                return t
            agent.observe(None)
        return None


def environment(seed, condition):
    """Hidden state and receipt draws are never passed to the controller."""
    rng = random.Random(seed+850000)
    timing = random.Random(seed+860000)
    poor = False
    states, delays = [], []
    for t in range(LENGTH):
        if condition == "late" and t >= LENGTH//2:
            poor = False
        states.append(poor)
        delays.append(timing.random() < (BAD if poor else GOOD))
        if rng.random() < ((CONDITIONS[condition] or 0.) if poor else .02):
            poor = not poor
    return states, delays


def shuffled_filter(base, events, seed):
    """Retrospective control. Permute only observed outcomes at fixed inspection times."""
    observed = [e["receipt"] for e in events if e["paid"]]
    random.Random(seed+870000).shuffle(observed)
    replay = Filter(base)
    for e in events:
        replay.observe(observed.pop() if e["paid"] else None)
    return replay


def run(m, seed, delays, bank, agent):
    robot = PumpRobot({}, tank=48, energy=RESERVE)
    events = []
    draws = fixtures(m["fixtures"], seed, len(delays))
    for t, (late, (j, f)) in enumerate(zip(delays, draws, strict=True)):
        b, q = agent.belief, agent.rate
        margin = bank.margin(b, q)
        immediate = bank.plans[0].margin(b, informative=False)
        paid = margin > 0
        result = cycle(robot, PERIOD*t, m, f, "higher" if paid else "wait", int(late and paid))
        receipt = result["missed"] if paid else None
        agent.observe(receipt)
        events.append(dict(tick=t, template=j, belief=b, rate=q, margin=margin, immediate=immediate,
                           paid=paid, receipt=receipt, after=agent.rate, value=result["value"],
                           recovered=result["recovered"], stopped=result["stopped"]))
    return events


def summarize(events, states, agent, bank):
    def retries(i):
        e = events[i]
        return bool(i and not events[i-1]["paid"] and e["paid"] and e["immediate"] < 0)

    changes = []
    for i in range(1, len(states)):
        if states[i-1] and not states[i]:
            end = next((j for j in range(i+1, len(states)) if states[j]), len(states))
            first = next((j-i for j in range(i, end) if events[j]["paid"]), None)
            changes.append(dict(start=i, length=end-i, first=first, waiting=not events[i-1]["paid"]))
    return dict(n=len(events), probes=sum(e["paid"] for e in events),
                retries=sum(retries(i) for i in range(len(events))),
                poor_probes=sum(s and e["paid"] for s, e in zip(states, events)),
                recovered=sum(e["recovered"] for e in events),
                distance=-mean(e["value"] for e in events), changes=changes,
                rate=agent.rate, weights=agent.weights, transfer=bank.transfer(agent.weights))


def aggregate(rows, condition, mode):
    arms = [r[mode] for r in rows if r["condition"] == condition]
    out = dict(rate=mean(a["rate"] for a in arms),
               transfer=sum(a["transfer"] is not None for a in arms),
               capped_wait=mean(WINDOW if a["transfer"] is None else a["transfer"] for a in arms))
    if mode == "shuffled":
        return out
    changes = [c for a in arms for c in a["changes"]]
    times = [c["first"] for c in changes if c["first"] is not None]
    out.update({k: sum(a[k] for a in arms) for k in ("n", "probes", "retries", "poor_probes", "recovered")})
    out.update(distance=mean(a["distance"] for a in arms), improvements=len(changes),
               sampled=len(times), median=median(times) if times else None)
    return out


def experiment(path, output, full):
    output.mkdir(parents=True, exist_ok=False)
    report = json.loads(path.read_bytes())
    base = fit(calibration_bits())
    values, _ = calibrate(report)
    bank = Decisions(base, values)
    rows = []
    for seed, source in zip(SEEDS, report["runs"], strict=True):
        m = memory(source["memory"])
        for condition in CONDITIONS:
            states, delays = environment(seed, condition)
            row = dict(seed=seed, condition=condition, poor=sum(states))
            for mode in ("adaptive", "fixed"):
                agent = Filter(base, PRIOR if mode == "adaptive" else (0., 0., 1., 0.))
                events = run(m, seed, delays, bank, agent)
                row[mode] = summarize(events, states, agent, bank)
                if full or seed == SEEDS[0]:
                    row[mode]["events"] = events
                if mode == "adaptive":
                    null = shuffled_filter(base, events, seed)
                    row["shuffled"] = dict(rate=null.rate, weights=null.weights,
                                           transfer=bank.transfer(null.weights))
                    if seed == SEEDS[0] and condition == "slow":
                        saved = output / "reassessment-state.json"
                        state = dict(model=asdict(base), values=values, multipliers=MULTIPLIERS,
                                     horizon=HORIZON, grid=GRID, bins=BINS, posterior=agent.snapshot())
                        saved.write_text(json.dumps(state, indent=2)+"\n", encoding="utf-8")
                        data = json.loads(saved.read_bytes())
                        restored = Filter(Forecast(**data["model"]), **data["posterior"])
                        if restored.rate != agent.rate or restored.belief != agent.belief:
                            raise AssertionError("Posterior changed after reload")
            rows.append(row)
    summary = {}
    for c in CONDITIONS:
        summary[c] = {k: aggregate(rows, c, k) for k in ("adaptive", "fixed", "shuffled")}
        summary[c]["wins"] = sum(r["adaptive"]["distance"] < r["fixed"]["distance"]
                                 for r in rows if r["condition"] == c)
        print(c, summary[c])
    result = dict(source_sha256=digest(path), state_sha256=digest(saved), model=asdict(base),
                  multipliers=MULTIPLIERS, prior=PRIOR, values=values, horizon=HORIZON,
                  grid=GRID, bins=BINS, transfer_window=WINDOW, conditions=CONDITIONS,
                  length=LENGTH, summary=summary, runs=rows)
    file = output / "reassessment.json"
    file.write_text(json.dumps(result, indent=None if full else 2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "future-probe.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    experiment(args.source, args.output, args.full)
