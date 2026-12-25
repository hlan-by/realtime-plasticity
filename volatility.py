"""Online competition between two time scales of memory for supply recovery."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from changing_rate import RENEWAL
from online_reliability import PERIOD, RESERVE, PumpRobot, cycle, digest, memory
from reassessment import Decisions, Forecast, MULTIPLIERS, PRIOR, ROOT


LONG, SHORT = 1/2048, 1/32
START = (RENEWAL-LONG)/(SHORT-LONG)
SEEDS = tuple(range(1601, 1633))
HALF = 4096
REGIMES = {"stable": (LONG, LONG), "variable": (SHORT, SHORT),
           "speed_up": (LONG, SHORT), "slow_down": (SHORT, LONG)}
ARMS = ("learned", "previous", "frozen")
CHECKS = ("short", "rate", "belief", "margin", "paid", "receipt", "distance", "recovered")


class Memory:
    """One or more parallel filters over recovery rate and binary supply state."""
    def __init__(self, base, n=1, hazards=(LONG, SHORT)):
        self.base = base
        self.rates = np.array(MULTIPLIERS)*base.switch
        self.h = np.array(hazards)[:, None, None]
        self.good = np.tile(PRIOR, (len(hazards), n, 1))
        self.bad = np.zeros_like(self.good)
        self.short = np.full(n, START)
        self.count = np.zeros(n, dtype=np.int64)

    def estimates(self):
        b = self.bad.sum(axis=2)
        q = (self.bad+self.good) @ self.rates
        if len(self.h) == 1:
            return b[0], q[0]
        return b[0]+self.short*(b[1]-b[0]), q[0]+self.short*(q[1]-q[0])

    def observe(self, bits, learn=True):
        """One deadline per chosen inspection. -1 denotes no access to the supply."""
        bits = np.asarray(bits)
        if bits.shape != self.short.shape or not np.isin(bits, [-1, 0, 1]).all():
            raise ValueError("Expected one deadline or missing value per stream")
        paid = bits >= 0
        for mass, p in ((self.good, self.base.good), (self.bad, self.base.bad)):
            mass *= np.where(paid, np.where(bits == 1, p, 1-p), 1.)[None, :, None]
        likelihood = (self.good+self.bad).sum(axis=2)
        if learn and len(self.h) == 2:
            numerator = self.short*likelihood[1]
            posterior = numerator/(numerator+(1-self.short)*likelihood[0])
            self.count += paid
            # Keep both predictors available. Share decreases with observed sample count.
            self.short = np.where(paid, posterior+(START-posterior)/(1+self.count), self.short)
        good = self.good/likelihood[:, :, None]
        bad = self.bad/likelihood[:, :, None]
        after = good*self.base.switch+bad*(1-self.rates)
        before = good*(1-self.base.switch)+bad*self.rates
        self.good, self.bad = [x*(1-self.h)+self.h*x.sum(axis=2, keepdims=True)*PRIOR
                               for x in (before, after)]

    def snapshot(self, i):
        return dict(good=self.good[:, i].tolist(), bad=self.bad[:, i].tolist(),
                    short=float(self.short[i]), count=int(self.count[i]))

    @classmethod
    def restore(cls, base, state):
        result = cls(base)
        result.good[:, 0], result.bad[:, 0] = state["good"], state["bad"]
        result.short[0], result.count[0] = state["short"], state["count"]
        if (not np.allclose((result.good+result.bad).sum(axis=2), 1)
                or np.min(result.good) < 0 or np.min(result.bad) < 0
                or not 0 <= result.short[0] <= 1 or result.count[0] < 0):
            raise ValueError("Invalid memory")
        return result


class BatchPlan:
    """Vectorised interpolation of the existing 24-cycle controller."""
    def __init__(self, bank):
        self.base = bank.base
        self.values = bank.plans[0].values
        self.table = np.array([p.future for p in bank.plans])
        self.maximum = bank.maximum

    def margin(self, belief, rate):
        p = self.base.risk(belief)
        v, u = self.values
        now = (1-p)*v["higher"]+p*u["higher"]-v["wait"]
        bins, grid = (x-1 for x in self.table.shape)
        x = np.clip(rate/self.maximum*bins, 0, bins)
        i = np.minimum(x.astype(int), bins-1)

        def score(k):
            def future(b):
                y = (self.base.switch+(1-self.base.switch-self.maximum*k/bins)*b)*grid
                j = np.minimum(y.astype(int), grid-1)
                a = self.table[k, j]
                return a+(y-j)*(self.table[k, j+1]-a)
            return (now + p*future(belief*self.base.bad/p)
                    + (1-p)*future(belief*(1-self.base.bad)/(1-p))-future(belief))
        return score(i)*(1-(x-i))+score(i+1)*(x-i)


def transfer(plan, weights):
    """Same certainly poor state and zero current recovery rate under both memories."""
    agent = Memory(plan.base, len(weights))
    agent.good.fill(0)
    agent.bad[:, :, 0] = 1
    agent.short[:] = weights
    waits = np.full(len(weights), 512)
    for t in range(512):
        take = plan.margin(*agent.estimates()) > 0
        waits[take & (waits == 512)] = t
        if (waits < 512).all():
            break
        agent.observe(np.full(len(weights), -1))
    return waits


def body_table(m):
    """Enumerate the previous robot's exact, settled cycle for every fixture and action."""
    table = np.empty((8, 2, 2, 2, 3, 2))
    robot = PumpRobot({}, tank=48, energy=RESERVE)
    for tick, (j, swap, fallback, flip, action) in enumerate(np.ndindex(table.shape[:-1])):
        f = m["fixtures"][j].copy()
        f.update(lines=f["pair"][::-1] if swap else f["pair"], fallback=fallback, flip=bool(flip))
        result = cycle(robot, PERIOD*tick, m, f, "higher" if action else "wait", int(action == 2))
        if result["missed"] != (action == 2):
            raise AssertionError("Deadline mismatch")
        table[j, swap, fallback, flip, action] = -result["value"], result["recovered"]
    return table


def environment(seed, regimes, n=HALF):
    """Use matched draws. A redraw can select the same rate again."""
    rng = np.random.default_rng(seed+880000)
    initial = rng.choice(4, p=PRIOR)
    rates = np.array([0., .005, .02, .08])
    draw = rng.choice(4, size=2*n, p=PRIOR)
    change, transition, timing = rng.random((3, 2*n))
    fixtures = (rng.integers(8, size=2*n), rng.integers(2, size=2*n),
                rng.integers(2, size=2*n), (rng.random(2*n) < .15).astype(int))
    poor, index = False, initial
    late = np.zeros(2*n, dtype=np.int8)
    for t in range(2*n):
        late[t] = timing[t] < (.65 if poor else .05)
        if transition[t] < (rates[index] if poor else .02):
            poor = not poor
        if change[t] < regimes[t//n]:
            index = draw[t]
    return late, fixtures


def fixtures_and_outcomes(report):
    delays, outcomes = [], []
    for seed, source in zip(SEEDS, report["runs"], strict=True):
        table = body_table(memory(source["memory"]))
        for regime in REGIMES.values():
            late, indices = environment(seed, regime)
            delays.append(late)
            outcomes.append(table[indices])
    return np.stack(delays, axis=1), np.stack(outcomes, axis=1)


def simulate(plan, delays, outcomes):
    size, n = delays.shape
    agents = [Memory(plan.base, n), Memory(plan.base, n, [RENEWAL]), Memory(plan.base, n)]
    logs = {k: np.empty((size, n, len(agents)), dtype=np.int8 if k in
                        ("paid", "receipt", "recovered") else float) for k in CHECKS}
    index = np.arange(n)[:, None]
    for t in range(size):
        b, q = (np.stack(group, axis=1) for group in zip(*(a.estimates() for a in agents)))
        margin = plan.margin(b, q)
        paid = margin > 0
        bits = np.where(paid, delays[t, :, None], -1)
        result = outcomes[t, index, bits+1]
        weights = np.stack([a.short for a in agents], axis=1)
        for k, x in zip(CHECKS, (weights, q, b, margin, paid, bits, result[:, :, 0], result[:, :, 1]),
                        strict=True):
            logs[k][t] = x
        for i, a in enumerate(agents):
            a.observe(bits[:, i], learn=i == 0)
    return logs, agents[0]


def shuffled(base, receipts):
    """Offline replay on actual probe slots, preserving each half's deadline counts."""
    records = receipts.copy()
    rng = np.random.default_rng(890001)
    for block in np.split(records, 2):
        for stream in block.T:
            slots = stream >= 0
            stream[slots] = rng.permutation(stream[slots])
    agent = Memory(base, records.shape[1])
    history = []
    for row in records:
        history.append(agent.short)
        agent.observe(row)
    return np.stack(history), agent.short


def summarize(logs, null, transfer_wait, control_wait):
    rows = []
    for i, seed in enumerate(SEEDS):
        for j, condition in enumerate(REGIMES):
            k = i*len(REGIMES)+j
            row = dict(seed=seed, condition=condition, transfer=int(transfer_wait[k]),
                       shuffled_transfer=int(control_wait[k]), halves=[])
            for half in range(2):
                block = slice(HALF*half, HALF*(half+1))
                end = slice(HALF*(half+1)-1024, HALF*(half+1))
                record = dict(short=float(logs["short"][end, k, 0].mean()),
                              shuffled=float(null[end, k].mean()))
                for a, mode in enumerate(ARMS):
                    record[mode] = dict(distance=float(logs["distance"][block, k, a].mean()),
                                        probes=int(logs["paid"][block, k, a].sum()),
                                        recoveries=int(logs["recovered"][block, k, a].sum()))
                row["halves"].append(record)
            rows.append(row)
    summary = {}
    for c in REGIMES:
        group = [r for r in rows if r["condition"] == c]
        result = {k: mean(r[k] for r in group) for k in ("transfer", "shuffled_transfer")}
        for key in ("short", "shuffled"):
            result[key] = [mean(r["halves"][h][key] for r in group) for h in range(2)]
        result["increased"] = sum(r["halves"][1]["short"] > r["halves"][0]["short"] for r in group)
        for arm in ARMS:
            result[arm] = dict(distance=mean(h[arm]["distance"] for r in group for h in r["halves"]),
                               probes=sum(h[arm]["probes"] for r in group for h in r["halves"]),
                               recoveries=sum(h[arm]["recoveries"] for r in group for h in r["halves"]))
        for mode in ARMS[1:]:
            result["wins_"+mode] = sum(sum(h["learned"]["distance"]-h[mode]["distance"]
                                          for h in r["halves"]) < 0 for r in group)
        summary[c] = result
    return rows, summary


def experiment(output, full):
    output.mkdir(parents=True, exist_ok=False)
    state, source = ROOT / "reassessment-state.json", ROOT / "future-probe.json"
    data = json.loads(state.read_bytes())
    base = Forecast(**data["model"])
    plan = BatchPlan(Decisions(base, data["values"]))
    delays, outcomes = fixtures_and_outcomes(json.loads(source.read_bytes()))
    logs, agent = simulate(plan, delays, outcomes)
    null, null_end = shuffled(base, logs["receipt"][:, :, 0])
    waits = transfer(plan, np.concatenate([agent.short, null_end, [START, 0., 1.]]))
    rows, summary = summarize(logs, null, *np.split(waits[:-3], 2))
    saved = output / "volatility-state.json"
    i = list(REGIMES).index("speed_up")
    checkpoint = dict(seed=SEEDS[0], condition="speed_up", model=data["model"], values=data["values"],
                      long=LONG, short=SHORT, memory=agent.snapshot(i))
    saved.write_text(json.dumps(checkpoint, indent=2)+"\n", encoding="utf-8")
    restored = Memory.restore(base, json.loads(saved.read_bytes())["memory"])
    for a, b in zip(restored.estimates(), agent.estimates()):
        if not np.isclose(a[0], b[i], rtol=0, atol=1e-14):
            raise AssertionError("Reload mismatch")
    report = dict(source_sha256=digest(source), calibration_sha256=digest(state),
                  state_sha256=digest(saved), long=LONG, short=SHORT, initial=START,
                  half=HALF, regimes=REGIMES, transfer_baselines=waits[-3:].tolist(),
                  summary=summary, runs=rows)
    (output / "volatility.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                             encoding="utf-8")
    if full:
        np.savez_compressed(output / "cycles.npz", **logs, shuffled=null)
    print(summary, waits[-3:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    experiment(args.output, args.full)
