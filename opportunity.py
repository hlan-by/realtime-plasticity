"""Learn which memory to trust from observed energy deficits and shutdowns."""
import argparse
import json
from pathlib import Path

import numpy as np

from volatility import (REGIMES, ROOT, BatchPlan, Decisions, Forecast, Memory, body_table,
                        digest, environment, memory)


WINDOW = 24
HALF = 2048
SAFETY = 6.
TRAIN = tuple(range(1701, 1733))
TEST = tuple(range(1801, 1833))
POLICIES = ("drive", "immediate", "shuffled", "forecast", "long", "short", "previous")
# Context bits: short says inspect, the previous blended planner says inspect,
# at least one planning horizon has elapsed without inspection.
CELLS = 8
MIN_COUNT = 20


def setup(seeds, tables):
    delays, outcomes = [], []
    for seed, table in zip(seeds, tables, strict=True):
        for regime in REGIMES.values():
            late, indices = environment(seed, regime, HALF)
            delays.append(late)
            outcomes.append(table[indices])
    return np.stack(delays, axis=1), np.stack(outcomes, axis=1)


def recommend(agent, plan):
    b = agent.bad.sum(axis=2)
    q = (agent.good+agent.bad) @ agent.rates
    blended_b, blended_q = agent.estimates()
    return plan.margin(np.vstack((b, blended_b)), np.vstack((q, blended_q))) > 0


def context(votes, idle):
    return 4*votes[1].astype(int)+2*votes[2]+(idle >= WINDOW)


def cost(records, penalty=SAFETY):
    return records[..., 0]+penalty*records[..., 1]


class Ledger:
    """Running totals keyed by the pre-choice context and the memory actually followed."""
    def __init__(self):
        self.n = np.zeros((CELLS, 2), dtype=int)
        self.total = np.zeros((CELLS, 2, 2))

    def add(self, cells, choices, records):
        np.add.at(self.n, (cells, choices), 1)
        np.add.at(self.total, (cells, choices), records)

    def estimate(self, penalty=SAFETY):
        means = self.total/np.maximum(self.n[:, :, None], 1)
        # Positive difference favours the short memory.
        gap = cost(means[:, 0], penalty)-cost(means[:, 1], penalty)
        fallback = np.array([int((i >> 2) == ((i >> 1) & 1)) for i in range(CELLS)])
        use = (self.n.min(axis=1) >= MIN_COUNT) & (gap != 0)
        return dict(n=self.n.tolist(), means=means.tolist(), gap=gap.tolist(),
                    supported=use.tolist(), choice=np.where(use, gap > 0, fallback).tolist())


def replay_fit(cells, choices, records, shuffle=False):
    """Shuffle whole paired drive outcomes only within completed context groups."""
    if shuffle:
        rng = np.random.default_rng(900002)
        records = records.copy()
        for c in range(CELLS):
            group = cells == c
            records[group] = rng.permutation(records[group])
    ledger = Ledger()
    ledger.add(cells, choices, records)
    return ledger


def simulate(plan, delays, outcomes, rules=None):
    """Run independent controllers. No unchosen outcome goes into the ledger or filter."""
    train = rules is None
    names = ("random",) if train else tuple(rules)
    size, n = delays.shape
    p = len(names)
    agent = Memory(plan.base, n*p)
    rng = np.random.default_rng(900001)
    idle = np.zeros(n*p, dtype=int)
    remaining = np.zeros_like(idle)
    active = np.zeros_like(idle)
    arm = np.tile(np.arange(p), n)
    stream = np.repeat(np.arange(n), p)
    ledger = Ledger()
    if not train:
        decisions = np.array([rules[k]["choice"] for k in names], dtype=int)
    log = dict(start=np.full((size, n*p), -1, dtype=np.int8),
               chosen=np.full((size, n*p), -1, dtype=np.int8),
               receipt=np.empty((size, n*p), dtype=np.int8),
               drives=np.empty((size, n*p, 2)))
    snapshots = []
    for t in range(size):
        votes = recommend(agent, plan)
        eligible = (remaining == 0) & (votes[0] != votes[1]) & (t+WINDOW <= size)
        if not train:
            eligible &= arm != names.index("previous")
        cells = context(votes, idle)
        loc = np.flatnonzero(eligible)
        if train:
            active[loc] = rng.integers(2, size=len(loc))
        else:
            active[loc] = decisions[arm[loc], cells[loc]]
            # The evaluator gets a copy. It runs only after the actual paths have finished.
            keep = loc[arm[loc] == names.index("drive")]
            if len(keep):
                snapshots.append((np.full(len(keep), t), stream[keep], cells[keep], active[keep],
                                  agent.good[:, keep].copy(), agent.bad[:, keep].copy()))
        log["start"][t, loc] = cells[loc]
        log["chosen"][t, loc] = active[loc]
        remaining[loc] = WINDOW
        paid = np.where(remaining > 0, votes[active, np.arange(n*p)], votes[2])
        bits = np.where(paid, delays[t, stream], -1)
        selected = outcomes[t, stream, bits+1]
        log["receipt"][t] = bits
        # All failed cycles at this operating point shut down (checked against the robot).
        log["drives"][t, :, 0] = selected[:, 0]
        log["drives"][t, :, 1] = 1-selected[:, 1]
        agent.observe(bits)
        idle = np.where(paid, 0, idle+1)
        if train:
            finished = np.flatnonzero(remaining == 1)
            if len(finished):
                begin = t+1-WINDOW
                ledger.add(log["start"][begin, finished], log["chosen"][begin, finished],
                           log["drives"][begin:t+1, finished].sum(axis=0))
        remaining = np.maximum(0, remaining-1)
    return log, ledger, snapshots


def training_rules(log, ledger):
    t, j = np.nonzero(log["start"] >= 0)
    cells, choices = log["start"][t, j], log["chosen"][t, j]
    now = log["drives"][t, j]
    windows = sum(log["drives"][t+i, j] for i in range(WINDOW))
    replay = replay_fit(cells, choices, windows)
    if not np.allclose(replay.total, ledger.total) or not np.array_equal(replay.n, ledger.n):
        raise AssertionError("Credit assigned to a different decision")
    return dict(drive=ledger.estimate(), immediate=replay_fit(cells, choices, now).estimate(),
                shuffled=replay_fit(cells, choices, windows, True).estimate(),
                forecast=dict(choice=[int((i >> 2) == ((i >> 1) & 1)) for i in range(CELLS)]),
                long=dict(choice=[0]*CELLS), short=dict(choice=[1]*CELLS),
                previous=dict(choice=[0]*CELLS))


def evaluate_alternative(plan, delays, outcomes, snapshots, log, stride=len(POLICIES)):
    """Post hoc paired rollouts of both commitments at the learner's own decision points."""
    t, j, cells, selected = [np.concatenate([s[i] for s in snapshots]) for i in range(4)]
    n = len(t)
    agent = Memory(plan.base, n)
    agent.good = np.concatenate([s[4] for s in snapshots], axis=1)
    agent.bad = np.concatenate([s[5] for s in snapshots], axis=1)
    # Each predictor follows its own receipts on the corresponding branch.
    total = np.zeros((n, 2, 2))
    factual = np.zeros((n, 2))
    for k in range(WINDOW):
        b = agent.bad.sum(axis=2)
        q = (agent.good+agent.bad) @ agent.rates
        paid = plan.margin(b, q) > 0
        bits = np.where(paid, delays[t+k, j], -1)
        result = outcomes[t+k, j, bits+1]
        total[:, :, 0] += result[:, :, 0].T
        total[:, :, 1] += 1-result[:, :, 1].T
        factual += log["drives"][t+k, j*stride]
        if k == 0:
            first = total.copy()
        for idx in (0, 1):
            branch = Memory(plan.base, n, [agent.h[idx, 0, 0]])
            branch.good, branch.bad = agent.good[idx:idx+1], agent.bad[idx:idx+1]
            branch.observe(bits[idx], learn=False)
            agent.good[idx], agent.bad[idx] = branch.good[0], branch.bad[0]
    if not np.allclose(factual, total[np.arange(n), selected], rtol=0, atol=1e-10):
        raise AssertionError("Factual branch changed during replay")
    return dict(tick=t, stream=j, context=cells, choice=selected, first=first, total=total)


def paired_summary(paired, rules):
    rows = []
    cells = paired["context"]
    for c in range(CELLS):
        subset = cells == c
        if not subset.any():
            continue
        inspect = c >> 2
        item = dict(cell=c, n=int(subset.sum()), inspect=inspect)
        for key in ("first", "total"):
            means = paired[key][subset].mean(axis=0)
            item[key] = dict(means=means.tolist(),
                             wait_minus_inspect=float(cost(means[1-inspect])-cost(means[inspect])))
        rows.append(item)
    by_policy = {}
    for mode in rules:
        if mode == "previous":
            continue
        idx = np.array(rules[mode]["choice"])[cells]
        selected = paired["total"][np.arange(len(cells)), idx]
        by_policy[mode] = float(cost(selected).mean())
    return dict(cells=rows, mean_cost=by_policy)


def summarize(log, names):
    n = len(TEST)*len(REGIMES)
    result = {}
    for i, name in enumerate(names):
        x = log["drives"][:, i::len(names)]
        costs = cost(x).mean(axis=0)
        result[name] = dict(distance=float(x[:, :, 0].mean()), shutdowns=int(x[:, :, 1].sum()),
                            probes=int((log["receipt"][:, i::len(names)] >= 0).sum()),
                            windows=int((log["start"][:, i::len(names)] >= 0).sum()),
                            loss=float(costs.mean()), streams=costs.tolist())
    for name in names:
        diff = np.array(result["drive"]["streams"])-result[name]["streams"]
        result[name]["drive_wins"] = int((diff.reshape(n//len(REGIMES), -1).mean(axis=1) < 0).sum())
    return result


def shuffle_reference(train, paired, repeats=128):
    """Retrospective null distribution on identical held-out decision points."""
    t, j = np.nonzero(train["start"] >= 0)
    cells = train["start"][t, j]
    chosen = train["chosen"][t, j]
    records = sum(train["drives"][t+i, j] for i in range(WINDOW))
    ids = [np.flatnonzero(cells == c) for c in range(CELLS)]
    rng = np.random.default_rng(900003)
    scores = []
    for _ in range(repeats):
        shuffled = records.copy()
        for ii in ids:
            shuffled[ii] = records[rng.permutation(ii)]
        choices = replay_fit(cells, chosen, shuffled).estimate()["choice"]
        idx = np.array(choices)[paired["context"]]
        values = cost(paired["total"][np.arange(len(idx)), idx])
        scores.append(float(values.mean()))
    return scores


def experiment(output, full, extended=False):
    output.mkdir(parents=True, exist_ok=False)
    state, source = ROOT / "reassessment-state.json", ROOT / "future-probe.json"
    data = json.loads(state.read_bytes())
    plan = BatchPlan(Decisions(Forecast(**data["model"]), data["values"]))
    tables = [body_table(memory(x["memory"])) for x in json.loads(source.read_bytes())["runs"]]
    seeds = tuple(range(1901, 2157)) if extended else TRAIN
    test_seeds = tuple(range(2201, 2233)) if extended else TEST
    train, ledger, _ = simulate(plan, *setup(seeds, tables*(len(seeds)//len(tables))))
    rules = training_rules(train, ledger)
    if extended:
        rules["consumption"] = ledger.estimate(penalty=0.)
    stem = "opportunity-extended" if extended else "opportunity"
    saved = output / (stem+"-state.json")
    saved.write_text(json.dumps(dict(window=WINDOW, safety=SAFETY, minimum=MIN_COUNT,
                                     ledger=rules["drive"]), indent=2)+"\n", encoding="utf-8")
    rules["drive"] = json.loads(saved.read_bytes())["ledger"]
    delays, outcomes = setup(test_seeds, tables)
    test, _, snapshots = simulate(plan, delays, outcomes, rules)
    summary = summarize(test, tuple(rules))
    paired = evaluate_alternative(plan, delays, outcomes, snapshots, test, len(rules))
    comparison = paired_summary(paired, rules)
    if extended:
        comparison["shuffle_reference"] = shuffle_reference(train, paired)
    result = dict(source_sha256=digest(source), calibration_sha256=digest(state),
                  state_sha256=digest(saved), train=seeds, test=test_seeds, regimes=list(REGIMES),
                  window=WINDOW, safety=SAFETY, minimum=MIN_COUNT, cycles_per_arm=len(delays)*len(delays[0]),
                  rules=rules, summary=summary, paired=comparison)
    (output / (stem+".json")).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                              encoding="utf-8")
    if full:
        for name, log in (("training", train), ("testing", test), ("paired", paired)):
            np.savez_compressed(output / (name+".npz"), **log)
    print({k: {x: y for x, y in v.items() if x != "streams"} for k, v in summary.items()})
    print(comparison["mean_cost"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    experiment(args.output, args.full, args.extended)
