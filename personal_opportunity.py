"""Reprice memory choices at the end of each robot's own 24-cycle commitment."""
import argparse
import json
from pathlib import Path

import numpy as np

from opportunity import (ROOT, REGIMES, WINDOW, BatchPlan, Decisions, Forecast, Memory, body_table,
                         context, cost, digest, evaluate_alternative, memory, recommend, setup,
                         summarize)


SEEDS = tuple(range(2301, 2333))
NAMES = ("drive", "frozen_explore", "update_only", "frozen")
PRIOR_COUNT = 8
EXPLORE = .25


class PersonalLedger:
    def __init__(self, initial, n):
        self.means = np.tile(np.asarray(initial, dtype=float), (n, 1, 1, 1))
        self.count = np.full(self.means.shape[:-1], PRIOR_COUNT, dtype=int)

    def difference(self, indices, cells):
        values = cost(self.means[indices, cells])
        return values[:, 0]-values[:, 1]

    def settle(self, indices, cells, choices, observed):
        key = indices, cells, choices
        self.count[key] += 1
        self.means[key] += (observed-self.means[key])/self.count[key][:, None]


def run(plan, delays, outcomes, initial):
    size, n = delays.shape
    p = len(NAMES)
    m = n*p
    ii = np.arange(m)
    stream, mode = ii//p, ii % p
    agent = Memory(plan.base, m)
    ledger = PersonalLedger(initial, m)
    random = np.random.default_rng(900004)
    idle, left, active = np.zeros((3, m), dtype=int)
    log = dict(start=np.full((size, m), -1, dtype=np.int8),
               chosen=np.full((size, m), -1, dtype=np.int8),
               receipt=np.empty((size, m), dtype=np.int8),
               gap=np.zeros((size, m)), drives=np.empty((size, m, 2)))
    snapshots = []
    for t in range(size):
        votes = recommend(agent, plan)
        loc = np.flatnonzero((left == 0) & (votes[0] != votes[1]) & (t+WINDOW <= size))
        cell = context(votes, idle)[loc]
        gap = ledger.difference(loc, cell)
        # Shared random draws at matched calendar times. Each stream has its own ledger.
        draw = random.random(n)[stream[loc]]
        exploratory = (mode[loc] < 2) & (draw < EXPLORE)
        active[loc] = np.where(exploratory, draw < EXPLORE/2, gap > 0)
        left[loc] = WINDOW
        log["start"][t, loc] = cell
        log["chosen"][t, loc] = active[loc]
        log["gap"][t, loc] = gap
        keep = loc[mode[loc] == 0]
        if len(keep):
            snapshots.append((np.full(len(keep), t), stream[keep], log["start"][t, keep],
                              active[keep], agent.good[:, keep].copy(), agent.bad[:, keep].copy()))
        paid = np.where(left > 0, votes[active, ii], votes[2])
        bits = np.where(paid, delays[t, stream], -1)
        result = outcomes[t, stream, bits+1]
        log["receipt"][t] = bits
        log["drives"][t, :, 0] = result[:, 0]
        log["drives"][t, :, 1] = 1-result[:, 1]
        agent.observe(bits)
        idle = np.where(paid, 0, idle+1)
        finished = np.flatnonzero((left == 1) & (mode % 2 == 0))
        if len(finished):
            first = t+1-WINDOW
            ledger.settle(finished, log["start"][first, finished], active[finished],
                          log["drives"][first:t+1, finished].sum(axis=0))
        left = np.maximum(0, left-1)
    return log, snapshots, ledger


def audit(log, paired, initial):
    t, j, c = paired["tick"], paired["stream"], paired["context"]
    preferred = (log["gap"][t, j*len(NAMES)] > 0).astype(int)
    original = np.array(initial["choice"])[c]
    changed = preferred != original
    scores = cost(paired["total"])
    ii = np.arange(len(c))
    return dict(n=len(c), revised=int(changed.sum()),
                overrides=int((paired["choice"] != preferred).sum()),
                old=float(scores[ii, original].mean()), new=float(scores[ii, preferred].mean()),
                actual=float(scores[ii, paired["choice"]].mean()),
                switched_to_inspect=int((changed & (preferred == c//4)).sum()))


def experiment(path, output, full):
    output.mkdir(parents=True, exist_ok=False)
    initial = json.loads(path.read_bytes())["ledger"]
    data = json.loads((ROOT / "reassessment-state.json").read_bytes())
    plan = BatchPlan(Decisions(Forecast(**data["model"]), data["values"]))
    records = json.loads((ROOT / "future-probe.json").read_bytes())
    tables = [body_table(memory(x["memory"])) for x in records["runs"]]
    delays, outcomes = setup(SEEDS, tables)
    log, snapshots, ledger = run(plan, delays, outcomes, initial["means"])
    summary = summarize(log, NAMES)
    paired = evaluate_alternative(plan, delays, outcomes, snapshots, log, len(NAMES))
    check = audit(log, paired, initial)
    result = dict(state_sha256=digest(path), seeds=SEEDS, regimes=list(REGIMES),
                  window=WINDOW, prior_count=PRIOR_COUNT, explore=EXPLORE, paired=check,
                  summary=summary, first_robot=dict(count=ledger.count[0].tolist(),
                                                    means=ledger.means[0].tolist()))
    (output / "personal-opportunity.json").write_text(json.dumps(result, indent=2, allow_nan=False)
                                                       +"\n", encoding="utf-8")
    if full:
        np.savez_compressed(output / "online.npz", **log)
        np.savez_compressed(output / "paired.npz", **paired)
    print({k: {x: y for x, y in v.items() if x != "streams"} for k, v in summary.items()})
    print(check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=ROOT / "opportunity-extended-state.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    experiment(args.state, args.output, args.full)
