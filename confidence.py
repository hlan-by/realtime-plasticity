"""Let sparse or conflicting personal evidence make a robot try the other memory."""
import argparse
import json
from pathlib import Path

import numpy as np

from opportunity import (CELLS, HALF, REGIMES, ROOT, WINDOW, BatchPlan, Decisions, Forecast,
                         Memory, body_table, context, cost, digest, evaluate_alternative,
                         memory, recommend, setup)
from personal_opportunity import EXPLORE, PRIOR_COUNT, PersonalLedger


SEEDS = tuple(range(2401, 2433))
LIMIT = 48
SCALE = 2.
MODES = ("adaptive", "sparse", "previous", "greedy", "limited")


def readiness(pairs, short_wins):
    """Probability of overriding the current preference, not a calibrated error probability."""
    pairs, short_wins = np.broadcast_arrays(pairs, short_wins)
    if np.any((pairs < 0) | (short_wins < 0) | (short_wins > pairs)):
        raise ValueError("Invalid pair counts")
    share = short_wins/np.maximum(pairs, 1)
    conflict = np.where(pairs >= 2, 4*share*(1-share), 0.)
    sparse = SCALE/(SCALE+pairs)
    return sparse/2, conflict, (sparse+(1-sparse)*conflict*np.sqrt(sparse))/2


class Evidence(PersonalLedger):
    """Match the kth completed long-memory outcome to the kth short one in that cell."""
    def __init__(self, initial, n, capacity):
        super().__init__(initial, n)
        self.values = np.zeros((n, CELLS, 2, capacity))
        self.wins = np.zeros((n, CELLS))

    def status(self, rows, cells):
        n = self.count[rows, cells].min(axis=1)-PRIOR_COUNT
        sparse, conflict, chance = readiness(n, self.wins[rows, cells])
        return self.difference(rows, cells), n, sparse, conflict, chance

    def settle(self, rows, cells, choices, observed):
        k = self.count[rows, cells, choices]-PRIOR_COUNT
        self.values[rows, cells, choices, k] = cost(observed)
        paired = k < self.count[rows, cells, 1-choices]-PRIOR_COUNT
        delta = self.values[rows, cells, 0, k]-self.values[rows, cells, 1, k]
        self.wins[rows, cells] += np.where(paired & (np.abs(delta) > 1e-9),
                                           delta > 0, .5*paired)
        super().settle(rows, cells, choices, observed)

    def snapshot(self, row):
        histories = [[self.values[row, c, a, :self.count[row, c, a]-PRIOR_COUNT].tolist()
                      for a in range(2)] for c in range(CELLS)]
        return dict(means=self.means[row].tolist(), costs=histories, wins=self.wins[row].tolist())

    @classmethod
    def restore(cls, saved, capacity):
        agent = cls(saved["means"], 1, capacity)
        agent.wins[0] = saved["wins"]
        for c, histories in enumerate(saved["costs"]):
            for a, costs in enumerate(histories):
                agent.count[0, c, a] += len(costs)
                agent.values[0, c, a, :len(costs)] = costs
        return agent


def bin_index(count, conflict):
    """0 pairs, 1, 2–3, 4–7, 8 or more. Split the last three by disagreement."""
    return np.where(count < 2, count, 2+2*(count >= 4)+2*(count >= 8)+(conflict > 0))


def run(plan, delays, outcomes, initial, modes=MODES, schedule=None, seed=910001, curves=None):
    """Each column receives only its own receipts and its own completed costs."""
    size, n = delays.shape
    p = len(modes)
    m = n*p
    ii = np.arange(m)
    stream, mode = ii//p, np.array(modes)[ii % p]
    agent = Memory(plan.base, m)
    ledger = Evidence(initial, m, size//WINDOW+1)
    rng = np.random.default_rng(seed)
    idle, left, active, ordinal = np.zeros((4, m), dtype=int)
    log = dict(start=np.full((size, m), -1, dtype=np.int8),
               chosen=np.full((size, m), -1, dtype=np.int8),
               receipt=np.empty((size, m), dtype=np.int8),
               drives=np.empty((size, m, 2)))
    decisions, snapshots = [], []
    for t in range(size):
        votes = recommend(agent, plan)
        loc = np.flatnonzero((left == 0) & (votes[0] != votes[1]) & (t+WINDOW <= size))
        draw = rng.random(n)
        if len(loc):
            cells = context(votes, idle)[loc]
            gap, count, sparse, conflict, chance = ledger.status(loc, cells)
            which = mode[loc]
            chance = np.where(which == "sparse", sparse, chance)
            chance = np.where(which == "previous", EXPLORE/2, chance)
            chance = np.where(which == "greedy", 0., chance)
            chance = np.where((which == "limited") & (ordinal[loc] >= LIMIT), 0., chance)
            if curves is not None:
                bins = bin_index(count, conflict)
                for name, probabilities in curves.items():
                    chance = np.where(which == name, np.minimum(.5, 1-probabilities[bins]), chance)
            # Calibration pairs use both memories on successive visits in the same context.
            # The first choice is random, the second is whichever memory was used less.
            if "calibration" in modes:
                seen = ledger.count[loc, cells]
                chance = np.where(which == "calibration",
                                  np.where(seen[:, 0] == seen[:, 1], .5,
                                           (gap > 0) != (seen[:, 0] > seen[:, 1])), chance)
            if schedule is not None:
                chance = np.where(ordinal[loc] < LIMIT,
                                  schedule[stream[loc], np.minimum(LIMIT-1, ordinal[loc])], 0.)
            override = draw[stream[loc]] < chance
            active[loc] = (gap > 0) ^ override
            left[loc] = WINDOW
            log["start"][t, loc] = cells
            log["chosen"][t, loc] = active[loc]
            decisions.append(np.column_stack((np.full(len(loc), t), loc, ordinal[loc], gap,
                                              count, conflict, chance, override)))
            ordinal[loc] += 1
            keep = loc[which == "adaptive"]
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
        finished = np.flatnonzero(left == 1)
        if len(finished):
            first = t+1-WINDOW
            ledger.settle(finished, log["start"][first, finished], active[finished],
                          log["drives"][first:t+1, finished].sum(axis=0))
        left = np.maximum(0, left-1)
    log["decisions"] = np.concatenate(decisions) if decisions else np.empty((0, 8))
    return log, snapshots, ledger


def matched_schedule(log, n, n_regimes=len(REGIMES)):
    """Each stream gets the budget of a different seed, with uniformly shuffled positions."""
    rows = log["decisions"]
    rows = rows[(rows[:, 1] % len(MODES) == MODES.index("limited")) & (rows[:, 2] < LIMIT)]
    streams = rows[:, 1].astype(int)//len(MODES)
    if not np.all(np.bincount(streams, minlength=n) == LIMIT) or n <= n_regimes:
        raise ValueError("Need complete budgets and independent donor seeds")
    budgets = np.bincount(streams, weights=rows[:, 7], minlength=n).astype(int)
    rng = np.random.default_rng(910002)
    return np.stack([rng.permutation(np.arange(LIMIT) < b) for b in np.roll(budgets, n_regimes)])


def summarize(log, p, index):
    data = log["drives"][:, index::p]
    rows = log["decisions"]
    rows = rows[rows[:, 1] % p == index]
    loss = cost(data).mean(axis=0)
    return dict(n=int(data.shape[0]*data.shape[1]), decisions=len(rows), overrides=int(rows[:, 7].sum()),
                inspections=int((log["receipt"][:, index::p] >= 0).sum()),
                shutdowns=int(data[:, :, 1].sum()), distance=float(data[:, :, 0].mean()),
                loss=float(loss.mean()), streams=loss.tolist())


def diagnose(log, paired):
    rows = log["decisions"]
    rows = rows[rows[:, 1] % len(MODES) == 0]
    if not (np.array_equal(rows[:, 0], paired["tick"]) and
            np.array_equal(rows[:, 1]//len(MODES), paired["stream"])):
        raise AssertionError("Wrong decision alignment")
    preferred = (rows[:, 3] > 0).astype(int)
    costs = cost(paired["total"])
    ii = np.arange(len(rows))
    regret = costs[ii, preferred]-costs[ii, 1-preferred]
    groups = {}
    count, disagreement = rows[:, 4], rows[:, 5]
    for name, mask in (("unpaired", count == 0), ("one", count == 1),
                       ("consistent", (count >= 2) & (disagreement == 0)),
                       ("conflicting", (count >= 2) & (disagreement > 0)),
                       ("two_agree", (count == 2) & (disagreement == 0)),
                       ("two_split", (count == 2) & (disagreement == 1)),
                       ("all", count >= 0)):
        if not mask.any():
            continue
        groups[name] = dict(n=int(mask.sum()), probability=float(rows[mask, 6].mean()),
                            overrides=int(rows[mask, 7].sum()),
                            other_better=int((regret[mask] > 1e-9).sum()),
                            tie=int((np.abs(regret[mask]) <= 1e-9).sum()),
                            preferred_minus_other=float(regret[mask].mean()))
    return groups


def experiment(output, full):
    output.mkdir(parents=True, exist_ok=False)
    initial = ROOT / "opportunity-extended-state.json"
    values = json.loads(initial.read_bytes())["ledger"]["means"]
    state = json.loads((ROOT / "reassessment-state.json").read_bytes())
    plan = BatchPlan(Decisions(Forecast(**state["model"]), state["values"]))
    records = json.loads((ROOT / "future-probe.json").read_bytes())
    tables = [body_table(memory(x["memory"])) for x in records["runs"]]
    delays, outcomes = setup(SEEDS, tables)
    log, snapshots, ledger = run(plan, delays, outcomes, values)
    summary = {k: summarize(log, len(MODES), i) for i, k in enumerate(MODES)}
    paired = evaluate_alternative(plan, delays, outcomes, snapshots, log, len(MODES))
    diagnostic = diagnose(log, paired)
    schedule = matched_schedule(log, delays.shape[1])
    control, _, _ = run(plan, delays, outcomes, values, ("matched",), schedule)
    summary["matched"] = summarize(control, 1, 0)
    if summary["matched"]["overrides"] != summary["limited"]["overrides"]:
        raise AssertionError("Unequal exploration budgets")
    for mode, row in summary.items():
        reference = "limited" if mode == "matched" else "adaptive"
        differences = np.array(summary[reference]["streams"])-row["streams"]
        row["reference"] = reference
        row["reference_wins"] = int((differences.reshape(len(SEEDS), -1).mean(axis=1) < 0).sum())
    saved = output / "confidence-state.json"
    saved.write_text(json.dumps(ledger.snapshot(0), indent=2, allow_nan=False)+"\n", encoding="utf-8")
    restored = Evidence.restore(json.loads(saved.read_bytes()), 2*HALF//WINDOW+1)
    if ledger.snapshot(0) != restored.snapshot(0):
        raise AssertionError("Reload mismatch")
    result = dict(state_sha256=digest(saved), source_sha256=digest(initial), seeds=SEEDS,
                  regimes=list(REGIMES), scale=SCALE, limit=LIMIT, window=WINDOW,
                  summary=summary, diagnostic=diagnostic)
    (output / "confidence.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                            encoding="utf-8")
    if full:
        np.savez_compressed(output / "cycles.npz", **log)
        np.savez_compressed(output / "matched.npz", schedule=schedule, **control)
        np.savez_compressed(output / "paired.npz", **paired)
    print({k: {x: y for x, y in v.items() if x != "streams"} for k, v in summary.items()})
    print(diagnostic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    experiment(args.output, args.full)
