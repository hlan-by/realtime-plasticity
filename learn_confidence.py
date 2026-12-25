"""Test whether the agent's preference predicts a subsequent pair of personal costs."""
import argparse
import json

import numpy as np

from confidence import (ROOT, REGIMES, WINDOW, Path, BatchPlan, Decisions, Forecast, bin_index,
                        body_table, cost, digest, memory, run, setup, summarize)


TRAIN = tuple(range(2501, 2629))
TEST = tuple(range(2701, 2733))
TRANSFER = tuple(range(2801, 2833))
ARMS = ("adaptive", "sparse", "calibrated", "shuffled", "previous")


def trials(log):
    """Score only recommendations logged before either observation of the next pair."""
    rows = log["decisions"]
    t, j = rows[:, :2].astype(int).T
    cell = log["start"][t, j]
    chosen = log["chosen"][t, j]
    totals = cost(sum(log["drives"][t+i, j] for i in range(WINDOW)))
    order = np.lexsort((t, cell, j))
    i, k = order[:-1], order[1:]
    same = (j[i] == j[k]) & (cell[i] == cell[k]) & (rows[i, 4] == rows[k, 4])
    i, k = i[same], k[same]
    if np.any((chosen[i] == chosen[k]) | (t[i]+WINDOW > t[k])):
        raise AssertionError("Overlapping or repeated actions")
    better = (totals[k]-totals[i])*np.where((rows[i, 3] > 0) == chosen[i], 1, -1)
    target = np.where(np.abs(better) < 1e-9, .5, (better > 0).astype(float))
    group = bin_index(rows[i, 4].astype(int), rows[i, 5])
    return np.column_stack((j[i], cell[i], t[i], t[k], group, target))


def fit(records, shuffle=False):
    """Smoothed empirical success by support and conflict. Shuffle within stream and cell."""
    labels = records[:, -1].copy()
    if shuffle:
        rng = np.random.default_rng(920003)
        keys = records[:, 0]*8+records[:, 1]
        edges = np.r_[0, np.flatnonzero(np.diff(keys))+1, len(keys)]
        for a, b in zip(edges, edges[1:]):
            rng.shuffle(labels[a:b])
    group = records[:, 4].astype(int)
    n = np.bincount(group, minlength=8)
    success = np.bincount(group, weights=labels, minlength=8)
    return dict(n=n.tolist(), success=success.tolist(), reliability=((success+1)/(n+2)).tolist())


def assess(records, probabilities):
    target = records[:, -1]
    estimates = probabilities[records[:, 4].astype(int)]
    return float(np.mean((estimates-target)**2))


def experiment(output, full):
    output.mkdir(parents=True, exist_ok=False)
    initial = json.loads((ROOT / "opportunity-extended-state.json").read_bytes())["ledger"]["means"]
    state = json.loads((ROOT / "reassessment-state.json").read_bytes())
    plan = BatchPlan(Decisions(Forecast(**state["model"]), state["values"]))
    records = json.loads((ROOT / "future-probe.json").read_bytes())
    tables = [body_table(memory(x["memory"])) for x in records["runs"]]
    batches = []
    for i, seeds in enumerate((TRAIN, TEST)):
        delays, outcomes = setup(seeds, tables*(len(seeds)//len(tables)))
        log, _, _ = run(plan, delays, outcomes, initial, ("calibration",), seed=920001+i)
        batches.append(trials(log))
        if full:
            np.savez_compressed(output / ("train.npz" if not i else "test.npz"), **log, pairs=batches[-1])
        del log, delays, outcomes
    train, test = batches
    learned = dict(calibrated=fit(train), shuffled=fit(train, True))
    saved = output / "confidence-calibration.json"
    saved.write_text(json.dumps(learned, indent=2)+"\n", encoding="utf-8")
    curves = {k: np.array(v["reliability"]) for k, v in json.loads(saved.read_bytes()).items()}
    error = {k: assess(test, p) for k, p in curves.items()}
    error["neutral"] = assess(test, np.full(8, .5))
    error["pooled"] = assess(test, np.full(8, (1+train[:, -1].sum())/(len(train)+2)))
    delays, outcomes = setup(TRANSFER, tables)
    log, _, _ = run(plan, delays, outcomes, initial, ARMS, seed=920004, curves=curves)
    summary = {k: summarize(log, len(ARMS), i) for i, k in enumerate(ARMS)}
    for row in summary.values():
        diff = np.array(summary["calibrated"]["streams"])-row["streams"]
        row["calibrated_wins"] = int((diff.reshape(len(TRANSFER), -1).mean(axis=1) < 0).sum())
    report = dict(train=TRAIN, test=TEST, transfer=TRANSFER, regimes=list(REGIMES),
                  state_sha256=digest(saved), test_counts=fit(test), squared_error=error, summary=summary)
    (output / "confidence-transfer.json").write_text(json.dumps(report, indent=2, allow_nan=False)
                                                     +"\n", encoding="utf-8")
    if full:
        np.savez_compressed(output / "transfer.npz", **log)
    print(learned, report["test_counts"], error, flush=True)
    print({k: {x: y for x, y in v.items() if x != "streams"} for k, v in summary.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    experiment(args.output, args.full)
