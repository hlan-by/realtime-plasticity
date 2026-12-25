"""Evaluate a provisional repair using its own service receipts before committing it."""
import argparse
import json
from pathlib import Path

import numpy as np

from attribution import (CAUSES, REPAIRS, ROOT, SERVICE, STEPS, TRAIN_REPEATS, collect,
                         compile_world, digest, draws, memory, observe)
from evidence import LIMIT, Planner, diagnose, likelihood, test_events


FUTURE = 48


def fit_receipts(log, model):
    """Estimate route-specific weak probabilities after each chosen repair."""
    n = len(log["repair"])
    counts = np.zeros((n, 6), dtype=np.int8)
    for act, bit in zip(log["actions"].T, log["weak"].T, strict=True):
        counts[np.arange(n), 2*act+bit] += 1
    _, first, index = np.unique(counts @ STEPS.ravel(), return_index=True, return_inverse=True)
    b, _ = likelihood(counts[first], np.array(model["prior"]), np.array(model["weak"]))
    rates = log["service"].reshape(n, -1, 3).mean(axis=1)
    estimates = []
    for action in range(3):
        use = log["repair"] == action
        coef = np.linalg.lstsq(b[index.ravel()[use]], rates[use], rcond=None)[0]
        estimates.append(np.clip(coef, 1e-6, 1-1e-6))
    return np.array(estimates)


def reconsider(model, emissions, log, observed):
    """The agent sees its own provisional decision and the receipts it produced."""
    selected = log["repair"]
    n = len(selected)
    counts = np.zeros((n, 6), dtype=np.int8)
    for act, bit in zip(log["route"].T, log["weak"].T, strict=True):
        use = np.flatnonzero(act >= 0)
        counts[use, 2*act[use]+bit[use]] += 1
    b, _ = likelihood(counts, np.array(model["prior"]), np.array(model["weak"]))
    if observed.shape != (n, SERVICE) or not np.isin(observed, (0, 1)).all():
        raise ValueError("Expected the complete provisional service history")
    # Keep the original entries intact. Each candidate is relative to that original.
    for i, weak in enumerate(observed.T):
        p = emissions[selected, :, i % 3]
        b *= np.where(weak[:, None], p, 1-p)
        b /= b.sum(axis=1, keepdims=True)
    risk = b @ model["service"]
    best = risk.argmin(axis=1)
    return dict(immediate=selected.copy(), confirm=np.where(selected == best, selected, 0),
                reconsider=best, restore=np.zeros(n, dtype=int)), b


def assess(chosen, truth, future, costs):
    n = len(chosen)
    matrix = np.bincount(3*truth+chosen, minlength=9).reshape(3, 3)
    outcomes = future[chosen, np.arange(n)]
    loss = costs[outcomes].sum(axis=1)
    return dict(n=n, correct=int(np.trace(matrix)), confusion=matrix.tolist(),
                unnecessary=int(matrix[0, 1:].sum()), missed=int(matrix[1:, 0].sum()),
                wrong_edit=int(matrix[1, 2]+matrix[2, 1]), shutdowns=int(outcomes.sum()),
                future_cost=float(loss.mean()), banks=loss.reshape(32, -1).mean(axis=1).tolist())


def evaluate(world, events, model, emissions, planner, seed):
    log = diagnose(world, events, planner)
    current = log["repair"]
    observed = np.stack([observe(world, events, 1+LIMIT+i, i % 3, current)
                         for i in range(SERVICE)], axis=1)
    actions, posterior = reconsider(model, emissions, log, observed)
    # Negative control preserves the provisional repair and whole service records.
    rng = np.random.default_rng(seed)
    shuffled = observed.copy()
    for a in range(3):
        mask = current == a
        shuffled[mask] = rng.permutation(observed[mask])
    null, _ = reconsider(model, emissions, log, shuffled)
    actions.update(shuffled_confirm=null["confirm"], shuffled_reconsider=null["reconsider"])
    # The evaluator generates later outcomes only after every commit decision is frozen.
    future = np.stack([np.stack([observe(world, events, 1+LIMIT+SERVICE+i, i % 3, a)
                                 for i in range(FUTURE)], axis=1) for a in range(3)])
    truth = events[1]
    result = {k: assess(v, truth, future, np.array(model["costs"])) for k, v in actions.items()}
    for row in result.values():
        row["wins_over_immediate"] = int(np.sum(np.array(row["banks"]) < result["immediate"]["banks"]))
    return result, dict(**log, observed=observed, posterior=posterior, truth=truth, **actions)


def experiment(path, output, full):
    output.mkdir(parents=True, exist_ok=False)
    model = json.loads(path.read_bytes())
    records = json.loads((ROOT / "future-probe.json").read_bytes())
    training = compile_world([memory(x) for x in records["calibration"]])
    log = collect(training, draws(training, TRAIN_REPEATS, 930001), 930002)
    emissions = fit_receipts(log, model)
    world = compile_world([memory(x["memory"]) for x in records["runs"]])
    planner = Planner(model, SERVICE)
    report = dict(state_sha256=digest(path), emissions=emissions.tolist(), causes=CAUSES,
                  repairs=REPAIRS, provisional=SERVICE, future=FUTURE, runs={})
    for error in (.15, .30):
        events = test_events(world, 950011, error)
        scores, traces = evaluate(world, events, model, emissions, planner, 950012)
        report["runs"][str(error)] = scores
        print(error, [(k, r["unnecessary"], r["missed"], r["wrong_edit"], r["correct"],
                       round(r["future_cost"], 2)) for k, r in scores.items()])
        if full:
            np.savez_compressed(output / f"service-{error}.npz", **traces)
    (output / "consolidation.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=ROOT / "evidence-state.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    experiment(args.state, args.output, args.full)
