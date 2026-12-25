"""Learn when another diagnostic probe is worth more than a memory decision now."""
import argparse
import json
from pathlib import Path

import numpy as np

from attribution import (CAUSES, PROBES, REPAIRS, ROOT, ROUTES, STEPS,
                         TRAIN_REPEATS, body_cost, collect, compile_world, digest,
                         draws, memory, observe)


LIMIT = 8
HORIZONS = (12, 48, 96)
REPEATS = 32


def likelihood(counts, prior, weak):
    # Columns alternate strong, weak for each probe route.
    rates = np.stack((1-weak, weak), axis=-1).reshape(len(prior), -1)
    joint = np.exp(counts @ np.log(rates).T)*prior
    mass = joint.sum(axis=1)
    return joint/mass[:, None], mass


def fit_components(counts, frequency, seed):
    """Mixture of three unknown response patterns. No cause labels or repair outcomes."""
    rng = np.random.default_rng(seed)
    prior = np.full(3, 1/3)
    weak = rng.uniform(.1, .9, (3, 3))
    last = -np.inf
    for step in range(600):
        belief, mass = likelihood(counts, prior, weak)
        score = float(frequency @ np.log(mass))
        if abs(score-last) < 1e-7:
            break
        last = score
        weight = belief.T*frequency
        prior = weight.sum(axis=1)/frequency.sum()
        totals = (weight @ counts).reshape(3, 3, 2)
        weak = np.clip(totals[:, :, 1]/totals.sum(axis=2), 1e-6, 1-1e-6)
    return score, prior, weak


def fit(log, costs):
    n = len(log["repair"])
    observed = np.zeros((n, 6), dtype=np.int8)
    for act, bit in zip(log["actions"].T, log["weak"].T, strict=True):
        observed[np.arange(n), 2*act+bit] += 1
    code = observed @ STEPS.ravel()
    _, first, index, frequency = np.unique(code, return_index=True, return_inverse=True,
                                           return_counts=True)
    index = index.ravel()
    counts = observed[first]
    fits = [fit_components(counts, frequency, 940000+i) for i in range(5)]
    _, prior, weak = max(fits, key=lambda x: x[0])
    posterior, _ = likelihood(counts, prior, weak)
    service = costs[np.asarray(log["service"], dtype=int)].mean(axis=1)
    # Estimate cost for each component and chosen repair from randomized service trials.
    # Shuffle within the chosen repair for the control, retaining the probe observations.
    rng = np.random.default_rng(940010)
    model = dict(prior=prior.tolist(), weak=weak.tolist(), costs=costs.tolist(),
                 scores=[x[0] for x in fits])
    for key in ("service", "shuffled"):
        values = []
        for action in range(3):
            use = log["repair"] == action
            target = service[use]
            if key == "shuffled":
                target = rng.permutation(target)
            design = posterior[index[use]]
            coef = np.linalg.lstsq(design, target, rcond=None)[0]
            values.append(np.clip(coef, costs.min(), costs.max()))
        model[key] = np.stack(values, axis=1).tolist()
    return model


def lattice(limit):
    """Every count state appears once, including states not reached by the final policy."""
    levels = [np.zeros((1, 6), dtype=int)]
    offsets = []
    step = np.eye(6, dtype=int)
    for _ in range(limit):
        candidates = (levels[-1][:, None, :]+step).reshape(-1, 6)
        level, inverse = np.unique(candidates, axis=0, return_inverse=True)
        offsets.append(inverse.reshape(-1, 3, 2))
        levels.append(level)
    return levels, offsets


class Planner:
    def __init__(self, model, horizon, limit=LIMIT, service="service", forced=False):
        if horizon <= 0 or horizon % 3 or limit < 0:
            raise ValueError("Invalid service horizon or probe limit")
        prior, weak, costs = [np.array(model[k]) for k in ("prior", "weak", "costs")]
        self.limit = limit
        self.levels, self.next = lattice(limit)
        self.policy = [None]*(limit+1)
        self.q = [None]*(limit+1)
        self.belief = [None]*(limit+1)
        for t in range(limit, -1, -1):
            b, _ = likelihood(self.levels[t], prior, weak)
            self.belief[t] = b
            stop = horizon*(b @ model[service])
            if t == limit:
                table = stop
            else:
                p = b @ weak
                future = remaining[self.next[t]]+costs
                probe = (1-p)*future[:, :, 0]+p*future[:, :, 1]
                table = np.column_stack((stop, probe))
            start = 3 if forced and t < limit else 0
            self.q[t] = table
            # Break numerical ties in action order. Keep the unrounded continuation cost.
            self.policy[t] = start+table[:, start:].round(8).argmin(axis=1)
            remaining = table[np.arange(len(b)), self.policy[t]]
        self.value = float(remaining[0])


def test_events(world, seed, error):
    rng = np.random.default_rng(seed)
    n = len(world)*REPEATS
    fixture = np.repeat(np.arange(len(world)), REPEATS*3)
    cause = np.tile(np.arange(3), n)
    shape = n, 1+LIMIT+max(HORIZONS)
    swap = np.repeat(rng.integers(2, size=shape, dtype=np.int8), 3, axis=0)
    flip = np.repeat((rng.random(shape) < error).astype(np.int8), 3, axis=0)
    flip[:, 0] = cause == 0
    events = fixture, cause, flip, swap
    if not observe(world, events, 0, 0).all():
        raise AssertionError("Unequal initial failure")
    return events


def diagnose(world, events, planner, old=None):
    """A stopped episode can receive no more diagnostic observations."""
    n = len(events[0])
    state = np.zeros(n, dtype=int)
    log = dict(route=np.full((n, LIMIT), -1, dtype=np.int8),
               weak=np.full((n, LIMIT), -1, dtype=np.int8), repair=np.full(n, -1, dtype=np.int8))
    for t in range((PROBES if old is not None else planner.limit)+1):
        ids = np.flatnonzero(log["repair"] == -1)
        if not len(ids):
            break
        if old is not None:
            decision = old[state[ids]]+3*int(t < PROBES)
        else:
            decision = planner.policy[t][state[ids]]
        stop = decision < 3
        log["repair"][ids[stop]] = decision[stop]
        use = ids[~stop]
        if len(use):
            a = decision[~stop]-3
            f, c, flip, swap = events
            bit = world[f[use], c[use], a, 0, flip[use, t+1], swap[use, t+1]]
            log["route"][use, t], log["weak"][use, t] = a, bit
            if old is not None:
                state[use] += STEPS[a, bit]
            else:
                state[use] = planner.next[t][state[use], a, bit]
    if (log["repair"] < 0).any():
        raise AssertionError("Unresolved episode")
    return log


def service_trials(world, events, horizon):
    """Shared future draws for paired scoring. Only the selected branch is charged."""
    return np.stack([np.stack([observe(world, events, 1+LIMIT+i, i % 3, repair)
                              for i in range(horizon)], axis=1) for repair in range(3)])


def score(log, events, service, costs):
    truth = events[1]
    n = len(truth)
    repair = log["repair"]
    success = repair == truth
    counts = (log["route"] >= 0).sum(axis=1)
    matrix = np.bincount(3*truth+repair, minlength=9).reshape(3, 3)
    test = np.where(log["weak"] < 0, 0., costs[log["weak"]]).sum(axis=1)
    work = costs[service[repair, np.arange(n)]].sum(axis=1)
    by_length = np.bincount(counts, minlength=LIMIT+1)
    return dict(n=n, confusion=matrix.tolist(), correct=int(success.sum()),
                unnecessary=int(matrix[0, 1:].sum()), missed=int(matrix[1:, 0].sum()),
                wrong_edit=int(matrix[1, 2]+matrix[2, 1]),
                probes=int(counts.sum()), lengths=by_length.tolist(),
                correct_at_length=np.bincount(counts[success], minlength=LIMIT+1).tolist(),
                probe_cost=float(test.mean()), service_cost=float(work.mean()),
                total=float((test+work).mean()), banks=(test+work).reshape(32, -1).mean(axis=1).tolist())


def evaluate(model, world, events, old, horizon):
    adaptive = Planner(model, horizon)
    fixed = [Planner(model, horizon, d, forced=True) for d in range(LIMIT+1)]
    best = min(fixed, key=lambda p: p.value)
    logs = dict(adaptive=diagnose(world, events, adaptive),
                previous=diagnose(world, events, None, old),
                four=diagnose(world, events, fixed[4]),
                fixed=diagnose(world, events, best),
                shuffled=diagnose(world, events, Planner(model, horizon, service="shuffled")))
    # Distribute exactly the same probe budget by independently sampled donor bank.
    lengths = (logs["adaptive"]["route"] >= 0).sum(axis=1).reshape(32, -1)
    rng = np.random.default_rng(940012)
    budget = np.concatenate([rng.permutation(bank) for bank in np.roll(lengths, 1, axis=0)])
    matched = {k: np.empty_like(v) for k, v in logs["adaptive"].items()}
    for d in np.unique(budget):
        ids = budget == d
        result = diagnose(world, tuple(x[ids] for x in events), fixed[d])
        for key in matched:
            matched[key][ids] = result[key]
    logs["matched"] = matched
    service = service_trials(world, events, horizon)
    costs = np.array(model["costs"])
    summary = {k: score(log, events, service, costs) for k, log in logs.items()}
    for row in summary.values():
        row["adaptive_wins"] = int(np.sum(np.array(row["banks"]) > summary["adaptive"]["banks"]))
    if summary["adaptive"]["lengths"] != summary["matched"]["lengths"]:
        raise AssertionError("Budget mismatch")
    return dict(horizon=horizon, best_fixed=int(best.limit), predicted=adaptive.value,
                fixed_costs=[x.value for x in fixed], summary=summary), logs


def experiment(output, full):
    output.mkdir(parents=True, exist_ok=False)
    source = ROOT / "future-probe.json"
    previous = ROOT / "attribution-state.json"
    records = json.loads(source.read_bytes())
    training = [memory(x) for x in records["calibration"]]
    held_out = [memory(x["memory"]) for x in records["runs"]]
    world = compile_world(training)
    log = collect(world, draws(world, TRAIN_REPEATS, 930001), 930002)
    model = fit(log, body_cost(training[0]))
    saved = output / "evidence-state.json"
    saved.write_text(json.dumps(model, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    model = json.loads(saved.read_bytes())
    old = np.zeros(max(STEPS.ravel())*PROBES+1, dtype=int)
    for i, row in json.loads(previous.read_bytes())["states"].items():
        old[int(i)] = row["action"]
    result = dict(source_sha256=digest(source), previous_sha256=digest(previous),
                  state_sha256=digest(saved), train=len(log["repair"]), limit=LIMIT,
                  routes=ROUTES, repairs=REPAIRS, causes=CAUSES, runs={})
    world = compile_world(held_out)
    for error in (.15, .30):
        events = test_events(world, 940011, error)
        for horizon in HORIZONS:
            key = f"{error:.2f}-{horizon}"
            report, logs = evaluate(model, world, events, old, horizon)
            result["runs"][key] = dict(error=error, **report)
            print(key, report["best_fixed"], [(k, r["unnecessary"], r["correct"],
                  round(r["probes"]/r["n"], 2), round(r["total"], 2))
                  for k, r in report["summary"].items()], flush=True)
            if full:
                data = {k+"_"+field: value for k, row in logs.items() for field, value in row.items()}
                np.savez_compressed(output / (key+".npz"), truth=events[1], **data)
    (output / "evidence.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    experiment(args.output, args.full)
