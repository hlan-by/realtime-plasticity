"""Identify the useful repair after a failed prediction, using chosen pump outcomes only."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from future_probe import choose_line
from online_reliability import PERIOD, RESERVE, ROOT, PumpRobot, cycle, digest, memory
from opportunity import SAFETY


# Route order: original, other station only, independent reader only.
ROUTES = ("repeat", "change_station", "change_reader")
REPAIRS = ("keep", "revise_station", "remap_reader")
CAUSES = ("transient", "station", "reader_map")
PROBES = 4
SERVICE = 12
STEPS = np.array([(PROBES+1)**i for i in range(6)]).reshape(3, 2)
SIZE = (PROBES+1)**6
TRAIN_REPEATS = 256
TEST_REPEATS = 32


def portion(m, f, cause, route, repair, flip, swap):
    """Simulator. A physical yield change and a decoder error act at different stages."""
    pair = f["pair"]
    primary = route != 2
    station_a = route != 1
    sensor = f["ranked"][0]
    lines = pair[::-1] if swap else pair
    # Add an independent one-bit reader with a distinct physical mark for each address.
    code = {a: f["reference"][a][sensor] for a in pair} if primary else dict(zip(pair, (0, 1)))
    if len(set(code.values())) != 2:
        raise ValueError("Both readers must resolve the two addresses")
    reading = code[lines[0]] ^ int(flip)
    decoder = code.copy()
    actual, expected = m["actual"].copy(), m["expected"].copy()

    def exchange(values):
        a, b = pair
        values[a], values[b] = values[b], values[a]

    if cause == 1 and station_a:
        exchange(actual)
    if cause == 2 and primary:
        exchange(decoder)
    if repair == 1 and station_a:
        exchange(expected)
    if repair == 2 and primary:
        exchange(decoder)
    reference = {a: {"read": decoder[a]} for a in pair}
    line = choose_line(pair, expected, reference, "read", reading, 0)
    return actual[lines[line]]


def compile_world(banks):
    """Tabulate the exact address choices for fresh line orders and physical readings."""
    fixtures = [(m, f) for m in banks for f in m["fixtures"]]
    weak = np.empty((len(fixtures), 3, 3, 3, 2, 2), dtype=np.int8)
    for i, (m, f) in enumerate(fixtures):
        for args in np.ndindex(weak.shape[1:]):
            units = portion(m, f, *args)
            if units not in (2, 20):
                raise ValueError("Unknown cartridge")
            weak[(i,)+args] = units == 2
    return weak


def body_cost(bank):
    """Both readers pay the original sensor cost. Timing is held punctual."""
    f = bank["fixtures"][0]
    robot = PumpRobot({}, tank=48, energy=RESERVE)
    costs = []
    for i, units in enumerate((20, 2)):
        current = dict(bank, actual={a: units for a in f["pair"]})
        result = cycle(robot, PERIOD*i, current, f, "higher", 0)
        if result["missed"] or (result["stopped"] is not None) != bool(i):
            raise AssertionError("Unexpected body response")
        costs.append(-result["value"]+SAFETY*i)
    return np.array(costs)


def draws(world, repeats, seed, error=.15):
    """Evaluator only. Matched triplets share all exogenous draws after the trigger."""
    rng = np.random.default_rng(seed)
    n = len(world)*repeats
    fixture = np.repeat(np.arange(len(world)), repeats*3)
    cause = np.tile(np.arange(3), n)
    shape = n, 1+PROBES+SERVICE
    swap = np.repeat(rng.integers(2, size=shape, dtype=np.int8), 3, axis=0)
    flip = np.repeat((rng.random(shape) < error).astype(np.int8), 3, axis=0)
    # Condition on an identical failure. The transient group has a single forced inversion.
    flip[:, 0] = cause == 0
    if not world[fixture, cause, 0, 0, flip[:, 0], swap[:, 0]].all():
        raise AssertionError("Trigger must be the same weak portion in every world")
    return fixture, cause, flip, swap


def observe(world, events, t, route, repair=0):
    fixture, cause, flip, swap = events
    return world[fixture, cause, route, repair, flip[:, t], swap[:, t]]


def operate(world, events, repair):
    """Test the selected repair on new line orders across all three routes."""
    return np.stack([observe(world, events, 1+PROBES+i, i % 3, repair)
                     for i in range(SERVICE)], axis=1)


def collect(world, events, seed):
    """Random calibration actions. Only actual probes, receipts, repair and service are logged."""
    rng = np.random.default_rng(seed)
    n = len(events[0])
    actions = rng.integers(3, size=(n, PROBES), dtype=np.int8)
    repair = rng.integers(3, size=n, dtype=np.int8)
    weak = np.stack([observe(world, events, i+1, a) for i, a in enumerate(actions.T)], axis=1)
    return dict(actions=actions, weak=weak, repair=repair, service=operate(world, events, repair))


def states():
    sets = [np.array([0])]
    for _ in range(PROBES):
        sets.append(np.unique((sets[-1][:, None]+STEPS.ravel()).ravel()))
    return sets


def means(state, action, value):
    """One running sample mean per observed state and chosen action."""
    key = 3*state+action
    count = np.bincount(key, minlength=3*SIZE).reshape(-1, 3)
    total = np.bincount(key, weights=value, minlength=3*SIZE).reshape(-1, 3)
    return total/np.maximum(count, 1), count


def fit(log, costs, shuffle=False):
    """Backward induction over counts of weak and rich receipts for each probe."""
    levels = states()
    state = np.zeros(len(log["repair"]), dtype=int)
    probability = np.zeros((SIZE, 3))
    support = np.zeros((SIZE, 3), dtype=int)
    for level, act, bit in zip(levels[:-1], log["actions"].T, log["weak"].T, strict=True):
        prob, count = means(state, act, bit)
        probability[level], support[level] = prob[level], count[level]
        state += STEPS[act, bit]
    service = costs[np.asarray(log["service"], dtype=np.int8)].sum(axis=1)
    if shuffle:
        rng = np.random.default_rng(930003)
        for action in range(3):
            mask = log["repair"] == action
            service[mask] = rng.permutation(service[mask])
    q, count = means(state, log["repair"], service)
    end = levels[-1]
    support[end] = count[end]
    if np.min(support[np.concatenate(levels)]) == 0:
        raise ValueError("Missing state/action coverage in the calibration sample")
    for level in reversed(levels[:-1]):
        future = q[level[:, None, None]+STEPS].min(axis=-1)
        p = probability[level]
        q[level] = (1-p)*(costs[0]+future[:, :, 0])+p*(costs[1]+future[:, :, 1])
    return dict(q=q, probability=probability, support=support, policy=q.argmin(axis=1))


def schedule_value(model, costs, schedule, state=0):
    if not schedule:
        return model["q"][state].min()
    action = schedule[0]
    p = model["probability"][state, action]
    return sum(weight*(costs[bit]+schedule_value(model, costs, schedule[1:],
                                                 state+STEPS[action, bit]))
               for bit, weight in enumerate((1-p, p)))


def best_schedule(model, costs):
    return min(product(range(3), repeat=PROBES), key=lambda seq: schedule_value(model, costs, seq))


def run(world, events, policy, schedule=None, fixed_repair=None):
    """Controller inputs are its own actions and observed weak/strong receipts only."""
    n = len(events[0])
    state = np.zeros(n, dtype=int)
    actions, weak = [], []
    for t in range(PROBES):
        a = policy[state] if schedule is None else np.broadcast_to(schedule[t], (n,))
        bit = observe(world, events, t+1, a)
        actions.append(a)
        weak.append(bit)
        state += STEPS[a, bit]
    repair = policy[state] if fixed_repair is None else np.full(n, fixed_repair)
    return dict(actions=np.stack(actions, axis=1), weak=np.stack(weak, axis=1),
                repair=repair, service=operate(world, events, repair))


def score(log, truth, costs):
    n = len(truth)
    matrix = np.bincount(3*truth+log["repair"], minlength=9).reshape(3, 3)
    diagnostic = costs[np.asarray(log["weak"], dtype=np.int8)].sum(axis=1)
    service = costs[np.asarray(log["service"], dtype=np.int8)].sum(axis=1)
    loss = diagnostic+service
    return dict(n=n, correct=int(np.trace(matrix)), confusion=matrix.tolist(),
                probes=np.bincount(log["actions"].ravel(), minlength=3).tolist(),
                probe_cost=float(diagnostic.mean()), service_cost=float(service.mean()),
                service_shutdowns=int(log["service"].sum()),
                service_by_route=log["service"].reshape(n, -1, 3).mean(axis=(0, 1)).tolist(),
                cost=float(loss.mean()), banks=loss.reshape(32, -1).mean(axis=1).tolist())


def evaluate(world, events, model, null, costs, schedule, seed):
    n = len(events[0])
    rng = np.random.default_rng(seed)
    policy = model["policy"]
    active = run(world, events, policy)
    # Transfer whole plans between different banks. Preserve the exact probe counts
    # and remove dependence of later probes on the receiving robot's observations.
    donor = active["actions"].reshape(32, -1, PROBES)
    yoked = np.stack([rng.permutation(donor[i-1]) for i in range(32)]).reshape(n, PROBES)
    logs = dict(active=active, repeat=run(world, events, policy, (0,)*PROBES),
                fixed=run(world, events, policy, schedule),
                random=run(world, events, policy, rng.integers(3, size=(PROBES, n))),
                yoked=run(world, events, policy, yoked.T),
                shuffled=run(world, events, null["policy"]),
                keep=run(world, events, policy, fixed_repair=0))
    truth = events[1]
    report = {name: score(data, truth, costs) for name, data in logs.items()}
    for row in report.values():
        row["active_wins"] = int(np.sum(np.array(row["banks"]) > report["active"]["banks"]))
    return report, logs

def readout(log, policy, costs):
    """Provisional diagnoses from the service cost after randomly assigned repairs."""
    state = np.zeros(len(log["repair"]), dtype=int)
    service = costs[np.asarray(log["service"], dtype=np.int8)].sum(axis=1)
    estimates = np.zeros((SIZE, 3))
    for t, level in enumerate(states()):
        q, n = means(state, log["repair"], service)
        if not n[level].all():
            raise ValueError("Missing provisional repair")
        estimates[level] = q[level]
        if t < PROBES:
            state += STEPS[log["actions"][:, t], log["weak"][:, t]]
    if not np.array_equal(estimates[states()[-1]].argmin(axis=1), policy[states()[-1]]):
        raise AssertionError("Terminal readout mismatch")
    return estimates


def progression(log, truth, estimates):
    state = np.zeros(len(truth), dtype=int)
    results = []
    for t in range(PROBES+1):
        repair = estimates[state].argmin(axis=1)
        results.append(dict(correct=int((truth == repair).sum()), examples=repair[:3].tolist()))
        if t < PROBES:
            state += STEPS[log["actions"][:, t], log["weak"][:, t]]
    return results


def replicate(training, test, events, costs, seed):
    """Resample calibration histories only. Keep the held-out exogenous draws fixed."""
    log = collect(training, draws(training, TRAIN_REPEATS, seed), seed+1)
    model = fit(log, costs)
    null = fit(log, costs, shuffle=True)
    fixed = best_schedule(model, costs)
    result = dict(seed=seed, first=int(model["policy"][0]), fixed_order=fixed)
    for name, row in (("active", run(test, events, model["policy"])),
                      ("fixed", run(test, events, model["policy"], fixed)),
                      ("shuffled", run(test, events, null["policy"]))):
        summary = score(row, events[1], costs)
        result[name] = dict(correct=summary["correct"], cost=summary["cost"])
    return result


def save_model(model, path):
    levels = states()
    keys = np.concatenate(levels)
    data = dict(routes=ROUTES, repairs=REPAIRS, probes=PROBES, service=SERVICE,
                states={str(i): dict(cost=model["q"][i].tolist(), count=model["support"][i].tolist(),
                                     weak=model["probability"][i].tolist() if i not in levels[-1] else None,
                                     repair_cost=model["readout"][i].tolist(), action=int(model["policy"][i])) for i in keys})
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    restored = np.zeros(SIZE, dtype=int)
    for i, row in json.loads(path.read_bytes())["states"].items():
        restored[int(i)] = np.argmin(row["cost"])
    if not np.array_equal(restored, model["policy"]):
        raise AssertionError("Reloaded decisions differ")
    model["policy"] = restored


def experiment(output, full):
    output.mkdir(parents=True, exist_ok=False)
    source = ROOT / "future-probe.json"
    records = json.loads(source.read_bytes())
    training = [memory(x) for x in records["calibration"]]
    held_out = [memory(x["memory"]) for x in records["runs"]]
    costs = body_cost(training[0])
    world = compile_world(training)
    log = collect(world, draws(world, TRAIN_REPEATS, 930001), 930002)
    model = fit(log, costs)
    model["readout"] = readout(log, model["policy"], costs)
    null = fit(log, costs, shuffle=True)
    state = output / "attribution-state.json"
    save_model(model, state)
    schedule = best_schedule(model, costs)
    report = dict(source_sha256=digest(source), state_sha256=digest(state),
                  routes=ROUTES, repairs=REPAIRS, causes=CAUSES, costs=costs.tolist(),
                  train=len(log["repair"]), schedule=schedule, probes=PROBES, service=SERVICE,
                  minimum_support=int(model["support"][np.concatenate(states())].min()))
    print("first", model["policy"][0], "next", model["policy"][STEPS[model["policy"][0]]],
          "best fixed", schedule, "minimum", report["minimum_support"])
    if full:
        np.savez_compressed(output / "training.npz", **log)
    training_world = world
    world = compile_world(held_out)
    for name, error in (("transfer", .15), ("noisier", .30)):
        events = draws(world, TEST_REPEATS, 930004, error)
        scores, logs = evaluate(world, events, model, null, costs, schedule, 930005)
        report[name] = dict(error=error, summary=scores,
                            progress=progression(logs["active"], events[1], model["readout"]),
                            examples={k: v[:3].tolist() for k, v in logs["active"].items()})
        print(name, [(k, v["correct"], round(v["cost"], 3)) for k, v in scores.items()])
        if full:
            data = {k+"_"+field: value for k, row in logs.items() for field, value in row.items()}
            np.savez_compressed(output / (name+".npz"), truth=events[1], **data)
    events = draws(world, TEST_REPEATS, 930004)
    report["replications"] = [replicate(training_world, world, events, costs, 931000+2*i)
                              for i in range(8)]
    (output / "attribution.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    experiment(args.output, args.full)
