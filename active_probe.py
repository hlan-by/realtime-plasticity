"""Learn when and how to inspect a cartridge after pump-based link revision."""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file

from closed_loop import DELAY, feedback_order, summarize
from compound_figure import ROOT
from insight_access import Access, Reader, restore
from outcome_repair import (Acquisition, Repair, consensus, environment, identities, run,
                            transitions)
from prototype_stream import HELD_OUT, MARKS, digest, extract, subset
from qwen_online import MODEL, REVISION
from stream_access import TemporalAccess, interleave, links_at


TRAIN = tuple(range(701, 733))
TEST = tuple(range(733, 765))
ACTIONS = ("light", "press")
COST = 0.20
SCALE = 4.
CHARGE = 8
MODES = ("wait", "learned", "permuted_plan", "other_sensor", "shuffled_training")


def support(votes):
    """Relative support, not calibrated posterior probabilities."""
    top = max(votes.values())
    weights = {a: math.exp((n-top)/SCALE) for a, n in votes.items()}
    total = sum(weights.values())
    return {a: w/total for a, w in weights.items()}


def context(votes, reference, action):
    # Return the same context for both sensors if they make the same distinction.
    if len(votes) < 2:
        return None
    (first, high), (second, low) = sorted(votes.items(), key=lambda p: (-p[1], p[0]))[:2]
    band = 0 if high-low < 3 else 1 if high-low < 8 else 2
    return 2 * band + int(reference[first][action] != reference[second][action])


class Policy:
    """Tabular contextual bandit. Wait has value zero. Pool across sensor names."""
    def __init__(self):
        self.count = [0] * 6
        self.mean = [0.] * 6

    def update(self, cell, gain):
        if cell is not None:
            self.count[cell] += 1
            self.mean[cell] += (gain - self.mean[cell]) / self.count[cell]

    def choose(self, cells, tie, charge, price=COST):
        if charge < 1:
            return None
        values = {a: self.mean[c] for a, c in cells.items() if c is not None and self.count[c]}
        best = max(values.values(), default=0.)
        if best <= price:
            return None
        winners = [a for a in values if values[a] == best]
        return tie if tie in winners else winners[0]

    def snapshot(self):
        return dict(count=torch.tensor(self.count), mean=torch.tensor(self.mean, dtype=torch.float64))

    @classmethod
    def load(cls, saved):
        policy = cls()
        policy.count = saved["count"].tolist()
        policy.mean = saved["mean"].tolist()
        return policy


def remaining(agent, key):
    """Apply exactly the pump evidence available to the previous experiment."""
    measured = consensus(agent.samples[key])
    return Counter({a: n for a, n in agent.counts[key].items()
                    if measured is None or agent.expected.get(a) in (None, measured)})


def resolve(votes, reference, action, reading):
    possible = Counter({a: n for a, n in votes.items() if reference[a][action] == reading})
    weights = support(votes) if votes else {}
    gain = sum(w for a, w in weights.items() if a not in possible)
    return links_at(possible, False), gain


def prepare(features, seed, full):
    classes = environment("original", 0)
    trained = Acquisition(seed)
    learn = run(features, seed, classes, trained, "learn")
    stream = TemporalAccess()
    for _, _, signal in interleave(seed):
        stream.observe(features["filtered"][signal], trained.bank)
    repaired = Repair(trained, stream, "immediate", seed)
    repair = run(features, seed, classes, repaired, "repair")
    original = [trained.bank.nearest(v)[0] for v in features["filtered"][:8]]
    keys = [repaired.access.aliases.nearest(v)[0] for v in features["filtered"][16:]]
    if sorted(keys) != list(range(8)) or sorted(original) != list(range(8)):
        raise ValueError("This protocol requires eight separate entries in each bank")
    # Simulator properties. Only the original addresses have calibrated readings.
    rng = random.Random(seed + 210000)
    objects = [{a: rng.randrange(2) for a in ACTIONS} for _ in original]
    reference = {address: objects[i].copy() for i, address in enumerate(original)}
    votes = {key: remaining(repaired, key) for key in keys}
    if any(links_at(c, False) != repaired.access.links.get(k) for k, c in votes.items()):
        raise AssertionError("Candidate evidence changed the initial map")
    order = list(range(8))
    rng.shuffle(order)
    queries = [(keys[i], objects[i], rng.choice(ACTIONS)) for i in order]
    data = dict(seed=seed, original=original, keys=keys, reference=reference, votes=votes,
                initial=identities(features, trained.bank, repaired.access), order=order,
                acquisition=summarize(learn), repair=summarize(repair))
    if full:
        data.update(acquisition_events=learn, repair_events=repair)
    return repaired, queries, data


def inspect(repaired, queries, data, policy, plan=None):
    """Only the simulator reads the current object's properties after action selection."""
    access = Access.restore(repaired.access.snapshot())
    events, pending = [], {}
    charge = CHARGE
    for tick in range(len(queries) + DELAY):
        if tick in pending:
            row, reading = pending.pop(tick)
            key = row["key"]
            target, gain = resolve(data["votes"][key], data["reference"], row["action"], reading)
            if target is None:
                access.links.pop(key, None)
            else:
                access.links[key] = target
            row.update(due=tick, reading=reading, gain=gain, after=target)
        if tick >= len(queries):
            continue
        key, obj, tie = queries[tick]
        cells = {a: context(data["votes"][key], data["reference"], a) for a in ACTIONS}
        action = policy.choose(cells, tie, charge) if plan is None else plan[tick]
        before = access.links.get(key)
        row = dict(tick=tick, key=key, before=before, cells=cells, tie=tie, action=action,
                   after=before, gain=0.)
        if action is not None:
            if charge < 1:
                raise ValueError("Sensor battery exhausted")
            charge -= 1
            pending[tick + DELAY] = row, obj[action]
        row["charge"] = charge
        events.append(row)
    if pending:
        raise AssertionError("Missing probe result")
    return access, events


def learn_from(events, linked, shuffled, seed):
    # Both policies update after all returns, using the same logged exploration.
    order = feedback_order(len(events), random.Random(seed + 240000))
    for row, source in zip(events, order, strict=True):
        cell = row["cells"][row["action"]]
        linked.update(cell, row["gain"])
        shuffled.update(cell, events[source]["gain"])
        row["shuffled_source"] = source


def evaluate(cache, full=False):
    policy, shuffled = Policy(), Policy()
    report = dict(train=[], test=[], cost=COST, scale=SCALE, charge=CHARGE, delay=DELAY)
    features = subset(cache, MARKS)
    for seed in TRAIN:
        agent, queries, data = prepare(features, seed, full)
        rng = random.Random(seed + 230000)
        choices = [rng.choice(ACTIONS) for _ in queries]
        _, events = inspect(agent, queries, data, policy, choices)
        learn_from(events, policy, shuffled, seed)
        data["events"] = events
        report["train"].append(data)
    saved = policy.snapshot()
    report.update(policy=vars(policy), shuffled_policy=vars(shuffled))
    for seed in (*TEST, 601):
        example = seed == 601
        features = subset(cache, MARKS if example else HELD_OUT)
        agent, queries, data = prepare(features, seed, full)
        results = {}
        selected = None
        for mode in MODES:
            plan = None
            if mode == "wait":
                plan = [None] * len(queries)
            elif mode == "permuted_plan":
                plan = selected.copy()
                random.Random(seed + 250000).shuffle(plan)
            elif mode == "other_sensor":
                plan = [None if a is None else ACTIONS[1-ACTIONS.index(a)] for a in selected]
            chooser = shuffled if mode == "shuffled_training" else policy
            access, events = inspect(agent, queries, data, chooser, plan)
            if mode == "learned":
                selected = [e["action"] for e in events]
                if example or seed == TEST[0]:
                    label = "circle" if example else "star"
                    for group, obj in (("bank", agent.bank), ("access", access)):
                        saved.update({f"{label}_{group}_{k}": v for k, v in obj.snapshot().items()})
            final = identities(features, agent.bank, access)
            classes = environment("original", 0)
            test = run(features, seed, classes, Reader(agent.bank, access), "test")
            probes = sum(e["action"] is not None for e in events)
            result = dict(final=final, events=events, probes=probes, total=summarize(test),
                          utility=sum(e["gain"] for e in events)-COST*probes,
                          transitions=transitions(data["initial"], final, classes))
            if full or example or seed == TEST[0]:
                result["test_events"] = test
            results[mode] = result
        data["results"] = results
        if example:
            report["example"] = data
        else:
            report["test"].append(data)
    return report, saved


def verify(saved, report, cache):
    policy = Policy.load(saved)
    for data in [*report["test"], report["example"]]:
        for e in data["results"]["learned"]["events"]:
            if policy.choose(e["cells"], e["tie"], e["charge"] + int(e["action"] is not None)) != e["action"]:
                raise AssertionError("Policy changed after reload")
    for label, marks, data in (("star", HELD_OUT, report["test"][0]),
                               ("circle", MARKS, report["example"])):
        bank, access = restore(saved, label)
        replay = run(subset(cache, marks), data["seed"], environment("original", 0),
                     Reader(bank, access), "test")
        if replay != data["results"]["learned"]["test_events"]:
            raise AssertionError("Saved memory changed the test trajectory")


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cache = extract(args)
    report, saved = evaluate(cache, args.full)
    output = args.output / "active-probe.safetensors"
    save_file(saved, str(output))
    verify(load_file(str(output)), report, cache)
    report.update(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, checkpoint_sha256=digest(args.checkpoint),
                  adapter_sha256=digest(args.adapter), saved_sha256=digest(output))
    if args.local_model:
        report["local_weights_sha256"] = digest(Path(args.local_model) / "model.safetensors")
    path = args.output / "active-probe.json"
    path.write_text(json.dumps(report, indent=None if args.full else 2, allow_nan=False) + "\n",
                    encoding="utf-8")
    print(report["policy"])
    for mode in MODES:
        group = [d["results"][mode] for d in report["test"]]
        print(mode, sum(p["probes"] for p in group),
              sum(i == a for p in group for i, a in enumerate(p["final"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=ROOT / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "inner-loop.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
