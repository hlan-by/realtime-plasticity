"""Use delayed consequences of chosen actions to revise temporal Figure links."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch
import transformers
from safetensors.torch import load_file, save_file

from closed_loop import feedback_order, play, summarize
from compound_figure import ROOT
from insight_access import (Access, COARSE, Reader, encounters, restore, score)
from prototype_stream import Agent, Interface, MARKS, HELD_OUT, digest, extract, subset
from qwen_online import MODEL, REVISION
from stream_access import TemporalAccess, interleave, links_at


SEEDS = (*range(601, 613), *range(625, 637))
MODES = ("fixed", "veto", "immediate", "batched", "shuffled")
WORLDS = ("original", "crossed")


def consensus(samples):
    """Require a repeated measurement and a strict majority."""
    if samples:
        value, count = samples.most_common(1)[0]
        if count >= 2 and 2 * count > samples.total():
            return value
    return None


def revise(counts, expected, observed, initial, veto=False):
    """Only rule out measured contradictions. Never invent a sensory candidate."""
    if observed is None:
        return initial
    remaining = Counter({a: n for a, n in counts.items() if expected.get(a) in (None, observed)})
    if veto:
        return initial if initial in remaining else None
    return links_at(remaining, False)


def change(event):
    return event["conversion_after"] - event["conversion_before"]


class Acquisition(Agent):
    def __init__(self, seed):
        super().__init__("linked", seed, COARSE)
        self.samples = defaultdict(Counter)

    def observe(self, event, tick):
        self.samples[event["address"]][change(event)] += 1
        super().observe(event, tick)


class Repair(Reader):
    """The trace identifies the alias at decision time, even if its link changes."""
    def __init__(self, trained, temporal, mode, seed):
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__(trained.bank, Access.restore(temporal.snapshot()))
        self.random.seed(seed + 90000)
        self.mode = mode
        self.initial = temporal.links.copy()
        self.counts = temporal.counts
        self.expected = {a: consensus(c) for a, c in trained.samples.items()}
        self.samples = defaultdict(Counter)

    def choose(self, state, vector, prior):
        key, _ = self.access.aliases.nearest(vector)
        address = self.access.links.get(key)
        return dict(key=key, address=address, prior=prior,
                    margin=score(self.bank, state, address, prior))

    def observe(self, event, tick):
        if self.mode == "fixed" or event["key"] is None:
            return
        self.batch.append(event)
        if self.mode in ("immediate", "veto") or len(self.batch) == 4:
            self.release(tick)

    def release(self, tick):
        order = range(len(self.batch))
        if self.mode == "shuffled":
            order = feedback_order(len(self.batch), self.random)
        for event, idx in zip(self.batch, order):
            src = self.batch[idx]
            key = event["key"]
            samples = self.samples[key]
            samples[change(src)] += 1
            observed = consensus(samples)
            before = self.access.links.get(key)
            after = revise(self.counts[key], self.expected, observed,
                           self.initial.get(key), self.mode == "veto")
            if before != after:
                self.version += 1
                if after is None:
                    self.access.links.pop(key, None)
                else:
                    self.access.links[key] = after
            event.update(source=src["tick"], commit_tick=tick, observed=observed,
                         before=before, after=after, version=self.version)
        self.batch.clear()


def environment(world, reverse):
    # The crossed partition splits both original yield classes in half.
    return [reverse ^ (i % 2) ^ ((i // 2) % 2 if world == "crossed" else 0)
            for i in range(8)]


def run(cache, seed, classes, agent, phase):
    offset, start = {"learn": (0, 0), "repair": (50000, 16), "test": (110000, 16)}[phase]
    inputs = list(encounters(seed, offset))
    observations = ((cache["filtered"][start+i], cache["prior"][:, start+i]) for i, _ in inputs)
    # The robot alone sees cartridge slots 2 and 3. Interface hides them from choose().
    events = [(2 + classes[i], draw) for i, draw in inputs]
    records, _ = play(Interface(agent, observations), events)
    for event, (i, _) in zip(records, inputs, strict=True):
        event["figure"] = i
    return records


def identities(cache, bank, access):
    original = [bank.nearest(v)[0] for v in cache["filtered"][:8]]
    if None in original or len(set(original)) != 8:
        raise ValueError("Ambiguous original addresses")
    return [original.index(a) if a is not None else None
            for a in map(access.lookup, cache["filtered"][16:])]


def transitions(initial, final, classes):
    def status(i, target):
        if target is None:
            return "closed"
        if target == i:
            return "correct"
        return "same" if classes[i] == classes[target] else "different"
    return dict(Counter(status(i, a) + "_to_" + status(i, b)
                        for i, (a, b) in enumerate(zip(initial, final, strict=True))))


def result(records, retain):
    return dict(total=summarize(records), **({"events": records} if retain else {}))


def evaluate(cache, full=False):
    report = dict(seeds=SEEDS, modes=MODES, sets={})
    saved = {}
    for label, marks in (("circle", MARKS), ("star", HELD_OUT)):
        features = subset(cache, marks)
        runs = []
        report["sets"][label] = runs
        for seed in SEEDS:
            temporal = TemporalAccess()
            reference = None
            for world in WORLDS:
                for reverse in (0, 1):
                    example = seed == SEEDS[0] and world == "crossed" and not reverse
                    retain = full or example
                    classes = environment(world, reverse)
                    trained = Acquisition(seed)
                    history = run(features, seed, classes, trained, "learn")
                    if reference is None:
                        reference = trained.bank.centres
                        for _, _, signal in interleave(seed):
                            temporal.observe(features["filtered"][signal], trained.bank)
                    if not torch.equal(reference, trained.bank.centres):
                        raise AssertionError("Acquisition changed address order")
                    initial = identities(features, trained.bank, temporal)
                    probes = {}
                    entry = dict(seed=seed, world=world, reverse=reverse, classes=classes,
                                 initial=initial, acquisition=result(history, retain), probes=probes)
                    if retain:
                        entry.update(counts=[dict(temporal.counts[i]) for i in range(8)],
                                     original=[trained.bank.nearest(v)[0] for v in features["filtered"][:8]],
                                     keys=[temporal.aliases.nearest(v)[0] for v in features["filtered"][16:]])
                    runs.append(entry)
                    weights = trained.bank.weights.clone()
                    for mode in MODES:
                        agent = Repair(trained, temporal, mode, seed)
                        records = run(features, seed, classes, agent, "repair")
                        final = identities(features, trained.bank, agent.access)
                        frozen = Reader(trained.bank, agent.access)
                        test = run(features, seed, classes, frozen, "test")
                        if not torch.equal(weights, trained.bank.weights):
                            raise AssertionError("Motor memory changed during repair")
                        probes[mode] = dict(final=final, changes=agent.version,
                                            transitions=transitions(initial, final, classes),
                                            repair=result(records, retain), test=result(test, retain))
                        if example and mode == "immediate":
                            for group, obj in (("bank", trained.bank), ("access", agent.access)):
                                saved.update({f"{label}_{group}_{k}": v for k, v in obj.snapshot().items()})
    return report, saved


def verify(saved, report, cache):
    for label, marks in (("circle", MARKS), ("star", HELD_OUT)):
        bank, access = restore(saved, label)
        example = next(r for r in report["sets"][label] if r["seed"] == SEEDS[0]
                       and r["world"] == "crossed" and not r["reverse"])
        replay = run(subset(cache, marks), SEEDS[0], example["classes"], Reader(bank, access), "test")
        if replay != example["probes"]["immediate"]["test"]["events"]:
            raise AssertionError("Reloaded links changed the test trajectory")


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cache = extract(args)
    report, saved = evaluate(cache, args.full)
    output = args.output / "outcome-repair.safetensors"
    save_file(saved, str(output))
    verify(load_file(str(output)), report, cache)
    report.update(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, checkpoint_sha256=digest(args.checkpoint),
                  adapter_sha256=digest(args.adapter), saved_sha256=digest(output))
    if args.local_model:
        report["local_weights_sha256"] = digest(Path(args.local_model) / "model.safetensors")
    path = args.output / "outcome-repair.json"
    path.write_text(json.dumps(report, indent=None if args.full else 2, allow_nan=False) + "\n",
                    encoding="utf-8")
    for label, rows in report["sets"].items():
        for world in WORLDS:
            for mode in MODES:
                probes = [r["probes"][mode] for r in rows if r["world"] == world]
                print(label, world, mode, sum(p["transitions"].get("different_to_correct", 0)
                                              for p in probes),
                      mean(p["test"]["total"]["in_range"] for p in probes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=ROOT / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "inner-loop.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
