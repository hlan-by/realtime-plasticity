"""Test delayed access to a learned action value through noisy temporal pairing."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch
import transformers
from safetensors.torch import load_file, save_file

from closed_loop import STATES, play, probability, summarize
from compound_figure import ROOT
from prototype_stream import (Agent, Bank, HELD_OUT, Interface, MARKS, digest, extract,
                              subset, vocabulary)
from qwen_online import MODEL, REVISION


SEEDS = tuple(range(501, 513))
ROUNDS = 16
MIN_HITS = 4
LEAD = 3
FINE = 0.999
COARSE = 0.80
LOW = STATES.index("low, room")
MODES = ("accumulate", "first", "permuted", "coarse", "disconnected", "shuffled_reward",
         "opposite", "opposite_first", "longer")


def encounters(seed, offset):
    rng = random.Random(seed + offset)
    for _ in range(24):
        order = list(range(8))
        rng.shuffle(order)
        for figure in order:
            yield figure, rng.random()


def pair_stream(seed, permuted=False, opposite=False, rounds=ROUNDS):
    """The simulator controls temporal proximity. The learner sees two vectors."""
    rng = random.Random(seed + 10000)
    control = random.Random(seed + 20000)
    for _ in range(rounds):
        candidates = list(range(8))
        for parity in (0, 1):
            group = list(range(parity, 8, 2))
            a, b = rng.sample(group, 2)
            candidates[a], candidates[b] = b, a
            if permuted:
                # A uniform permutation includes chance coincidences.
                values = [candidates[i] for i in group]
                control.shuffle(values)
                for i, value in zip(group, values):
                    candidates[i] = value
        if opposite:
            # Retain exactly the four mismatched positions, order and draws.
            wrong = [i for i, j in enumerate(candidates) if i != j]
            odd = [i for i in wrong if i % 2]
            control.shuffle(odd)
            for i, j in zip((k for k in wrong if not k % 2), odd, strict=True):
                candidates[i], candidates[j] = j, i
        order = list(range(8))
        rng.shuffle(order)
        for figure in order:
            yield figure, candidates[figure], rng.random()


class Access:
    """A reversible association. No change to either sensory centre or stored motor value."""
    def __init__(self, mode):
        self.mode = mode
        self.aliases = Bank(COARSE if mode == "coarse" else FINE)
        self.counts = defaultdict(Counter)
        self.links = {}

    def add(self, vector, address):
        key, _, _ = self.aliases.observe(vector)
        counts = self.counts[key]
        counts[address] += 1
        ranked = counts.most_common(2)
        leader, hits = ranked[0]
        lead = hits - (ranked[1][1] if len(ranked) > 1 else 0)
        old = self.links.get(key)
        new = leader if hits >= MIN_HITS and lead >= LEAD else None
        if self.mode in ("first", "opposite_first"):
            new = address if old is None else old
        elif self.mode == "disconnected":
            new = None
        if new is None:
            self.links.pop(key, None)
        else:
            self.links[key] = new
        return key, old, new, hits, lead

    def lookup(self, vector):
        key, _ = self.aliases.nearest(vector)
        return self.links.get(key)

    def snapshot(self):
        return dict(self.aliases.snapshot(), links=torch.tensor(
            [self.links.get(i, -1) for i in range(len(self.aliases.counts))]))

    @classmethod
    def restore(cls, saved):
        # Settled associations for inference only. The example pairs are in the report.
        access = cls("disconnected")
        access.aliases = Bank.restore(saved)
        access.links = {i: a for i, a in enumerate(saved["links"].tolist()) if a >= 0}
        return access


def score(bank, state, address, prior):
    return prior + (float(bank.weights[state, address]) if address is not None else 0.)


def associate(cache, bank, seed, mode):
    access = Access(mode)
    changes = []
    pairs = pair_stream(seed, permuted=mode == "permuted", opposite=mode.startswith("opposite"),
                        rounds=2*ROUNDS if mode == "longer" else ROUNDS)
    for tick, (figure, partner, draw) in enumerate(pairs):
        vector = cache["filtered"][16 + figure]
        address, _ = bank.nearest(cache["filtered"][partner])
        if address is None:
            raise ValueError("The original observation has no reference")
        key, before, after, hits, lead = access.add(vector, address)
        if before == after:
            continue
        prior = float(cache["prior"][LOW, 16 + figure])
        p, q = [probability(score(bank, LOW, target, prior)) for target in (before, after)]
        changes.append(dict(tick=tick, figure=figure, partner=partner, key=key, hits=hits,
                            lead=lead, before=before, after=after, p_before=p, p_after=q,
                            draw=draw, flipped=(draw < p) != (draw < q)))
    return access, changes


class Reader(Agent):
    def __init__(self, bank, access):
        super().__init__("frozen", 0)
        self.bank = bank
        self.access = access

    def choose(self, state, vector, prior):
        address = self.access.lookup(vector)
        return dict(address=address, prior=prior, margin=score(self.bank, state, address, prior))


def rollout(cache, seed, reverse, agent, transfer):
    inputs = list(encounters(seed, 50000 if transfer else 0))
    offset = 16 if transfer else 0
    observations = ((cache["filtered"][offset + i], cache["prior"][:, offset + i]) for i, _ in inputs)
    events = [(2 + (i % 2 ^ reverse), draw) for i, draw in inputs]
    records, _ = play(Interface(agent, observations), events)
    for event, (figure, _) in zip(records, inputs, strict=True):
        event["figure"] = figure
    return records


def diagnose(cache, bank, access, reverse):
    # Ground truth is used only for evaluation. Both vocabularies use the same ordering.
    original = [bank.nearest(v)[0] for v in cache["filtered"][:8]]
    if len(set(original)) != 8 or None in original:
        raise ValueError("The acquisition stage did not separate the eight original descriptions")
    read = [access.lookup(v) for v in cache["filtered"][16:]]
    retrieved = [None if a is None else original.index(a) for a in read]
    correct = sum(i == other for i, other in enumerate(retrieved))
    missing = retrieved.count(None)
    chances = [probability(score(bank, LOW, address, float(cache["prior"][LOW, 16+i])))
               for i, address in enumerate(read)]
    gap = (1-2*reverse) * (mean(chances[::2]) - mean(chances[1::2]))
    return dict(original=original, retrieved=retrieved, correct=correct, missing=missing,
                wrong=8-correct-missing, pump=chances, gap=gap, entries=len(access.aliases.counts))


def evaluate(cache, full):
    report = dict(seeds=SEEDS, rounds=ROUNDS, hits=MIN_HITS, lead=LEAD, fine=FINE,
                  coarse=COARSE, states=STATES, sets={})
    saved = {}
    for label, marks in (("circle", MARKS), ("star", HELD_OUT)):
        features = subset(cache, marks)
        acquisition, runs = [], []
        report["sets"][label] = dict(phrases=vocabulary(marks), acquisition=acquisition, runs=runs)
        for seed in SEEDS:
            for reverse in (0, 1):
                example = seed == SEEDS[0] and not reverse
                trained = {}
                for arm in ("linked", "shuffled"):
                    agent = Agent(arm, seed, COARSE)
                    history = rollout(features, seed, reverse, agent, False)
                    trained[arm] = agent.bank
                    entry = dict(arm=arm, seed=seed, reverse=reverse, total=summarize(history))
                    if full or example:
                        entry["events"] = history
                    acquisition.append(entry)
                for mode in MODES:
                    bank = trained["shuffled" if mode == "shuffled_reward" else "linked"]
                    access, changes = associate(features, bank, seed, mode)
                    diag = diagnose(features, bank, access, reverse)
                    records = rollout(features, seed, reverse, Reader(bank, access), True)
                    flips = sum((e["draw"] < probability(e["prior"])) != e["pump"] for e in records)
                    openings = [c for c in changes if c["before"] is None]
                    row = dict(seed=seed, reverse=reverse, mode=mode, **diag, total=summarize(records),
                               openings=len(openings), withdrawals=sum(c["after"] is None for c in changes),
                               opening_flips=sum(c["flipped"] for c in openings), zero_value_flips=flips)
                    if full or example:
                        row.update(changes=changes, events=records)
                    if mode == "accumulate":
                        row["crossings"] = changes
                    if example and mode == "accumulate":
                        for name, state in (("bank", bank.snapshot()), ("access", access.snapshot())):
                            saved.update({f"{label}_{name}_{k}": v for k, v in state.items()})
                        row["pairs"] = list(pair_stream(seed))
                    runs.append(row)
    return report, saved


def restore(saved, label):
    def select(group):
        prefix = label + "_" + group + "_"
        return {k[len(prefix):]: v for k, v in saved.items() if k.startswith(prefix)}
    return Bank.restore(select("bank")), Access.restore(select("access"))


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cache = extract(args)
    report, saved = evaluate(cache, args.full)
    output = args.output / "insight-access.safetensors"
    save_file(saved, str(output))
    for label, marks in (("circle", MARKS), ("star", HELD_OUT)):
        bank, access = restore(load_file(str(output)), label)
        replay = rollout(subset(cache, marks), SEEDS[0], 0, Reader(bank, access), True)
        if replay != report["sets"][label]["runs"][0]["events"]:
            raise AssertionError("Restored policy changed transfer")
    report.update(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, checkpoint_sha256=digest(args.checkpoint),
                  adapter_sha256=digest(args.adapter), saved_sha256=digest(output))
    if args.local_model:
        report["local_weights_sha256"] = digest(Path(args.local_model) / "model.safetensors")
    path = args.output / "insight-access.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for label, data in report["sets"].items():
        for mode in MODES:
            rows = [r for r in data["runs"] if r["mode"] == mode]
            print(label, mode, sum(r["correct"] for r in rows[::2]),
                  mean(r["total"]["in_range"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=ROOT / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "inner-loop.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
