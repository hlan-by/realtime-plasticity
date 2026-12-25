"""Online temporal association in an interleaved stream without pair markers."""
import argparse
import json
import math
import random
from collections import Counter, deque
from pathlib import Path
from statistics import mean

import torch
import transformers
from safetensors.torch import load_file, save_file

from closed_loop import STATES, probability, summarize
from compound_figure import ROOT
from insight_access import (Access, COARSE, LEAD, MIN_HITS, Reader, diagnose, pair_stream,
                            restore, rollout)
from prototype_stream import Agent, HELD_OUT, MARKS, digest, extract, subset, vocabulary
from qwen_online import MODEL, REVISION


SEEDS = tuple(range(601, 613))
CHECKS = (512, 2048)
WINDOW = 4
FACTOR = 1.5
MODES = ("window", "previous", "guarded", "permuted", "guarded_permuted",
         "declared", "disconnected", "shuffled_reward")


def interleave(seed):
    """Simulator metadata stays outside the learner. Indices 16..23 are paraphrases."""
    rng = random.Random(seed + 70000)
    time = 0.
    events = []
    for pair, (figure, partner, _) in enumerate(pair_stream(seed, rounds=CHECKS[-1] // 16)):
        time += rng.expovariate(0.5)
        lag = rng.uniform(0.5, 5.5)
        first, second = 16 + figure, partner
        if rng.random() < 0.5:
            first, second = second, first
        events.extend(((time, pair, first), (time + lag, pair, second)))
    return sorted(events)


def permute(events, seed):
    """Preserve the slots of old signals and their frequencies in each 512-event block."""
    rng = random.Random(seed + 80000)
    signals = [v for _, _, v in events]
    for start in range(0, len(signals), CHECKS[0]):
        slots = [j for j in range(start, min(start + CHECKS[0], len(signals))) if signals[j] < 8]
        values = [signals[j] for j in slots]
        rng.shuffle(values)
        for j, v in zip(slots, values):
            signals[j] = v
    return signals


def links_at(counts, guarded):
    ranked = counts.most_common(2)
    if not ranked:
        return None
    address, first = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0
    required = max(LEAD, FACTOR * math.sqrt(first + second)) if guarded else LEAD
    return address if first >= MIN_HITS and first - second >= required else None


class TemporalAccess(Access):
    def __init__(self, width=WINDOW, guarded=False):
        super().__init__("accumulate")
        self.recent = deque(maxlen=width)
        self.guarded = guarded
        self.changes = []
        self.tick = 0

    def observe(self, vector, bank):
        """One vector per call. No role, timestamp, partner or boundary is given."""
        old, _ = bank.nearest(vector)
        familiar = old is not None
        index = old if familiar else self.aliases.observe(vector)[0]
        affected = set()
        for was_familiar, previous in self.recent:
            if familiar == was_familiar:
                continue
            key, address = (previous, index) if familiar else (index, previous)
            self.counts[key][address] += 1
            affected.add(key)
        # Decide once per affected entry, after all votes from this observation.
        for key in sorted(affected):
            before = self.links.get(key)
            after = links_at(self.counts[key], self.guarded)
            if before != after:
                self.changes.append((self.tick, key, before, after))
                if after is None:
                    self.links.pop(key, None)
                else:
                    self.links[key] = after
        self.recent.append((familiar, index))
        self.tick += 1


def declared(events, vectors, bank):
    """The positive control alone sees pair identities, and waits for both members."""
    access = Access("accumulate")
    pending = {}
    for _, pair, signal in events:
        if pair not in pending:
            pending[pair] = signal
        else:
            old, new = sorted((pending.pop(pair), signal))
            address, _ = bank.nearest(vectors[old])
            access.add(vectors[new], address)
    return access


def timing(events):
    starts, distances = {}, []
    for tick, (_, pair, _) in enumerate(events):
        if pair in starts:
            distances.append(tick - starts.pop(pair))
        else:
            starts[pair] = tick
    return dict(complete=len(distances), pending=len(starts), adjacent=distances.count(1),
                within=sum(d <= WINDOW for d in distances))


def memories(events, vectors, bank, seed):
    shuffled = permute(events, seed)
    plain = [s for _, _, s in events]
    states = {}
    for mode in MODES[:5]:
        access = TemporalAccess(1 if mode == "previous" else WINDOW, mode.startswith("guarded"))
        signals = shuffled if mode.endswith("permuted") else plain
        for n, signal in enumerate(signals, 1):
            access.observe(vectors[signal], bank)
            if n in CHECKS:
                changes = access.changes
                states[n, mode] = (Access.restore(access.snapshot()), dict(
                    openings=sum(before is None for _, _, before, _ in changes),
                    closures=sum(after is None for _, _, _, after in changes),
                    switches=sum(a is not None and b is not None for _, _, a, b in changes),
                    first_open=changes[0][0] if changes else None,
                    votes=sum(sum(c.values()) for c in access.counts.values())))
    for n in CHECKS:
        states[n, "declared"] = declared(events[:n], vectors, bank), {}
        disconnected = Access.restore(states[n, "window"][0].snapshot())
        disconnected.links.clear()
        states[n, "disconnected"] = disconnected, {}
        states[n, "shuffled_reward"] = states[n, "window"]
    return states


def evaluate(cache, full):
    report = dict(seeds=SEEDS, checks=CHECKS, window=WINDOW, factor=FACTOR, min_hits=MIN_HITS,
                  lead=LEAD, states=STATES, sets={})
    saved = {}
    for label, marks in (("circle", MARKS), ("star", HELD_OUT)):
        features = subset(cache, marks)
        acquisition, runs, schedules = [], [], []
        report["sets"][label] = dict(phrases=vocabulary(marks), acquisition=acquisition,
                                      schedules=schedules, runs=runs)
        for seed in SEEDS:
            events = interleave(seed)
            schedule = dict(seed=seed, timing=[timing(events[:n]) for n in CHECKS])
            if full or seed == SEEDS[0]:
                schedule["signals"] = [s for _, _, s in events]
                schedule["pairs_for_audit"] = [p for _, p, _ in events]
            schedules.append(schedule)
            reference = None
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
                    if reference is None:
                        reference = agent.bank.centres
                        links = memories(events, features["filtered"], agent.bank, seed)
                    if not torch.equal(reference, agent.bank.centres):
                        raise AssertionError("Acquisition changed the sensory address order")
                for n in CHECKS:
                    for mode in MODES:
                        bank = trained["shuffled" if mode == "shuffled_reward" else "linked"]
                        access, info = links[n, mode]
                        diag = diagnose(features, bank, access, reverse)
                        records = rollout(features, seed, reverse, Reader(bank, access), True)
                        flips = sum((e["draw"] < probability(e["prior"])) != e["pump"] for e in records)
                        row = dict(seed=seed, reverse=reverse, length=n, mode=mode, **diag, **info,
                                   total=summarize(records), zero_value_flips=flips)
                        if full or example:
                            row["events"] = records
                        if example and n == CHECKS[-1] and mode == "window":
                            for name, state in (("bank", bank.snapshot()), ("access", access.snapshot())):
                                saved.update({f"{label}_{name}_{k}": v for k, v in state.items()})
                        runs.append(row)
    return report, saved


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cache = extract(args)
    report, saved = evaluate(cache, args.full)
    output = args.output / "stream-access.safetensors"
    save_file(saved, str(output))
    for label, marks in (("circle", MARKS), ("star", HELD_OUT)):
        bank, access = restore(load_file(str(output)), label)
        replay = rollout(subset(cache, marks), SEEDS[0], 0, Reader(bank, access), True)
        target = next(r for r in report["sets"][label]["runs"]
                      if r["length"] == CHECKS[-1] and r["mode"] == "window" and
                      r["seed"] == SEEDS[0] and not r["reverse"])
        if replay != target["events"]:
            raise AssertionError("Restored policy changed transfer")
    report.update(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, checkpoint_sha256=digest(args.checkpoint),
                  adapter_sha256=digest(args.adapter), saved_sha256=digest(output))
    if args.local_model:
        report["local_weights_sha256"] = digest(Path(args.local_model) / "model.safetensors")
    path = args.output / "stream-access.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for label, data in report["sets"].items():
        for n in CHECKS:
            for mode in MODES:
                rows = [r for r in data["runs"] if r["mode"] == mode and r["length"] == n]
                print(label, n, mode, sum(r["correct"] for r in rows[::2]),
                      mean(r["total"]["in_range"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=ROOT / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "inner-loop.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
