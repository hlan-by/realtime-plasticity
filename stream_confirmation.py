"""Follow-up on fresh schedules: require agreement between two disjoint intervals."""
import argparse
import json
from pathlib import Path

import torch

from compound_figure import ROOT
from insight_access import COARSE, Reader, diagnose, rollout
from prototype_stream import Agent, HELD_OUT, MARKS, digest, extract, subset
from stream_access import CHECKS, TemporalAccess, interleave, permute, summarize


SEEDS = tuple(range(613, 625))


def confirm(signals, vectors, bank):
    left, right, pooled = TemporalAccess(), TemporalAccess(), TemporalAccess()
    middle = len(signals) // 2
    for i, index in enumerate(signals):
        v = vectors[index]
        pooled.observe(v, bank)
        interval = left if i < middle else right
        interval.observe(v, bank)
    # Each interval has its own new-address order. Compare retrieved original
    # addresses for a vector, never the positions of its two new entries.
    for key, address in list(right.links.items()):
        if left.lookup(right.aliases.centres[key]) != address:
            del right.links[key]
    return pooled, right


def evaluate(cache, full):
    report = dict(seeds=SEEDS, length=CHECKS[-1], sets={})
    for label, marks in (("circle", MARKS), ("star", HELD_OUT)):
        features = subset(cache, marks)
        acquisition, rows = [], []
        report["sets"][label] = dict(acquisition=acquisition, runs=rows)
        for seed in SEEDS:
            events = interleave(seed)
            for reverse in (0, 1):
                agent = Agent("linked", seed, COARSE)
                history = rollout(features, seed, reverse, agent, False)
                item = dict(seed=seed, reverse=reverse, total=summarize(history))
                if full:
                    item["events"] = history
                acquisition.append(item)
                if not reverse:
                    reference = agent.bank.centres
                    direct = [s for _, _, s in events]
                    conditions = {}
                    for prefix, signals in (("", direct), ("permuted_", permute(events, seed))):
                        pooled, agreed = confirm(signals, features["filtered"], agent.bank)
                        conditions[prefix + "pooled"] = pooled
                        conditions[prefix + "agreed"] = agreed
                if not torch.equal(reference, agent.bank.centres):
                    raise AssertionError("Acquisition changed address order")
                for name, access in conditions.items():
                    diag = diagnose(features, agent.bank, access, reverse)
                    records = rollout(features, seed, reverse, Reader(agent.bank, access), True)
                    row = dict(seed=seed, reverse=reverse, mode=name, **diag, total=summarize(records))
                    if full:
                        row["events"] = records
                    rows.append(row)
    return report


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    report = evaluate(extract(args), args.full)
    report.update(checkpoint_sha256=digest(args.checkpoint), adapter_sha256=digest(args.adapter))
    if args.local_model:
        report["local_weights_sha256"] = digest(Path(args.local_model) / "model.safetensors")
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=ROOT / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "inner-loop.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
