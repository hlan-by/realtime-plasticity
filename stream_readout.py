"""Delayed outcome learning on a bounded motor readout of frozen Qwen features."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file, save_file

from affect_choice import NOVEL, payoff, permutations, prompt
from initial_training import Readout, candidate_weights, encode, load_base
from qwen_online import MODEL, REVISION

BLOCKS = 12
STEP = 0.6
CAP = 8.0
SEEDS = (11, 23, 47)
ARMS = ("frozen", "shuffled", "linked")


def input_rows():
    return [dict(figure=name, pump_label=label, energy=30, tank=48, fee=6, memory="unknown")
            for name in NOVEL for label in "AB"]


def yield_units(phase, cue):
    rich = cue in (0, 2)
    if phase == 1 and cue < 2:
        rich = not rich
    return 20 if rich else 2


def schedule(seed):
    rng = random.Random(seed)
    blocks = []
    for phase in range(2):
        for number in range(BLOCKS):
            cues = [0, 1, 2, 3] if phase == 0 else [0, 0, 1, 1]
            # In acquisition the mapping alternates per cue. In reversal both
            # mappings of each cue occur in each block.
            labels = [(number + i) % 2 for i in range(4)]
            order = list(zip(cues, labels))
            rng.shuffle(order)
            events = []
            start = 7 * len(blocks)
            for i, (cue, label) in enumerate(order):
                value = payoff(NOVEL[cue], yield_units(phase, cue), 30, 48, 6)
                events.append(dict(id=4*len(blocks)+i, row=2*cue+label, payoff=value,
                                   tick=start+i, due=start+i+3))
            perm = rng.choice(permutations([e["payoff"] for e in events]))
            blocks.append(dict(phase=phase, events=events, release=start+6,
                               shuffled_ids=[events[i]["id"] for i in perm]))
    return blocks


def margins(features, prior, weight):
    # Positive means pump for either physical assignment of the answer letters.
    return prior + features @ weight


def update(weight, trace, feedback):
    proposed = weight + (STEP if feedback > 0 else -STEP) * trace
    length = float(proposed.norm())
    clipped = length > CAP
    return (proposed * (CAP / length) if clipped else proposed), clipped


def simulate(blocks, features, prior, arm):
    weight = torch.zeros_like(features[0])
    records, step_us = [], []
    for block in blocks:
        before = margins(features, prior, weight)
        events = block["events"]
        measured = {e["id"]: e["payoff"] for e in events}
        ids = block["shuffled_ids"] if arm == "shuffled" else [e["id"] for e in events]
        changes = []
        for e, source in zip(events, ids):
            row = e["row"]
            previous = float(margins(features[row], prior[row], weight))
            clipped = False
            if arm != "frozen":
                start = perf_counter()
                weight, clipped = update(weight, features[row], measured[source])
                step_us.append((perf_counter() - start) * 1e6)
            current = float(margins(features[row], prior[row], weight))
            changes.append(dict(id=e["id"], source=source, before=previous,
                                after=current, clipped=clipped))
        records.append(dict(before=before.tolist(), updates=changes,
                            after=margins(features, prior, weight).tolist(),
                            weight_norm=float(weight.norm())))
    return records, weight, median(step_us) if step_us else None


@torch.no_grad()
def experiment(local_model, adapter_path, output=None, replay=None):
    torch.set_num_threads(2)
    tok, base = load_base(local_model)
    adapter = Readout(base.config.hidden_size).eval()
    adapter.load_state_dict(load_file(str(adapter_path)))
    rows = input_rows()
    prompts = [prompt(row) for row in rows]
    start = perf_counter()
    hidden = encode(prompts, tok, base)
    encode_seconds = perf_counter() - start
    logits = adapter(hidden, candidate_weights("AB", tok, base))
    mapping = torch.tensor([1, -1] * len(NOVEL))
    prior = (logits[:, 0] - logits[:, 1]) * mapping
    by_mapping = hidden.reshape(len(NOVEL), 2, -1)
    if replay:
        saved = load_file(str(replay))
        features = F.normalize((by_mapping - saved["centers"]).reshape_as(hidden), dim=1)
        scores = margins(features, prior, saved["weight"]).tolist()
        return [dict(**row, margin=score, pump=score > 0 or
                     (score == 0 and row["pump_label"] == "A"))
                for row, score in zip(rows, scores)]
    centers = by_mapping.mean(dim=0)
    features = F.normalize((by_mapping - centers).reshape_as(hidden), dim=1)
    report = dict(model=MODEL, revision=REVISION if not local_model else None,
                  adapter_sha256=hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
                  torch=torch.__version__, transformers=transformers.__version__, cpu_threads=2,
                  phase_blocks=BLOCKS, step=STEP, cap=CAP, prompts=prompts,
                  prior=prior.tolist(), gram=(features @ features.T).tolist(),
                  encode_seconds=encode_seconds, width=len(features[0]), runs=[])
    if local_model:
        with (Path(local_model) / "model.safetensors").open("rb") as stream:
            report["local_weights_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    output.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        blocks = schedule(seed)
        run = dict(seed=seed, blocks=blocks, arms={})
        for arm in ARMS:
            records, weight, elapsed = simulate(blocks, features, prior, arm)
            run["arms"][arm] = dict(records=records, median_update_us=elapsed)
            if arm == "linked" and seed == SEEDS[0]:
                path = output / "stream-readout.safetensors"
                save_file(dict(weight=weight, centers=centers), str(path))
                report["readout_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report["runs"].append(run)
    (output / "stream-cpu.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path,
                        default=Path(__file__).parent / "experiments/initial-linked.safetensors")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--replay", type=Path, help="Score eight probes with a saved motor readout.")
    args = parser.parse_args()
    result = experiment(args.local_model, args.adapter, args.output, args.replay)
    if result is not None:
        print(json.dumps(result, indent=2))
