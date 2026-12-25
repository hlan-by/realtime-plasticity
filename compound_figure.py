"""Separate recognition of colour-shape pairs from transfer of a learned action."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file, save_file

from closed_loop import (Motor, PHASE_LENGTH, STATES, motor_inputs, play, probe,
                         prompts, schedule, summarize)
from initial_training import Readout, candidate_weights, encode, load_base
from qwen_online import MODEL, REVISION
from trace_probe import digest, identity


ROOT = Path(__file__).parent / "experiments"
SEEDS = tuple(range(301, 313))
ARMS = ("frozen", "batched", "shuffled")
LOW = STATES.index("low, room")
NAMES = {
    "original": ("with a red circle", "with a red square", "with a blue square", "with a blue circle"),
    "reordered": ("marked by a circle in red", "marked by a square in red",
                  "marked by a square in blue", "marked by a circle in blue"),
    "paraphrase": ("bearing a round scarlet mark", "bearing a scarlet mark with four equal sides and four right angles",
                   "bearing an azure mark with four equal sides and four right angles", "bearing a round azure mark"),
}
CONTRASTS = {"colour": (1, 1, -1, -1), "shape": (1, -1, -1, 1), "pair": (1, -1, 1, -1)}


def extract(args):
    tokenizer, base = load_base(args.local_model)
    adapter = Readout(base.config.hidden_size).eval()
    adapter.load_state_dict(load_file(str(args.adapter)))
    saved = load_file(str(args.checkpoint))
    layer = base.model.layers[-1].mlp.down_proj
    indices = saved["rows"][:, None], saved["cols"]
    if not torch.equal(layer.weight[indices], saved["original"]):
        raise ValueError("Incompatible checkpoint")
    layer.weight[indices] = saved["learned"]
    head = candidate_weights("AB", tokenizer, base)
    cache = {"initial": saved["motor"]}
    for name, phrases in NAMES.items():
        hidden = encode(prompts(phrases), tokenizer, base)
        cache[name] = hidden
        cache[name + "_logits"] = adapter(hidden, head)
    return cache

def representations(cache):
    # The primary test needs only one new description and the training mean.
    sets = {}
    for kind in NAMES:
        hidden = cache[kind]
        means = hidden.reshape(len(STATES), 4, 2, -1).mean(2)
        local, prior = motor_inputs(hidden, cache[kind + "_logits"])
        if kind == "original":
            centre = means.mean(1, keepdim=True)
        vectors = F.normalize(means - centre, dim=-1)
        features = F.normalize(F.pad(vectors, (0, 1), value=0.6), dim=-1)
        sets[kind] = features, prior
        if kind != "original":
            sets[kind + "_recentered"] = local, prior
    return sets


def axes(features):
    return {name: F.normalize((features * torch.tensor(signs)[None, :, None]).sum(1), dim=-1)
            for name, signs in CONTRASTS.items()}


def remove(initial, trained, direction):
    change = trained - initial
    return trained - (change * direction).sum(-1, keepdim=True) * direction


def contrast(values, reverse):
    return (1 - 2 * reverse) * sum(v * s for v, s in zip(values, CONTRASTS["pair"], strict=True)) / 2


def measure(features, prior, weights, reverse):
    margins = (prior + (features * weights[:, None, :]).sum(-1))[LOW].tolist()
    chances = probe(features, prior, weights)[LOW]
    return dict(margins=margins, pump=chances, gap=contrast(chances, reverse),
                margin_gap=contrast(margins, reverse))


def episode(view, weights, arm, seed, reverse, transfer=False):
    # The simulator always gives 20 to slots 0 and 2. Swap the slots and
    # the event indices together so both mappings show the same physical cues.
    features, prior = view
    order = [i ^ reverse for i in range(4)]
    motor = Motor(features[:, order], prior[:, order], weights, arm, seed)
    events = [(cue ^ reverse, draw) for cue, draw in schedule(seed + 50000 * transfer)[:PHASE_LENGTH]]
    records, result = play(motor, events, [str(i) for i in order])
    for event in records:
        event["figure"] = event["cue"] ^ reverse
    return records, result


def retrieve(features, prior, initial, references):
    vectors = F.normalize(features[..., :-1], dim=-1)
    similarity = vectors @ references.transpose(-1, -2)
    active = F.one_hot(similarity.argmax(-1), num_classes=4).float()
    # Keep the original action score. Only the four new coefficients per state learn.
    return active, prior + (features * initial[:, None, :]).sum(-1)


class OnlineMotor(Motor):
    """Match one observation against the past mean for its sensor state."""
    def __init__(self, signals, training_mean, prior, initial, references, weights, reverse):
        super().__init__(None, prior, weights, "frozen", 0)
        self.signals = signals
        self.centre = training_mean.clone()
        self.counts = [0] * len(STATES)
        self.initial = initial
        self.references = references
        self.reverse = reverse

    def decision(self, state, cue):
        figure = cue ^ self.reverse
        signal = self.signals[state, figure]
        vector = F.normalize(signal - self.centre[state], dim=0)
        feature = F.normalize(F.pad(vector, (0, 1), value=0.6), dim=0)
        match = int((self.references[state] @ vector).argmax())
        margin = self.prior[state, figure] + feature @ self.initial[state] + self.weights[state, match]
        # Include every observation, even if the robot declines the portion.
        previous = self.counts[state]
        self.counts[state] += 1
        self.centre[state].lerp_(signal, 1 / self.counts[state])
        return dict(margin=float(margin), figure=figure, match=match, previous=previous)


def online_trial(cache, references, weights, seed, reverse, name, keep):
    def signals(kind):
        return cache[kind].reshape(len(STATES), 4, 2, -1).mean(2)
    # Use the logit contrast only. No test-set mean enters the motor.
    logits = cache[name + "_logits"]
    gap = (logits[:, 0] - logits[:, 1]).reshape(len(STATES), 4, 2)
    prior = (gap[..., 0] - gap[..., 1]) / 2
    motor = OnlineMotor(signals(name), signals("original").mean(1), prior,
                        cache["initial"], references, weights, reverse)
    events = [(cue ^ reverse, draw) for cue, draw in schedule(seed + 50000)[:PHASE_LENGTH]]
    records, _ = play(motor, events)
    summary = summarize(records)
    summary["correct"] = sum(e["match"] == e["figure"] for e in records)
    summary["confusion"] = [[sum(e["figure"] == i and e["match"] == j for e in records)
                             for j in range(4)] for i in range(4)]
    if keep:
        summary["events"] = records
    return summary


def evaluate(cache, full):
    views = representations(cache)
    initial = cache["initial"]
    original = views["original"][0]
    references = F.normalize(original[..., :-1], dim=-1)
    directions = axes(original)
    diagnostics = {}
    for kind, (features, _) in views.items():
        vectors = F.normalize(features[..., :-1], dim=-1)
        gaps = identity(vectors[None], references)[0]
        overlap = {name: (directions[name] * axis).sum(-1).tolist()
                   for name, axis in axes(features).items()}
        diagnostics[kind] = dict(identity=gaps.tolist(), correct=int((gaps > 0).sum()),
                                 similarity=(vectors @ references.transpose(-1, -2)).tolist(),
                                 alignment=overlap)
    memory = {kind: retrieve(*view, initial, references) for kind, view in views.items()}
    snapshot = {"references": references, "initial": initial, **directions}
    runs = []
    for mode, inputs, start in (("linear", views, initial), ("memory", memory, torch.zeros(len(STATES), 4))):
        runs.extend(series(mode, inputs, start, snapshot, full, cache))
    return dict(phrases=NAMES, states=STATES, contrasts=CONTRASTS, seeds=SEEDS,
                diagnostics=diagnostics, runs=runs), snapshot


def series(mode, views, initial, snapshot, full, cache):
    directions = axes(views["original"][0])
    for seed in SEEDS:
        for reverse in (0, 1):
            for arm in ARMS:
                training, weights = episode(views["original"], initial, arm, seed, reverse)
                example = seed == SEEDS[0] and arm == "batched" and not reverse
                if example:
                    snapshot[mode] = weights
                row = dict(mode=mode, seed=seed, reverse=reverse, arm=arm, train=summarize(training), views={})
                if full or example:
                    row["events"] = training
                interventions = {key: remove(initial, weights, direction)
                                 for key, direction in directions.items()}
                for kind, view in views.items():
                    result = measure(*view, weights, reverse)
                    result["removed"] = {key: measure(*view, w, reverse)["gap"]
                                         for key, w in interventions.items()}
                    if mode == "memory":
                        # Exchange the two shapes within each colour after retrieval.
                        swapped = weights[:, [1, 0, 3, 2]]
                        result["swapped_gap"] = measure(*view, swapped, reverse)["gap"]
                    test, after = episode(view, weights, "frozen", seed, reverse, transfer=True)
                    if not torch.equal(after, weights):
                        raise AssertionError("Transfer changed the readout")
                    result["transfer"] = summarize(test)
                    if full or example:
                        result["events"] = test
                    row["views"][kind] = result
                if mode == "memory":
                    row["online"] = {name: online_trial(cache, snapshot["references"], weights, seed,
                                                       reverse, name, full or example)
                                     for name in ("reordered", "paraphrase")}
                yield row


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cache = extract(args)
    report, snapshot = evaluate(cache, args.full)
    output = args.output / "compound-figure.safetensors"
    save_file(snapshot, str(output))
    report.update(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, checkpoint_sha256=digest(args.checkpoint),
                  adapter_sha256=digest(args.adapter), saved_sha256=digest(output))
    if args.local_model:
        report["local_weights_sha256"] = digest(Path(args.local_model) / "model.safetensors")
    path = args.output / "compound-figure.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for kind, diag in report["diagnostics"].items():
        for mode in ("linear", "memory"):
            matching = [r for r in report["runs"] if r["mode"] == mode]
            print(kind, diag["correct"], mode, {arm: mean(r["views"][kind]["gap"]
                  for r in matching if r["arm"] == arm) for arm in ARMS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=ROOT / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "inner-loop.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
