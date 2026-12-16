"""Localize cue-specific need effects in the trained motor rows."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from safetensors.torch import load_file

from closed_loop import NOVEL, STATES, motor_inputs
from figure_probe import CONTROLS, SIZE, TARGET, specificity, stimuli
from initial_training import Readout, candidate_weights, encode, load_base


def evaluate(features, prior, motor, groups):
    weights = motor.expand(len(groups), -1, -1).clone()
    batch = [number for number, group in enumerate(groups) for _ in group]
    indices = [index for group in groups for index in group]
    if indices:
        weights.flatten(1)[batch, indices] = 0
    margins = prior + (features.unsqueeze(0) * weights.unsqueeze(2)).sum(-1)
    return 0.05 + 0.9 * margins.sigmoid()


def need(probabilities):
    return probabilities[:, 2] - probabilities[:, 0]


def matched(motor, selected):
    generator = random.Random(101)
    width = motor.shape[1]
    magnitudes = motor.abs().flatten().tolist()
    result = []
    for _ in range(CONTROLS):
        chosen = []
        for index in selected:
            start = index // width * width
            available = [other for other in range(start, start + width - 1)
                         if other not in selected and other not in chosen]
            ranked = sorted(available, key=lambda other: abs(magnitudes[other] - magnitudes[index]))
            chosen.append(generator.choice(ranked[:16]))
        result.append(chosen)
    return result


def measure(features, prior, motor, selected, controls):
    intact = evaluate(features, prior, motor, [[]])
    groups = [selected] + [[index] for index in selected] + controls
    masked = evaluate(features, prior, motor, groups)
    loss = need(intact) - need(masked)
    scores = specificity(loss)
    return dict(intact=intact[0].tolist(), masked=masked[0].tolist(), loss=loss[0].tolist(),
                specificity=float(scores[0]), individual_loss=loss[1:1+SIZE].tolist(),
                control_specificity=scores[1+SIZE:].tolist())


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    tokenizer, base = load_base(args.local_model)
    adapter = Readout(base.config.hidden_size).eval()
    adapter.load_state_dict(load_file(str(args.adapter)))
    head = candidate_weights("AB", tokenizer, base)
    saved = load_file(str(args.checkpoint))
    projection = base.model.layers[-1].mlp.down_proj.weight
    coordinates = saved["rows"][:, None], saved["cols"]
    if not torch.equal(projection[coordinates], saved["original"]):
        raise ValueError("Different base projection")
    projection[coordinates] = saved["learned"]
    motor = saved["motor"]
    width = motor.shape[1]
    candidates = [state * width + col for state in (0, 2) for col in range(width - 1)]
    report = dict(target=NOVEL[TARGET], names=NOVEL, states=STATES, templates={},
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  adapter_sha256=hashlib.sha256(args.adapter.read_bytes()).hexdigest())
    for template in ("discovery", "transfer", "confirmation"):
        texts = stimuli(template)[:len(STATES) * len(NOVEL) * 2]
        hidden = encode(texts, tokenizer, base)
        features, prior = motor_inputs(hidden, adapter(hidden, head))
        if template == "discovery":
            intact = evaluate(features, prior, motor, [[]])
            masked = evaluate(features, prior, motor, [[index] for index in candidates])
            ranks = specificity(need(intact) - need(masked))
            selected = [candidates[index] for index in ranks.topk(SIZE).indices.tolist()]
            controls = matched(motor, selected)
            report["edges"] = [dict(state=index // width, col=index % width,
                                    weight=float(motor.flatten()[index])) for index in selected]
        report["templates"][template] = measure(features, prior, motor, selected, controls)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    experiments = Path(__file__).parent / "experiments"
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=experiments / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=experiments / "inner-loop.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
