"""Screen individual final-projection weights for cue and appraisal contrasts."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as functional
import transformers
from safetensors.torch import load_file

from closed_loop import NOVEL, STATES, motor_inputs, prompts, rollout, schedule
from initial_training import Readout, candidate_weights, encode, load_base
from plastic_growth import capture
from qwen_online import MODEL, REVISION


TASKS = ("identity", "need", "memory", "background")
CONTEXTS = (None, (4, 0), (-4, 0), (4, 8))
TARGET = NOVEL.index("B6")
SIZE = 8
CONTROLS = 64


def stimuli(template):
    texts = []
    for history in CONTEXTS:
        for state in STATES:
            for name in NOVEL:
                for first, second in (("pump", "stop"), ("stop", "pump")):
                    if template == "confirmation":
                        prefix = f"Current cartridge: {name}. Sensor readings: {state}. "
                        if history:
                            prefix += f"Payoff last time: {history[0]:+d}. Average payoff so far: {history[1]:+d}. "
                    elif template == "transfer":
                        prefix = f"Reserve and tank: {state}. Cartridge label: {name}. "
                        if history:
                            prefix += f"Last gain for this cartridge: {history[0]:+d}. Recent average: {history[1]:+d}. "
                    else:
                        prefix = f"Cartridge {name}. Reserve and tank: {state}. "
                        if history:
                            prefix += f"Previous payoff: {history[0]:+d}. Background payoff: {history[1]:+d}. "
                    texts.append(prefix + f"A: {first}. B: {second}. Answer:")
    return texts


def cue_vectors(hidden):
    grouped = hidden.reshape(-1, len(CONTEXTS), len(STATES), len(NOVEL), 2, hidden.shape[-1])
    means = grouped.mean(dim=-2)
    return functional.normalize(means - means.mean(dim=3, keepdim=True), dim=-1)


def prototypes(original):
    plain = cue_vectors(original)[0, 0]
    return functional.normalize(plain.sum(dim=0, keepdim=True) - plain, dim=-1)


def identity_scores(vectors, references):
    similarity = vectors[:, 0] @ references.transpose(-1, -2)
    same = similarity.diagonal(dim1=-2, dim2=-1)
    mask = torch.eye(len(NOVEL), dtype=torch.bool)
    rival = similarity.masked_fill(mask, -torch.inf).amax(dim=-1)
    return same - rival


def contrasts(gaps, pump):
    plain, good, bad, higher = pump.unbind(dim=1)
    return torch.stack((gaps.mean(dim=1), plain[:, 2] - plain[:, 0],
                        good[:, 2] - bad[:, 2], good[:, 2] - higher[:, 2]), dim=1)


def specificity(loss):
    others = [index for index in range(len(NOVEL)) if index != TARGET]
    return loss[..., TARGET] - loss[..., others].abs().mean(dim=-1)


def matched_groups(values, selected, generator):
    width = values.shape[1]
    flat = values.flatten().abs().tolist()
    pools = []
    for index in selected:
        choices = [other for other in range(index % width, len(flat), width) if other not in selected]
        pools.append(sorted(choices, key=lambda other: abs(flat[index] - flat[other])))
    groups = []
    for _ in range(CONTROLS):
        chosen = []
        for pool in pools:
            available = [other for other in pool if other not in chosen]
            chosen.append(generator.choice(available[:8]))
        groups.append(chosen)
    return groups


class Screen:
    def __init__(self, base, tokenizer, adapter, saved, texts):
        self.layer = base.model.layers[-1].mlp.down_proj
        self.norm = base.model.norm
        self.adapter = adapter
        self.head = candidate_weights("AB", tokenizer, base)
        self.rows, self.cols = saved["rows"], saved["cols"]
        self.values = saved["learned"]
        self.original = saved["original"]
        self.motor = saved["motor"]
        cached = capture(base, tokenizer, texts)
        self.inputs = cached["x"][:, self.cols]
        self.pre_norm = cached["residual"] + self.layer(cached["x"])

    def hidden(self, groups, revert=False):
        altered = self.pre_norm.expand(len(groups), -1, -1).clone()
        if groups[0]:
            indices = torch.tensor(groups)
            rows, cols = indices // len(self.cols), indices % len(self.cols)
            removed = self.values - self.original if revert else self.values
            change = self.inputs.T[cols] * removed[rows, cols, None]
            destinations = self.rows[rows].unsqueeze(-1).expand_as(change)
            altered.transpose(1, 2).scatter_add_(1, destinations, -change)
        return self.norm(altered)

    def measure(self, hidden, references, motor):
        vectors = cue_vectors(hidden)
        gaps = identity_scores(vectors, references)
        features = functional.normalize(functional.pad(vectors, (0, 1), value=0.6), dim=-1)
        logits = self.adapter(hidden, self.head)
        difference = (logits[..., 0] - logits[..., 1]).reshape(*vectors.shape[:-1], 2)
        prior = (difference[..., 0] - difference[..., 1]) / 2
        scores = prior + (features * motor[:, None, :]).sum(dim=-1)
        pump = 0.05 + 0.9 * scores.sigmoid()
        return contrasts(gaps, pump), gaps, pump

    def evaluate(self, groups, references, motor):
        results = []
        for start in range(0, len(groups), 16):
            hidden = self.hidden(groups[start:start + 16])
            results.append(self.measure(hidden, references, motor)[0])
        return torch.cat(results)

    def coordinates(self, index):
        row, col = divmod(index, len(self.cols))
        return dict(row=int(self.rows[row]), col=int(self.cols[col]), weight=float(self.values[row, col]),
                    original=float(self.original[row, col]))


def baseline(screen, references, motor):
    scores, gaps, pump = screen.measure(screen.hidden([[]]), references, motor)
    return dict(scores=scores[0].tolist(), identity_gaps=gaps[0].tolist(), pump=pump[0].tolist())


def test_group(screen, references, selected, controls, intact):
    scores, gaps, pump = screen.measure(screen.hidden([selected]), references, screen.motor)
    losses = torch.tensor(intact["scores"]) - scores[0]
    reverted = screen.measure(screen.hidden([selected], revert=True), references, screen.motor)[0]
    control_scores = screen.evaluate(controls, references, screen.motor)
    control_losses = torch.tensor(intact["scores"]) - control_scores
    return dict(loss=losses.tolist(), specificity=specificity(losses).tolist(),
                revert_loss=(torch.tensor(intact["scores"]) - reverted[0]).tolist(),
                identity_gaps=gaps[0].tolist(), pump=pump[0].tolist(),
                control_specificity=specificity(control_losses).tolist())


def confirm_edges(screen, references, finalists):
    intact = baseline(screen, references, screen.motor)
    result = dict(baseline=intact, edges={})
    for task_index, (task, index) in enumerate(zip(TASKS, finalists)):
        width = len(screen.cols)
        column = list(range(index % width, screen.values.numel(), width))
        groups = [[other] for other in column]
        losses = torch.tensor(intact["scores"]) - screen.evaluate(groups, references, screen.motor)
        values = specificity(losses)[:, task_index]
        row = index // width
        reverted = screen.hidden([[index]], revert=True)
        reverted_scores = screen.measure(reverted, references, screen.motor)[0][0]
        result["edges"][task] = dict(**screen.coordinates(index), loss=losses[row].tolist(),
                                    revert_loss=(torch.tensor(intact["scores"]) - reverted_scores).tolist(),
                                    specificity=float(values[row]), column_scores=values.tolist(),
                                    rank=1 + int((values > values[row]).sum()))
    return result


def verify_mask(base, tokenizer, screen, references, selected, texts):
    positions = [screen.coordinates(index) for index in selected]
    rows = [item["row"] for item in positions]
    cols = [item["col"] for item in positions]
    expected = screen.hidden([selected])[0]
    original = screen.layer.weight[rows, cols].clone()
    try:
        screen.layer.weight[rows, cols] = 0
        actual = encode(texts, tokenizer, base)
    finally:
        screen.layer.weight[rows, cols] = original
    if not torch.equal(screen.layer.weight[rows, cols], original):
        raise RuntimeError("Failed to restore the tested weights")
    expected_scores = screen.measure(expected[None], references, screen.motor)[0]
    actual_scores = screen.measure(actual[None], references, screen.motor)[0]
    torch.testing.assert_close(actual_scores, expected_scores, rtol=0, atol=0.0001)
    return float((actual_scores - expected_scores).abs().max())


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    tokenizer, base = load_base(args.local_model)
    adapter = Readout(base.config.hidden_size).eval()
    adapter.load_state_dict(load_file(str(args.adapter)))
    saved = load_file(str(args.checkpoint))
    projection = base.model.layers[-1].mlp.down_proj.weight
    coordinates = saved["rows"][:, None], saved["cols"]
    if not torch.equal(projection[coordinates], saved["original"]):
        raise ValueError("Different base projection")
    projection[coordinates] = saved["learned"]
    discovery, transfer = stimuli("discovery"), stimuli("transfer")
    if discovery[:32] != prompts():
        raise ValueError("Incompatible prompt order")
    training = Screen(base, tokenizer, adapter, saved, discovery)
    references = prototypes(training.hidden([[]]))
    original = baseline(training, references, training.motor)
    singles = [[index] for index in range(training.values.numel())]
    losses = torch.tensor(original["scores"]) - training.evaluate(singles, references, training.motor)
    ranks = specificity(losses)
    selections = ranks.topk(SIZE, dim=0).indices.T.tolist()
    held = Screen(base, tokenizer, adapter, saved, transfer)
    held_original = baseline(held, references, held.motor)
    report = dict(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, target=NOVEL[TARGET], names=NOVEL, states=STATES,
                  contexts=CONTEXTS, tasks=TASKS, layer=len(base.model.layers)-1,
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  adapter_sha256=hashlib.sha256(args.adapter.read_bytes()).hexdigest(),
                  discovery=original, transfer=held_original, groups={})
    if args.local_model:
        with (Path(args.local_model) / "model.safetensors").open("rb") as stream:
            report["local_weights_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    generator = random.Random(101)
    finalists = []
    for task_index, (task, selected) in enumerate(zip(TASKS, selections)):
        controls = matched_groups(training.values, selected, generator)
        edges = [dict(**training.coordinates(index), discovery_loss=losses[index].tolist())
                 for index in selected]
        held_loss = torch.tensor(held_original["scores"]) - held.evaluate(
            [[index] for index in selected], references, held.motor)
        for edge, loss in zip(edges, held_loss):
            edge["transfer_loss"] = loss.tolist()
        worst = torch.minimum(ranks[selected, task_index], specificity(held_loss)[:, task_index])
        finalists.append(selected[int(worst.argmax())])
        result = dict(edges=edges, discovery=test_group(training, references, selected, controls, original),
                      transfer=test_group(held, references, selected, controls, held_original))
        report["groups"][task] = result
        print(task, result["transfer"]["specificity"], flush=True)
    plain = training.hidden([[]])[0, :32]
    features, prior = motor_inputs(plain, adapter(plain, training.head))
    report["motor_controls"] = {}
    for arm in ("frozen", "batched", "shuffled"):
        _, motor = rollout(features, prior, torch.zeros_like(training.motor), arm, 11, schedule(11))
        initial = baseline(held, references, motor)
        masked = held.evaluate(selections, references, motor)
        report["motor_controls"][arm] = dict(baseline=initial, loss=(torch.tensor(initial["scores"]) - masked).tolist())
    third = stimuli("confirmation")
    confirmation = Screen(base, tokenizer, adapter, saved, third)
    report["confirmation"] = confirm_edges(confirmation, references, finalists)
    report["live_max_error"] = verify_mask(base, tokenizer, confirmation, references,
                                          sorted(set(finalists)), third)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    experiments = Path(__file__).parent / "experiments"
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=experiments / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=experiments / "inner-loop.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
