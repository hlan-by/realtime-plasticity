"""Learn how a remembered outcome and the preceding background enter pump decisions."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

import torch
import transformers
from safetensors.torch import load_file, save_file

from closed_loop import (DELAY, NOVEL, PHASE_LENGTH, SEEDS, STATES, feedback_order, motor_inputs,
                         play, probability, prompts, schedule, summarize)
from initial_training import Readout, load_base
from inner_loop import AdaptiveMotor, Projection, checkpoint, restore
from plastic_growth import capture
from qwen_online import MODEL, REVISION


TRANSFER_NAMES = ("D9", "J3", "V7", "X5")
CONDITIONS = ("joint", "memory", "relative", "free", "batched", "shuffled")
RATE = 0.1
TONE_RATE = 0.125
RECALL_RATE = 0.5
SCALE = 14
LIMIT = 2.


def bounded(value, limit):
    return max(-limit, min(limit, value))


class Experience:
    def __init__(self, condition, seed, gains=(0., 0.), learning=True):
        self.condition = condition
        self.learning = learning
        self.random = random.Random(seed + 20000)
        self.gains = gains
        self.background = 0.
        self.memory = {}
        self.batch = []

    def correction(self, memory, background):
        if memory is None:
            return 0.
        recall_gain, tone_gain = self.gains
        return recall_gain * memory + tone_gain * background

    def decision(self, state, cue, base_margin):
        memory = self.memory.get((state, cue))
        offset = self.correction(memory, self.background)
        return dict(memory=memory, background=self.background, gains=self.gains,
                    bare_margin=base_margin, margin=base_margin + offset,
                    contrast=None if memory is None else memory - self.background)

    def observe(self, event, tick):
        self.batch.append(event)
        if self.condition not in ("batched", "shuffled") or len(self.batch) == 4:
            self.release(tick)

    def release(self, tick):
        order = range(len(self.batch))
        if self.condition == "shuffled":
            order = feedback_order(len(self.batch), self.random)
        for event, index in zip(self.batch, order):
            source = self.batch[index]
            value = bounded(source["reward"] / SCALE, 1.)
            if self.learning and event["memory"] is not None and self.condition != "joint":
                self.learn(event, value)
            key = event["state"], event["cue"]
            previous = self.memory.get(key, value)
            self.memory[key] = previous + RECALL_RATE * (value - previous)
            self.background += TONE_RATE * (value - self.background)
            event.update(affect_source=source["tick"], affect_tick=tick, observed_value=value,
                         new_background=self.background, new_memory=self.memory[key], new_gains=self.gains)
        self.batch.clear()

    def learn(self, event, value):
        memory, tone = event["memory"], event["background"]
        prediction = event["margin"] - event["bare_margin"]
        step = RATE * (value - prediction)
        recall_gain, tone_gain = self.gains
        if self.condition == "relative":
            recall_gain = bounded(recall_gain + step * (memory - tone), LIMIT)
            self.gains = recall_gain, -recall_gain
        else:
            recall_gain = bounded(recall_gain + step * memory, LIMIT)
            if self.condition != "memory":
                tone_gain = bounded(tone_gain + step * tone, LIMIT)
            self.gains = recall_gain, tone_gain


class BackgroundMotor(AdaptiveMotor):
    def __init__(self, projection, condition, seed):
        super().__init__(projection, "joint", seed)
        self.experience = Experience(condition, seed)

    def decision(self, state, cue):
        return self.experience.decision(state, cue, self.margin(state, cue))

    def observe(self, event, tick):
        super().observe(event, tick)
        self.experience.observe(event, tick)

    def transfer(self, cached, seed):
        projection = self.projection
        projected = projection.layer(cached["x"])
        hidden = projection.norm(cached["residual"] + projected)
        logits = projection.adapter(hidden, projection.head)
        self.features, self.prior = motor_inputs(hidden, logits)
        self.arm = "frozen"
        self.version = 0
        self.experience = Experience("free", seed, self.experience.gains, learning=False)


def intervention(motor, records):
    experience = motor.experience
    tones = sorted(event["background"] for event in records)
    low, high = tones[len(tones) // 4], tones[3 * len(tones) // 4]
    state, cue = STATES.index("low, room"), NOVEL.index("B6")
    memory = experience.memory.get((state, cue))
    margin = motor.margin(state, cue)
    probabilities = [probability(margin + experience.correction(memory, tone)) for tone in (low, high)]
    changes = 0
    for event in records:
        recall_gain = event["gains"][0]
        ablated = event["bare_margin"] + recall_gain * (event["memory"] or 0.)
        changes += (event["draw"] < probability(ablated)) != event["pump"]
    return dict(low=low, high=high, memory=memory, bare_margin=margin,
                p_low=probabilities[0], p_high=probabilities[1], zero_tone_flips=changes)


def episode(motor, events, names):
    records, _ = play(motor, events, names)
    motor.experience.release(len(events) - 1 + DELAY)
    if motor.traces:
        raise RuntimeError("Missing consequences")
    return records


def snapshot(motor):
    experience = motor.experience
    memory = [[experience.memory.get((state, cue)) for cue in range(len(NOVEL))]
              for state in range(len(STATES))]
    return dict(memory=memory, background=experience.background, gains=experience.gains)


def transfer_trial(motor, transfer_inputs, seed):
    motor.transfer(transfer_inputs, seed)
    events = schedule(seed + 50000)[:PHASE_LENGTH]
    return episode(motor, events, TRANSFER_NAMES)


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    tokenizer, base = load_base(args.local_model)
    adapter = Readout(base.config.hidden_size).eval()
    adapter.load_state_dict(load_file(str(args.adapter)))
    projection = Projection(base, tokenizer, adapter)
    transfer_inputs = capture(base, tokenizer, prompts(TRANSFER_NAMES))
    if args.replay:
        saved = load_file(str(args.replay))
        motor = BackgroundMotor(projection, "free", SEEDS[0])
        motor.weights = restore(projection, saved)
        motor.experience.gains = tuple(saved["gains"].tolist())
        records = transfer_trial(motor, transfer_inputs, SEEDS[0])
        print(json.dumps(records if args.full else summarize(records)))
        return
    report = dict(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, cues=NOVEL, transfer_cues=TRANSFER_NAMES,
                  states=STATES, scale=SCALE, rate=RATE, limit=LIMIT, tone_rate=TONE_RATE,
                  recall_rate=RECALL_RATE, adapter_sha256=hashlib.sha256(args.adapter.read_bytes()).hexdigest(),
                  runs=[])
    if args.local_model:
        with (Path(args.local_model) / "model.safetensors").open("rb") as stream:
            report["local_weights_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        events = schedule(seed)
        for condition in CONDITIONS:
            projection.write(projection.start)
            motor = BackgroundMotor(projection, condition, seed)
            records = episode(motor, events, NOVEL)
            entry = dict(seed=seed, condition=condition, total=summarize(records),
                         final=snapshot(motor), intervention=intervention(motor, records))
            example = condition == "free" and seed == SEEDS[0]
            if example:
                weights = checkpoint(projection, motor.weights)
                weights["gains"] = torch.tensor(motor.experience.gains, dtype=torch.float64)
                path = args.output / "affect-background.safetensors"
                save_file(weights, str(path))
                report["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            transfer = transfer_trial(motor, transfer_inputs, seed)
            entry["transfer"] = summarize(transfer)
            if args.full or example:
                entry.update(events=records, transfer_events=transfer)
            report["runs"].append(entry)
    output = args.output / "affect-background.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for condition in CONDITIONS:
        group = [row for row in report["runs"] if row["condition"] == condition]
        print(condition, [(key, round(mean(row[key]["in_range"] for row in group), 2))
                          for key in ("total", "transfer")],
              "gain", round(mean(row["final"]["gains"][1] for row in group), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path,
                        default=Path(__file__).parent / "experiments/initial-linked.safetensors")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
