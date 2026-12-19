"""A continuing body, sampled motor decisions and delayed pump feedback."""
import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as functional
import transformers
from safetensors.torch import load_file, save_file

from affect_choice import NOVEL
from hormones import HormoneState
from initial_training import Readout, candidate_weights, encode, load_base
from organism import Action
from qwen_online import MODEL, REVISION
from robot_feeding import Cartridge, Consumption, PumpRobot
from stream_readout import CAP, STEP, yield_units


DELAY = 3
DRAIN = 3
FEE = 6
VOLUME = 12
PHASE_LENGTH = 192
SEEDS = (11, 23, 47, 53, 61, 71, 83, 97, 101, 109, 127, 139)
ARMS = ("frozen", "linked", "neutral", "batched", "shuffled")
DRIVE = Consumption()
STATES = ("adequate, room", "adequate, crowded", "low, room", "low, crowded")


def state_index(body):
    low = DRIVE.deviation("energy", body.energy).shortage > 0
    crowded = DRIVE.deviation("tank", body.tank + VOLUME).excess > 0
    return 2 * int(low) + int(crowded)


@dataclass(frozen=True)
class Sensors:
    energy: int
    tank: int

    def modulation(self):
        shortage = min(1., DRIVE.deviation("energy", self.energy).shortage / 20)
        stress = min(1., DRIVE.deviation("tank", self.tank).excess / 14)
        return HormoneState(levels=(("h088", shortage), ("h055", stress)),
                            gains=((0, 1 + 0.5 * shortage, 1 + 0.25 * stress),))


def prompts(names=NOVEL):
    return [
        f"Cartridge {name}. Reserve and tank: {state}. "
        f"A: {first}. B: {second}. Answer:"
        for state in STATES for name in names
        for first, second in (("pump", "stop"), ("stop", "pump"))
    ]


@torch.no_grad()
def representations(local_model, adapter_path):
    tokenizer, base = load_base(local_model)
    adapter = Readout(base.config.hidden_size).eval()
    adapter.load_state_dict(load_file(str(adapter_path)))
    hidden = encode(prompts(), tokenizer, base)
    logits = adapter(hidden, candidate_weights("AB", tokenizer, base))
    return motor_inputs(hidden, logits)


def motor_inputs(hidden, logits):
    grouped = hidden.reshape(len(STATES), len(NOVEL), 2, -1).mean(dim=2)
    centered = functional.normalize(grouped - grouped.mean(dim=1, keepdim=True), dim=-1)
    features = functional.normalize(functional.pad(centered, (0, 1), value=0.6), dim=-1)
    contrast = (logits[:, 0] - logits[:, 1]).reshape(len(STATES), len(NOVEL), 2)
    prior = (contrast[:, :, 0] - contrast[:, :, 1]) / 2
    return features, prior


def schedule(seed):
    generator = random.Random(seed)
    events = []
    for _ in range(2 * PHASE_LENGTH // len(NOVEL)):
        order = list(range(len(NOVEL)))
        generator.shuffle(order)
        events.extend((cue, generator.random()) for cue in order)
    return events


def probability(margin):
    return 0.05 + 0.9 / (1 + math.exp(-margin))


def feedback_order(size, generator):
    order = list(range(size))
    if size > 1:
        while any(index == source for index, source in enumerate(order)):
            generator.shuffle(order)
    return order


class Motor:
    def __init__(self, features, prior, initial, arm, seed):
        self.features = features
        self.prior = prior
        self.weights = initial.clone()
        self.arm = arm
        self.generator = random.Random(seed + 10000)
        self.version = 0
        self.batch = []

    def margin(self, state, cue):
        return float(self.prior[state, cue] + self.features[state, cue] @ self.weights[state])

    def decision(self, state, cue):
        return dict(margin=self.margin(state, cue))

    def remember(self, event):
        """Static features are already identified by the recorded state and cue."""

    def adjust(self, state, trace, delta):
        proposed = self.weights[state] + delta * trace
        self.weights[state] = proposed / max(1., float(proposed.norm()) / CAP)

    def observe(self, event, tick):
        if self.arm == "frozen":
            return
        self.batch.append(event)
        if self.arm not in ("batched", "shuffled") or len(self.batch) == 4:
            self.release(tick)

    def release(self, tick):
        order = range(len(self.batch))
        if self.arm == "shuffled":
            order = feedback_order(len(self.batch), self.generator)
        for event, index in zip(self.batch, order):
            source = self.batch[index]
            state, cue = event["state"], event["cue"]
            snapshot = Sensors(event["energy"], event["tank"]).modulation()
            strengthen, weaken = snapshot.rates([0], STEP, STEP)
            positive = source["reward"] > 0
            rate = STEP if self.arm == "neutral" else float(strengthen[0] if positive else weaken[0])
            before = self.margin(state, cue)
            if source["reward"] != 0:
                delta = rate if positive else -rate
                self.adjust(state, self.features[state, cue], delta)
                self.version += 1
            event.update(source=source["tick"], commit_tick=tick, version=self.version,
                         before=before, after=self.margin(state, cue))
        self.batch.clear()


def probe(features, prior, weights):
    scores = prior + (features * weights[:, None, :]).sum(dim=-1)
    return [[probability(value) for value in row] for row in scores.tolist()]


def rollout(features, prior, initial, arm, seed, events):
    motor = Motor(features, prior, initial, arm, seed)
    return play(motor, events)


def play(motor, events, names=NOVEL):
    robot = PumpRobot({}, tank=48, energy=30)
    pending = {}
    records = []
    for tick in range(len(events) + DELAY):
        if tick:
            robot.levels["energy"] = max(0, robot.levels["energy"] - DRAIN)
        for measurement in robot.step(tick):
            if measurement.channel != "energy":
                continue
            event = pending.pop(measurement.action_id)
            gain = (DRIVE.deviation("energy", measurement.before).magnitude
                    - DRIVE.deviation("energy", measurement.after).magnitude)
            event.update(due=tick, conversion_before=measurement.before,
                         conversion_after=measurement.after, reward=gain - event["cost"])
            motor.observe(event, tick)
        if tick >= len(events):
            continue
        cue, draw = events[tick]
        sensors = Sensors(**robot.sense())
        state = state_index(sensors)
        decision = motor.decision(state, cue)
        chance = probability(decision["margin"])
        pump = draw < chance
        event = dict(tick=tick, cue=cue, state=state, energy=sensors.energy, tank=sensors.tank,
                     read=motor.version, probability=chance, draw=draw,
                     pump=pump, reward=0, **decision)
        records.append(event)
        if pump:
            motor.remember(event)
            name = names[cue]
            phase = int(tick >= PHASE_LENGTH)
            robot.cartridges[name] = Cartridge(VOLUME, yield_units(phase, cue), DELAY)
            action = Action(f"pump-{tick}", str(tick), name, "pump")
            intake, = robot.step(tick, action)
            excess = (DRIVE.deviation("tank", intake.after).excess
                      - DRIVE.deviation("tank", intake.before).excess)
            event.update(cost=FEE + 2 * excess, action_id=action.action_id)
            pending[action.action_id] = event
    if pending or robot.pending:
        raise RuntimeError("Missing delayed consequences")
    motor.release(len(events) + DELAY - 1)
    return records, motor.weights


def summarize(records):
    return dict(payoff=mean(row["reward"] for row in records),
                pumps=sum(row["pump"] for row in records),
                in_range=sum(50 <= row["energy"] <= 80 for row in records),
                empty=sum(row["energy"] == 0 for row in records),
                overfills=sum(row.get("cost", 0) > FEE for row in records),
                mean_distance=mean(DRIVE.deviation("energy", row["energy"]).magnitude
                                   for row in records))


def experiment(args):
    torch.set_num_threads(2)
    features, prior = representations(args.local_model, args.adapter)
    initial = torch.zeros(len(STATES), features.shape[-1])
    if args.weights:
        loaded = load_file(str(args.weights))
        if not (torch.allclose(loaded["features"], features) and torch.allclose(loaded["prior"], prior)):
            raise ValueError("Checkpoint does not match the current encoder and adapter")
        initial = loaded["weight"]
    report = dict(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, prompts=prompts(), states=STATES, cues=NOVEL,
                  step=STEP, cap=CAP, delay=DELAY, drain=DRAIN, fee=FEE, phase_length=PHASE_LENGTH,
                  adapter_sha256=hashlib.sha256(args.adapter.read_bytes()).hexdigest(),
                  initial_pump=probe(features, prior, initial), runs=[])
    if args.local_model:
        with (Path(args.local_model) / "model.safetensors").open("rb") as stream:
            report["local_weights_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.weights:
        report["start_sha256"] = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        events = schedule(seed)
        for arm in ARMS:
            records, weights = rollout(features, prior, initial, arm, seed, events)
            run = dict(seed=seed, arm=arm, total=summarize(records), final_pump=probe(features, prior, weights),
                       phases=[summarize(records[:PHASE_LENGTH]), summarize(records[PHASE_LENGTH:])])
            if args.full or (seed == SEEDS[0] and arm == "linked"):
                run["events"] = records
            if seed == SEEDS[0] and arm == "linked":
                path = args.output / "closed-loop.safetensors"
                save_file(dict(weight=weights, features=features, prior=prior), str(path))
                report["readout_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            report["runs"].append(run)
    (args.output / "closed-loop.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for arm in ARMS:
        totals = [run["total"] for run in report["runs"] if run["arm"] == arm]
        print(arm, {key: round(mean(row[key] for row in totals), 3) for key in totals[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path,
                        default=Path(__file__).parent / "experiments/initial-linked.safetensors")
    parser.add_argument("--weights", type=Path, help="Start each fresh body with a saved motor policy")
    parser.add_argument("--output", type=Path, required=True, help="New directory for report and weights")
    parser.add_argument("--full", action="store_true", help="Record every arm and schedule")
    experiment(parser.parse_args())
