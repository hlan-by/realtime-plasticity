"""Delayed plasticity inside Qwen during the continuing pump experiment."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
import transformers
from safetensors.torch import load_file, save_file

from closed_loop import (NOVEL, PHASE_LENGTH, SEEDS, STEP, Motor, Sensors, feedback_order,
                         motor_inputs, play, probe, prompts, schedule, summarize)
from initial_training import Readout, candidate_weights, encode, load_base
from plastic_growth import ALPHA, BETA, activity, capture, next_values
from qwen_online import MODEL, REVISION


WIDTH = 64
ARMS = ("frozen", "motor", "internal", "joint", "batched", "shuffled")


class Projection:
    def __init__(self, base, tokenizer, adapter):
        self.layer = base.model.layers[-1].mlp.down_proj
        self.norm = base.model.norm
        self.adapter = adapter
        self.head = candidate_weights("AB", tokenizer, base)
        cached = capture(base, tokenizer, prompts())
        self.residual = cached["residual"]
        self.output = self.layer(cached["x"])
        self.rows = self.output.std(dim=0).topk(WIDTH).indices
        self.cols = cached["x"].std(dim=0).topk(WIDTH).indices
        self.inputs = cached["x"][:, self.cols]
        self.start = self.read().clone()
        self.signs = self.start.sign()
        self.bounds = 2 * self.start.abs()
        self.theta = float(self.inputs.abs().median())
        self.kappa = float(self.output[:, self.rows].abs().median())

    def read(self):
        return self.layer.weight[self.rows[:, None], self.cols]

    def write(self, values):
        if not torch.all((values * self.signs >= 0) & (values.abs() <= self.bounds)):
            raise ValueError("Invalid signed projection weights")
        self.layer.weight[self.rows[:, None], self.cols] = values

    def evaluate(self):
        projected = self.output.clone()
        projected[:, self.rows] += self.inputs @ (self.read() - self.start).T
        hidden = self.norm(self.residual + projected)
        logits = self.adapter(hidden, self.head)
        features, prior = motor_inputs(hidden, logits)
        return features, prior, projected[:, self.rows]

    def trace(self, state, cue, outputs):
        first = 2 * (state * len(NOVEL) + cue)
        pair = slice(first, first + 2)
        aligned, weak = activity(self.inputs[pair, None, :], outputs[pair, :, None],
                                 self.signs, self.theta, self.kappa)
        return aligned.all(dim=0), (aligned | weak).all(dim=0)

    def commit(self, trace, reward, up, down):
        aligned, active = trace
        strong = aligned if reward > 0 else torch.zeros_like(aligned)
        weak = active & ~strong
        if reward == 0:
            return 0
        previous = self.read()
        updated = next_values(previous, self.signs, self.bounds, strong, weak,
                              ALPHA * up, BETA * down)
        self.write(updated)
        return int((previous != updated).sum())


class AdaptiveMotor(Motor):
    def __init__(self, projection, arm, seed):
        self.projection = projection
        features, prior, self.outputs = projection.evaluate()
        initial = torch.zeros(features.shape[0], features.shape[-1])
        super().__init__(features, prior, initial, arm, seed)
        self.traces = {}

    def remember(self, event):
        if self.arm == "frozen":
            return
        state, cue = event["state"], event["cue"]
        trace = self.projection.trace(state, cue, self.outputs)
        self.traces[event["tick"]] = self.features[state, cue].clone(), trace

    def release(self, tick):
        order = range(len(self.batch))
        if self.arm == "shuffled":
            order = feedback_order(len(self.batch), self.generator)
        for event, index in zip(self.batch, order):
            source = self.batch[index]
            state, cue = event["state"], event["cue"]
            motor_trace, internal_trace = self.traces.pop(event["tick"])
            snapshot = Sensors(event["energy"], event["tank"]).modulation()
            up, down = snapshot.rates([0], 1., 1.)
            before = self.margin(state, cue)
            if self.arm != "internal" and event["reward"]:
                positive = event["reward"] > 0
                alpha, beta = snapshot.rates([0], STEP, STEP)
                self.adjust(state, motor_trace, float(alpha[0] if positive else -beta[0]))
            after_motor = self.margin(state, cue)
            changed = 0
            if self.arm != "motor":
                changed = self.projection.commit(internal_trace, source["reward"], float(up[0]), float(down[0]))
                if changed:
                    self.features, self.prior, self.outputs = self.projection.evaluate()
            if changed or (self.arm != "internal" and event["reward"]):
                self.version += 1
            event.update(internal_source=source["tick"], commit_tick=tick, version=self.version,
                         before=before, after_motor=after_motor, after=self.margin(state, cue),
                         changed=changed)
        self.batch.clear()


def verify_live(base, tokenizer, projection, weights):
    hidden = encode(prompts(), tokenizer, base)
    logits = projection.adapter(hidden, projection.head)
    features, prior = motor_inputs(hidden, logits)
    live = torch.tensor(probe(features, prior, weights))
    cached_features, cached_prior, _ = projection.evaluate()
    cached = torch.tensor(probe(cached_features, cached_prior, weights))
    torch.testing.assert_close(live, cached, rtol=0, atol=0.0001)
    return live.tolist(), float((live - cached).abs().max())


def checkpoint(projection, weights):
    return dict(rows=projection.rows, cols=projection.cols, original=projection.start,
                learned=projection.read(), motor=weights)


def restore(projection, saved):
    for key, expected in (("rows", projection.rows), ("cols", projection.cols),
                          ("original", projection.start)):
        if not torch.equal(saved[key], expected):
            raise ValueError("Checkpoint does not match the base projection")
    projection.write(saved["learned"])
    return saved["motor"]


def compare_actions(records, reference, name):
    differences = [(current, other) for current, other in zip(records, reference, strict=True)
                   if current["pump"] != other["pump"]]
    comparison = dict(reference=name, differences=len(differences))
    if differences:
        current, other = differences[0]
        comparison.update(first_tick=current["tick"], draw=current["draw"],
                          probability=current["probability"], reference_probability=other["probability"])
    return comparison


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    tokenizer, base = load_base(args.local_model)
    adapter = Readout(base.config.hidden_size).eval()
    adapter.load_state_dict(load_file(str(args.adapter)))
    projection = Projection(base, tokenizer, adapter)
    if args.replay:
        weights = restore(projection, load_file(str(args.replay)))
        live, error = verify_live(base, tokenizer, projection, weights)
        print(json.dumps(dict(live_pump=live, max_probability_error=error)))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, width=WIDTH, alpha=ALPHA, beta=BETA,
                  theta=projection.theta, kappa=projection.kappa, rows=projection.rows.tolist(),
                  cols=projection.cols.tolist(), prompts=prompts(), phase_length=PHASE_LENGTH,
                  adapter_sha256=hashlib.sha256(args.adapter.read_bytes()).hexdigest(), runs=[])
    if args.local_model:
        with (Path(args.local_model) / "model.safetensors").open("rb") as stream:
            report["local_weights_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    for seed in SEEDS:
        events = schedule(seed)
        histories = {}
        for arm in ARMS:
            projection.write(projection.start)
            motor = AdaptiveMotor(projection, arm, seed)
            records, weights = play(motor, events)
            if motor.traces:
                raise RuntimeError("Unsettled projections")
            delta = projection.read() - projection.start
            final = torch.tensor(probe(motor.features, motor.prior, weights))
            entry = dict(arm=arm, seed=seed, total=summarize(records),
                         phases=[summarize(records[:PHASE_LENGTH]), summarize(records[PHASE_LENGTH:])],
                         final_pump=final.tolist(), changed=int((delta != 0).sum()),
                         max_abs_delta=float(delta.abs().max()))
            reference = {"joint": "motor", "internal": "frozen", "shuffled": "batched"}.get(arm)
            if reference:
                entry["comparison"] = compare_actions(records, histories[reference], reference)
            histories[arm] = records
            if seed == SEEDS[0] and arm == "joint":
                path = args.output / "inner-loop.safetensors"
                save_file(checkpoint(projection, weights), str(path))
                report["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                entry["live_pump"], entry["live_max_error"] = verify_live(base, tokenizer, projection, weights)
            if args.full or (seed == SEEDS[0] and arm == "joint"):
                entry["events"] = records
            projection.write(projection.start)
            features, prior, _ = projection.evaluate()
            restored = torch.tensor(probe(features, prior, weights))
            entry["restore_max_delta_p"] = float((final - restored).abs().max())
            entry["restore_flips"] = int(((final > 0.5) != (restored > 0.5)).sum())
            report["runs"].append(entry)
    (args.output / "inner-loop.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for arm in ARMS:
        group = [run for run in report["runs"] if run["arm"] == arm]
        print(arm, {key: round(mean(run["total"][key] for run in group), 4)
                    for key in ("in_range", "payoff", "empty", "overfills")},
              "restoration flips", sum(run["restore_flips"] for run in group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path,
                        default=Path(__file__).parent / "experiments/initial-linked.safetensors")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--output", type=Path)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
