"""An outcome trace inside Qwen's last MLP. Test its dependence on individual weights."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file

from affect_background import SCALE, TONE_RATE, TRANSFER_NAMES, bounded
from closed_loop import NOVEL, STATES, Motor, feedback_order, play, probability, prompts, schedule, summarize
from figure_probe import TARGET, SIZE, matched_groups
from initial_training import Readout, candidate_weights, encode, load_base
from plastic_growth import capture
from qwen_online import MODEL, REVISION


DISCOVERY = 11
TEST = tuple(range(201, 213))
LOW = STATES.index("low, room")
ARMS = ("off", "linked", "shuffled", "uniform")
ROOT = Path(__file__).parent / "experiments"


def update(trace, activity, payoff):
    trace.lerp_(activity * bounded(payoff / SCALE, 1.), TONE_RATE)


def identity(vectors, references):
    similarity = vectors @ references.transpose(-1, -2)
    same = similarity.diagonal(dim1=-2, dim2=-1)
    rivals = similarity.masked_fill(torch.eye(len(NOVEL), dtype=torch.bool), -torch.inf)
    return same - rivals.amax(dim=-1)


def specificity(effect):
    others = [i for i in range(len(NOVEL)) if i != TARGET]
    return effect[..., TARGET].abs() - effect[..., others].abs().mean(dim=-1)


class Circuit:
    """Cache only computations upstream of the last projection and its intact output."""
    def __init__(self, base, tokenizer, adapter, saved, names):
        self.names = names
        self.layer = base.model.layers[-1].mlp.down_proj
        self.rows, self.cols = saved["rows"], saved["cols"]
        self.values = saved["learned"]
        self.motor = saved["motor"]
        self.norm = base.model.norm
        self.adapter = adapter
        self.head = candidate_weights("AB", tokenizer, base)
        cached = capture(base, tokenizer, prompts(names))
        self.inputs = cached["x"][:, self.cols]
        self.pre = cached["residual"] + self.layer(cached["x"])
        self.trace = self.layer.outcome_trace
        self.trace.zero_()
        magnitude = self.inputs.abs().reshape(len(STATES), len(names), 2, -1).mean(2)
        self.activity = magnitude / (magnitude + saved["theta"])
        vectors, _ = self.read(self.pre[None])
        plain = vectors[0]
        self.refs = F.normalize(plain.sum(0, keepdim=True) - plain, dim=-1)

    def read(self, pre):
        hidden = self.norm(pre)
        return self.decode(hidden)

    def decode(self, hidden):
        grouped = hidden.reshape(-1, len(STATES), len(self.names), 2, hidden.shape[-1]).mean(-2)
        vectors = F.normalize(grouped - grouped.mean(-2, keepdim=True), dim=-1)
        features = F.normalize(F.pad(vectors, (0, 1), value=0.6), dim=-1)
        logits = self.adapter(hidden, self.head)
        gap = (logits[..., 0] - logits[..., 1]).reshape(*vectors.shape[:-1], 2)
        margin = (gap[..., 0] - gap[..., 1]) / 2 + (features * self.motor[:, None, :]).sum(-1)
        return vectors, margin

    def forward(self, trace, groups, modulation_only=False):
        # A mask removes an edge from both the ordinary and the modulated path.
        pre = self.pre.expand(len(groups), -1, -1).clone()
        pre[:, :, self.rows] += (self.inputs * trace) @ self.values.T
        if groups[0]:
            ix = torch.tensor(groups)
            rows, cols = ix // len(self.cols), ix % len(self.cols)
            gain = trace[cols, None] + (0 if modulation_only else 1)
            loss = self.values[rows, cols, None] * gain * self.inputs.T[cols]
            pre.transpose(1, 2).scatter_add_(1, self.rows[rows].unsqueeze(-1).expand_as(loss), -loss)
        vectors, margin = self.read(pre)
        return margin, identity(vectors, self.refs)

    def live(self, base, tokenizer, group):
        # The last MLP acts independently at each token. Verify the cached calculation
        # by running all tokens with the corresponding physical weight matrix.
        effective = self.values * (1 + self.trace)
        if group:
            effective.view(-1)[group] = 0
        try:
            self.layer.weight[self.rows[:, None], self.cols] = effective
            hidden = encode(prompts(self.names), tokenizer, base)
            vectors, observed = self.decode(hidden[None])
            expected, gaps = self.forward(self.trace, [group])
            error = (observed - expected).abs().max()
            gap_error = (identity(vectors, self.refs) - gaps).abs().max()
            if not (error < 0.0001 and gap_error < 0.0001):
                raise AssertionError((error, gap_error))
            return dict(margin=float(error), identity=float(gap_error))
        finally:
            self.layer.weight[self.rows[:, None], self.cols] = self.values


class TraceMotor(Motor):
    def __init__(self, circuit, arm, seed, selected=None):
        super().__init__(None, None, circuit.motor, arm, seed)
        self.net = circuit
        self.net.trace.zero_()
        self.neutral = self.net.forward(self.net.trace, [[]])[0][0]
        self.current = self.neutral
        self.selected = selected
        self.without = self.neutral

    def decision(self, state, cue):
        decision = dict(margin=float(self.current[state, cue]), neutral=float(self.neutral[state, cue]))
        if self.selected:
            decision["without_modulation"] = float(self.without[state, cue])
        return decision

    def observe(self, event, tick):
        self.batch.append(event)
        if len(self.batch) == 4:
            self.release(tick)

    def release(self, tick):
        if not self.batch:
            return
        order = range(len(self.batch))
        if self.arm == "shuffled":
            order = feedback_order(len(self.batch), self.generator)
        for event, idx in zip(self.batch, order):
            source = self.batch[idx]
            if self.arm != "off":
                activity = self.net.activity[event["state"], event["cue"]]
                if self.arm == "uniform":
                    activity = activity.mean().expand_as(activity)
                update(self.net.trace, activity, source["reward"])
                self.version += 1
            event.update(source=source["tick"], commit_tick=tick)
        if self.arm != "off":
            self.current = self.net.forward(self.net.trace, [[]])[0][0]
            if self.selected:
                self.without = self.net.forward(self.net.trace, [self.selected], modulation_only=True)[0][0]
        self.batch.clear()


def pair(net, groups):
    zero = torch.zeros_like(net.trace)
    margins, gaps = zip(*(net.forward(t, groups) for t in (zero, net.trace)))
    return torch.stack(margins, dim=1), torch.stack(gaps, dim=1)


def interaction(margins):
    contrast = margins[:, 1, LOW] - margins[:, 0, LOW]
    return contrast[:1] - contrast[1:]


def screen(net):
    intact, _ = pair(net, [[]])
    effects = []
    for group in torch.arange(net.values.numel()).split(32):
        masked, _ = pair(net, [[int(i)] for i in group])
        effects.append(interaction(torch.cat((intact, masked))))
    effects = torch.cat(effects)
    scores = specificity(effects)
    selected = scores.topk(SIZE).indices.tolist()
    controls = matched_groups(net.values, selected, random.Random(71))
    edges = []
    for i in selected:
        r, c = divmod(i, len(net.cols))
        edges.append(dict(row=int(net.rows[r]), col=int(net.cols[c]), weight=float(net.values[r, c]),
                          effects=effects[i].tolist(), score=float(scores[i])))
    return dict(selected=selected, edges=edges, controls=controls)


def probe(net, selection):
    groups = [selection["selected"]] + selection["controls"]
    baseline, gaps = pair(net, [[]])
    parts = [pair(net, groups[i:i+16]) for i in range(0, len(groups), 16)]
    margins = torch.cat([baseline] + [part[0] for part in parts])
    scores = specificity(interaction(margins))
    observed = margins[:2]
    probs = 0.05 + 0.9 * observed.sigmoid()
    return dict(margins=observed[:, :, LOW].tolist(), pump=probs[:, :, LOW].tolist(),
                identity=torch.cat((gaps, parts[0][1][:1])).tolist(),
                effect=interaction(observed)[0].tolist(), probability_effect=interaction(probs)[0].tolist(),
                score=float(scores[0]), control_scores=scores[1:].tolist(),
                controls_below=int((scores[1:] < scores[0]).sum()))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    tokenizer, base = load_base(args.local_model)
    adapter = Readout(base.config.hidden_size).eval()
    adapter.load_state_dict(load_file(str(args.adapter)))
    saved = load_file(str(args.checkpoint))
    layer = base.model.layers[-1].mlp.down_proj
    indices = saved["rows"][:, None], saved["cols"]
    if not torch.equal(layer.weight[indices], saved["original"]):
        raise ValueError("Incompatible checkpoint")
    layer.weight[indices] = saved["learned"]
    layer.register_buffer("outcome_trace", torch.zeros(len(saved["cols"])))
    report = dict(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, checkpoint_sha256=digest(args.checkpoint),
                  adapter_sha256=digest(args.adapter), rate=TONE_RATE, scale=SCALE, states=STATES,
                  discovery=DISCOVERY, test=TEST, runs=[])
    if args.local_model:
        report["local_weights_sha256"] = digest(Path(args.local_model) / "model.safetensors")
    # Use one calibration for both sets of names.
    saved["theta"] = capture(base, tokenizer, prompts())["x"][:, saved["cols"]].abs().median()
    report["theta"] = float(saved["theta"])
    for names in (NOVEL, TRANSFER_NAMES):
        net = Circuit(base, tokenizer, adapter, saved, names)
        seeds = (DISCOVERY,) + TEST if names == NOVEL else TEST
        for seed in seeds:
            events = schedule(seed)
            for arm in ARMS:
                selected = report["selection"]["selected"] if seed in TEST and arm == "linked" else None
                motor = TraceMotor(net, arm, seed, selected)
                records, _ = play(motor, events, names)
                changes = sum((e["draw"] < probability(e["neutral"])) != e["pump"] for e in records)
                run = dict(seed=seed, names=names, arm=arm, total=summarize(records),
                           zero_trace_flips=changes, trace=net.trace.tolist())
                if arm == "linked":
                    if seed == DISCOVERY:
                        report["selection"] = screen(net)
                        run["live"] = [net.live(base, tokenizer, group)
                                       for group in ([], report["selection"]["selected"])]
                    run["probe"] = probe(net, report["selection"])
                    if selected:
                        run["modulation_flips"] = [
                            sum((e["draw"] < probability(e["without_modulation"])) != e["pump"]
                                for e in records if e["cue"] == cue)
                            for cue in range(len(names))
                        ]
                if args.full or (seed == DISCOVERY and arm == "linked"):
                    run["events"] = records
                report["runs"].append(run)
        for arm in ARMS:
            rows = [r for r in report["runs"] if r["names"] == names and r["seed"] in TEST and r["arm"] == arm]
            print(names[2], arm, mean(r["total"]["payoff"] for r in rows),
                  sum(r["zero_trace_flips"] for r in rows), flush=True)
    # Exploratory isolation of the target name. Keep the three competitors, the
    # original terminal trace and the selected weights fixed. No further rollout.
    renamed = list(NOVEL)
    renamed[TARGET] = TRANSFER_NAMES[TARGET]
    net = Circuit(base, tokenizer, adapter, saved, renamed)
    report["single_rename"] = dict(names=renamed, probes=[])
    for run in report["runs"]:
        if run["names"] == NOVEL and run["arm"] == "linked" and run["seed"] in TEST:
            net.trace.copy_(torch.tensor(run["trace"]))
            report["single_rename"]["probes"].append(
                dict(seed=run["seed"], **probe(net, report["selection"])))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=ROOT / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "inner-loop.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
