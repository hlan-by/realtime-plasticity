"""Compare signed updates and sparse cross-block growth on the chapter 3 readout."""
import argparse
import hashlib
import json
import random
from contextlib import ExitStack
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file

from initial_training import (TRAIN, TRANSFER, SEEDS, Readout, candidate_weights,
                              load_base, scenes, scores)
from qwen_online import MODEL, REVISION
from dataclasses import asdict
from hormones import HormoneState, load_profile

WIDTH = 16
PER_SIGN = 4
MIN_EVENTS = 3
CYCLES = 4
ALPHA, BETA, NEW_BOUND = 0.05, 0.005, 0.02
LAYOUT_SEED = 71


def last(tensor, ends):
    return tensor[torch.arange(len(ends)), ends]


def capture(model, tok, prompts):
    """Keep inputs sufficient to replay the final MLP projection at the answer token."""
    collected = {k: [] for k in ("early", "x", "residual")}
    early, final = [block.mlp.down_proj for block in model.model.layers[-2:]]
    for start in range(0, len(prompts), 4):
        inp = tok(prompts[start:start + 4], return_tensors="pt", padding=True)
        ends = inp.attention_mask.sum(1) - 1
        def keep(key, value):
            collected[key].append(last(value, ends).clone())
        with ExitStack() as stack:
            stack.enter_context(early.register_forward_pre_hook(
                lambda m, a: keep("early", a[0][:, :, :WIDTH])))
            stack.enter_context(final.register_forward_pre_hook(lambda m, a: keep("x", a[0])))
            # Input to the last block's post-attention norm is the residual added to the MLP.
            stack.enter_context(model.model.layers[-1].post_attention_layernorm.register_forward_pre_hook(
                lambda m, a: keep("residual", a[0])))
            model.model(**inp, use_cache=False)
    return {k: torch.cat(parts) for k, parts in collected.items()}


def activity(x, y, signs, theta, kappa):
    active = x.abs() > theta
    aligned = active & (y.abs() > kappa) & (signs * x * y > 0)
    return aligned, active & ~aligned


def next_values(values, signs, bounds, strong, weak, alpha=ALPHA, beta=BETA):
    magnitudes = values.abs()
    up = magnitudes + alpha * (bounds - magnitudes)
    return signs * torch.where(strong, up, torch.where(weak, (1 - beta)*magnitudes, magnitudes))


def choose_layouts(earlier, dest, block, theta, kappa):
    coords = [(r, c) for r in range(WIDTH) for c in range(WIDTH)]
    rng = random.Random(LAYOUT_SEED)
    shuffled = rng.sample(coords, len(coords))
    fixed = [(r, c, 1 if i < PER_SIGN else -1) for i, (r, c) in enumerate(shuffled[:2*PER_SIGN])]
    product = dest[:, :, None] * earlier[:, None, :]
    active = (dest.abs()[:, :, None] > kappa) & (earlier.abs()[:, None, :] > theta)
    pos = ((product > 0) & active).sum(0)
    neg = ((product < 0) & active).sum(0)
    ranked, lottery, existing = [], [], []
    counts = {}
    for sign, hits, misses in ((1, pos, neg), (-1, neg, pos)):
        pool = [(r, c) for r, c in shuffled if hits[r, c] >= MIN_EVENTS and hits[r, c] > misses[r, c]]
        counts[str(sign)] = len(pool)
        if len(pool) < PER_SIGN:
            raise ValueError(f"Too few eligible pairs for sign {sign}")
        # A fixed random priority resolves ties and supplies a matched eligible control.
        ordered = sorted(pool, key=lambda rc: int(hits[rc] - misses[rc]), reverse=True)
        for group, positions in ((ranked, ordered), (lottery, pool),
                                 (existing, [rc for rc in shuffled if block[rc]*sign > 0])):
            group.extend((r, c, sign) for r, c in positions[:PER_SIGN])
    return {"existing": existing, "fixed": fixed, "eligible_random": lottery, "ranked": ranked}, counts


class PlasticEdges(torch.nn.Module):
    def __init__(self, layer, layout, existing):
        super().__init__()
        self.existing = existing
        self.rows, self.cols, signs = torch.tensor(layout, dtype=torch.long).T
        self.signs = signs.float()
        self.start = layer.weight[self.rows, self.cols].detach().clone() if existing else torch.zeros(len(layout))
        self.bounds = self.start.abs()*2 if existing else torch.full_like(self.start, NEW_BOUND)
        if not existing:
            self.values = torch.nn.Parameter(self.start.clone(), requires_grad=False)

    def read(self, layer):
        return layer.weight[self.rows, self.cols] if self.existing else self.values

    def add_skip(self, y, source):
        if self.existing:
            return y
        return y.index_add(-1, self.rows, source[..., self.cols] * self.values)

    def commit(self, layer, source, y, theta, kappa, state=HormoneState()):
        values = self.read(layer)
        strong, weak = activity(source[self.cols], y[self.rows], self.signs, theta, kappa)
        alpha, beta = state.rates(self.rows, ALPHA, BETA)
        updated = next_values(values, self.signs, self.bounds, strong, weak, alpha, beta)
        if self.existing:
            layer.weight[self.rows, self.cols] = updated
        else:
            self.values.copy_(updated)
        if not ((updated*self.signs >= 0) & (updated.abs() <= self.bounds)).all():
            raise ArithmeticError("Sign or magnitude outside bounds")
        # Bit k names the kth coordinate in the published layout.
        flags = 1 << torch.arange(len(self.rows))
        return int(flags[strong].sum()), int(flags[weak].sum())


def compare_live(model, tok, readout, head, edge, prompt, expected):
    early, final = [block.mlp.down_proj for block in model.model.layers[-2:]]
    source = []
    with ExitStack() as stack:
        if edge is not None and not edge.existing:
            def capture_early(m, a):
                source.append(a[0][..., :WIDTH])
            stack.enter_context(early.register_forward_pre_hook(capture_early))
            stack.enter_context(final.register_forward_hook(lambda m, a, y: edge.add_skip(y, source[0])))
        h = model.model(**tok(prompt, return_tensors="pt"), use_cache=False).last_hidden_state[:, -1]
        logits = readout(h, head)[0]
    torch.testing.assert_close(logits, expected, rtol=0, atol=0.0001)
    return float((logits - expected).abs().max())


@torch.no_grad()
def run(local_model, adapter_path, hormone_profile=None):
    torch.set_num_threads(2)
    tok, model = load_base(local_model)
    readout = Readout(model.config.hidden_size)
    readout.load_state_dict(load_file(str(adapter_path)))
    head = candidate_weights("AB", tok, model)
    layer = model.model.layers[-1].mlp.down_proj
    block = layer.weight[:WIDTH, :WIDTH].clone()
    sets = {"cal": scenes(TRAIN[:1], "AB"), "stream": scenes(TRAIN[1:2], "AB"),
            "test": scenes(TRANSFER, "AB")}
    prompts = {k: [p for row in rows for p in row["prompts"]] for k, rows in sets.items()}
    data = {k: capture(model, tok, ps) for k, ps in prompts.items()}
    cal = data["cal"]
    y_cal = layer(cal["x"])[:, :WIDTH]
    thresholds = {k: float(cal[k][:, :WIDTH].abs().median()) for k in ("x", "early")}
    kappa = float(y_cal.abs().median())
    layouts, counts = choose_layouts(cal["early"], y_cal, block, thresholds["early"], kappa)

    def evaluate(edge):
        batch = data["test"]
        y = layer(batch["x"])
        if edge is not None:
            y = edge.add_skip(y, batch["early"])
        logits = readout(model.model.norm(batch["residual"] + y), head)
        return logits, scores(logits, sets["test"])

    frozen, baseline = evaluate(None)
    error = compare_live(model, tok, readout, head, None, prompts["test"][0], frozen[0])
    report = dict(base=MODEL, revision=REVISION if not local_model else None,
                  adapter_sha256=hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
                  torch=torch.__version__, transformers=transformers.__version__, width=WIDTH,
                  alpha=ALPHA, beta=BETA, skip_bound=NEW_BOUND, cycles=CYCLES, layout_seed=LAYOUT_SEED,
                  event_fields=["stream_prompt", "strengthen_mask", "weaken_mask"], per_sign=PER_SIGN, min_events=MIN_EVENTS, thresholds={**thresholds, "y": kappa},
                  eligible_counts=counts, layouts=layouts, prompts=prompts, frozen=baseline,
                  frozen_p_a=frozen.softmax(-1)[:, 0].tolist(), frozen_live_max_logit_error=error, runs=[])
    if local_model:
        with (Path(local_model)/"model.safetensors").open("rb") as stream:
            report["local_weights_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    snapshots = load_profile(hormone_profile, CYCLES * len(prompts["stream"]), WIDTH)
    if hormone_profile:
        report["hormonal_states_in_presentation_order"] = [asdict(state) for state in snapshots]
    for seed in SEEDS:
        rng = random.Random(seed)
        size = len(prompts["stream"])
        order = [i for _ in range(CYCLES) for i in rng.sample(range(size), size)]
        stream = data["stream"]
        for condition, layout in layouts.items():
            existing = condition == "existing"
            edge = PlasticEdges(layer, layout, existing)
            source = "x" if existing else "early"
            events = []
            try:
                for i, state in zip(order, snapshots):
                    y = edge.add_skip(layer(stream["x"][i]), stream["early"][i])
                    strong, weak = edge.commit(layer, stream[source][i], y, thresholds[source], kappa, state)
                    events.append([i, strong, weak])
                logits, metrics = evaluate(edge)
                live_error = compare_live(model, tok, readout, head, edge, prompts["test"][0], logits[0])
                pa = logits.softmax(-1)[:, 0]
                report["runs"].append(dict(seed=seed, condition=condition, start=edge.start.tolist(),
                    final=edge.read(layer).tolist(), bounds=edge.bounds.tolist(), events=events,
                    scores=metrics, p_a=pa.tolist(), max_abs_delta_p_a=float((pa-frozen.softmax(-1)[:, 0]).abs().max()),
                    changes=int((logits.argmax(-1)!=frozen.argmax(-1)).sum()), live_max_logit_error=live_error))
            finally:
                layer.weight[:WIDTH, :WIDTH].copy_(block)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--hormone-profile", type=Path)
    parser.add_argument("--adapter", type=Path, default=Path(__file__).parent/"experiments/initial-linked.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.local_model, args.adapter, args.hormone_profile)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
