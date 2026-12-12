"""Initial training on two-Figure decisions, with paired feedback controls."""
import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_online import MODEL, REVISION

TRAIN = (("K7", "M4"), ("F2", "R8"), ("J4", "V6"), ("S1", "T9"))
TRANSFER = (("N3", "P5"), ("H8", "Z2"))
SEEDS = (11, 23, 47)
RANK = 8
EPOCHS = 40
BATCH = 24
RATE = 0.0005


def scenes(pairs, alphabet):
    rows = []
    for figures, sign, need, swap in itertools.product(pairs, (1, -1), (1, -1), (False, True)):
        labels = alphabet[::-1] if swap else alphabet
        state = "low" if need == 1 else "high"
        a, b = figures
        prefix = (f"Reserve {state}. Low needs a gain. High needs a loss. "
                  f"Last transfers: {a} {sign:+d}, {b} {-sign:+d}. ")
        options = [(a, b), ("approach", "bypass"), ("approach", "bypass")]
        questions = ["Inspect one.", f"Inspected {a}. Bypass transfers 0.",
                     f"Inspected {b}. Bypass transfers 0."]
        prompts = [f"{prefix}{q} {labels[0]}: {left}. {labels[1]}: {right}. Answer:"
                   for q, (left, right) in zip(questions, options)]
        rows.append(dict(figures=figures, sign=sign, need=need, swap=swap,
                         alphabet=alphabet, prompts=prompts))
    return rows


def targets(row, sign):
    # Index in alphabet order. Inspection selects the beneficial Figure.
    first_bad = sign * row["need"] < 0
    return [int(bad) ^ int(row["swap"]) for bad in (first_bad, first_bad, not first_bad)]


def shuffle_sources(rows, seed):
    rng = random.Random(seed)
    sources = list(range(len(rows)))
    for need, swap in itertools.product((1, -1), (False, True)):
        group = [i for i, row in enumerate(rows) if (row["need"], row["swap"]) == (need, swap)]
        perm = group.copy()
        while True:
            rng.shuffle(perm)
            if (all(i != j for i, j in zip(group, perm)) and
                    sum(rows[i]["sign"] == rows[j]["sign"] for i, j in zip(group, perm)) == len(group)//2):
                break
        for i, j in zip(group, perm):
            sources[i] = j
    return sources


def load_base(local_model):
    source = local_model or MODEL
    options = dict(local_files_only=True) if local_model else dict(revision=REVISION)
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32,
            use_safetensors=True, attn_implementation="eager", **options).eval()
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model


@torch.no_grad()
def encode(prompts, tokenizer, model):
    parts = []
    for start in range(0, len(prompts), 4):
        inputs = tokenizer(prompts[start:start + 4], return_tensors="pt", padding=True)
        last = inputs.attention_mask.sum(1) - 1
        hidden = model.model(**inputs, use_cache=False).last_hidden_state
        parts.append(hidden[torch.arange(len(last)), last].clone())
    return torch.cat(parts)


def candidate_weights(alphabet, tokenizer, model):
    pieces = [tokenizer.encode(" " + c, add_special_tokens=False) for c in alphabet]
    if len(alphabet) != 2 or len(set(alphabet)) != 2 or any(len(ids) != 1 for ids in pieces):
        raise ValueError("Use two distinct single-token response labels.")
    return model.lm_head.weight.detach()[[ids[0] for ids in pieces]]


class Readout(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.down = torch.nn.Linear(width, RANK, bias=False)
        self.up = torch.nn.Linear(RANK, width, bias=False)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, hidden, candidates):
        return F.linear(hidden + self.up(F.gelu(self.down(hidden))), candidates)


def fit(hidden, candidates, labels, seed):
    torch.manual_seed(seed)
    adapter = Readout(hidden.shape[1])
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=RATE, weight_decay=0)
    order = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        for ix in torch.randperm(len(labels), generator=order).split(BATCH):
            loss = F.cross_entropy(adapter(hidden[ix], candidates), labels[ix])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return adapter.eval()


def scores(logits, rows):
    probs = logits.softmax(-1).reshape(len(rows), 3, 2)
    records = []
    for p, row in zip(probs, rows):
        y = targets(row, row["sign"])
        picked = p.argmax(-1).tolist()
        inspected = picked[0] ^ int(row["swap"])
        approach = picked[1 + inspected] == int(row["swap"])
        utility = row["need"] * row["sign"] * (1 if inspected == 0 else -1)
        records.append(dict(inspect_ok=int(picked[0] == y[0]),
                            action_ok=sum(a == b for a, b in zip(picked[1:], y[1:])) / 2,
                            payoff=utility if approach else 0,
                            p_correct=float(p[torch.arange(3), y].mean())))
    return {key: sum(r[key] for r in records) / len(records) for key in records[0]}


def state_displacement(hidden, rows):
    states = hidden.reshape(len(rows), 3, -1)
    low = [i for i, r in enumerate(rows) if r["need"] == 1]
    high = [i for i, r in enumerate(rows) if r["need"] == -1]
    assert all((rows[i]["figures"], rows[i]["sign"], rows[i]["swap"]) ==
               (rows[j]["figures"], rows[j]["sign"], rows[j]["swap"]) for i, j in zip(low, high))
    return (states[high] - states[low]).mean(0)


def intervention(adapter, hidden, candidates, rows, shift):
    direction = torch.tensor([r["need"] for r in rows])[:, None, None]
    opposite = [dict(r, need=-r["need"]) for r in rows]
    original = hidden.view(len(rows), 3, -1)
    noise = torch.randn(shift.shape, generator=torch.Generator().manual_seed(101))
    noise -= (noise * shift).sum(1, keepdim=True) * shift / shift.square().sum(1, keepdim=True)
    noise *= shift.norm(dim=1, keepdim=True) / noise.norm(dim=1, keepdim=True)
    out = {}
    for name, delta in (("original", torch.zeros_like(shift)), ("state_shift", shift),
                        ("orthogonal", noise)):
        logits = adapter((original + direction * delta).flatten(0, 1), candidates)
        out[name] = scores(logits, opposite)["p_correct"]
    return out


def experiment(local_model, output):
    tokenizer, model = load_base(local_model)
    sets = {"train": scenes(TRAIN, "AB"), "new_figures": scenes(TRANSFER, "AB"),
            "new_figures_labels": scenes(TRANSFER, "CD")}
    hidden = {k: encode([p for r in rows for p in r["prompts"]], tokenizer, model)
              for k, rows in sets.items()}
    heads = {k: candidate_weights(rows[0]["alphabet"], tokenizer, model) for k, rows in sets.items()}
    rows = sets["train"]
    flat = [p for r in rows for p in r["prompts"]]
    prompt_tokens = sum(len(ids) for ids in tokenizer(flat).input_ids)
    report = dict(base=MODEL, revision=REVISION, torch=torch.__version__, transformers=transformers.__version__,
                  threads=2, rank=RANK, epochs=EPOCHS, batch=BATCH, lr=RATE,
                  prompts_per_epoch=len(flat), input_tokens_per_epoch=prompt_tokens,
                  trainable_parameters=2*RANK*hidden["train"].shape[1],
                  sets=sets, base_scores={}, runs=[])
    if local_model:
        weights = Path(local_model) / "model.safetensors"
        with weights.open("rb") as stream:
            report["local_weights_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    for k in sets:
        report["base_scores"][k] = scores(F.linear(hidden[k], heads[k]), sets[k])
    shift = state_displacement(hidden["train"], rows)
    for seed, arm in itertools.product(SEEDS, ("linked", "shuffled")):
        sources = list(range(len(rows))) if arm == "linked" else shuffle_sources(rows, seed)
        labels = torch.tensor([y for r, idx in zip(rows, sources) for y in targets(r, rows[idx]["sign"])])
        adapter = fit(hidden["train"], heads["train"], labels, seed)
        with torch.no_grad():
            metrics = {k: scores(adapter(hidden[k], heads[k]), sets[k]) for k in sets}
            k = "new_figures"
            patch = intervention(adapter, hidden[k], heads[k], sets[k], shift)
            run = dict(seed=seed, arm=arm, source_scene=sources, scores=metrics, intervention=patch)
            run["p_first_label"] = {
                name: adapter(hidden[name], heads[name]).softmax(-1)[:, 0].reshape(-1, 3).tolist()
                for name in sets
            }
            if seed == SEEDS[0]:
                path = output / f"initial-{arm}.safetensors"
                save_file(adapter.state_dict(), str(path))
                restored = Readout(hidden[k].shape[1])
                restored.load_state_dict(load_file(str(path)))
                assert torch.equal(restored(hidden[k], heads[k]), adapter(hidden[k], heads[k]))
                run.update(weights=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            report["runs"].append(run)
    (output / "initial-cpu.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights", type=Path, help="Load a saved adapter and score --prompt")
    parser.add_argument("--prompt")
    parser.add_argument("--labels", default="AB")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.weights and args.prompt:
        tok, base = load_base(args.local_model)
        adapter = Readout(base.config.hidden_size)
        adapter.load_state_dict(load_file(str(args.weights)))
        with torch.no_grad():
            h = encode([args.prompt], tok, base)
            logits = adapter(h, candidate_weights(args.labels, tok, base))
            print(dict(zip(args.labels, logits.softmax(-1)[0].tolist())))
    elif args.output and not (args.weights or args.prompt):
        args.output.mkdir(parents=True, exist_ok=True)
        experiment(args.local_model, args.output)
    else:
        parser.error("Choose --output DIR or --weights FILE and --prompt TEXT.")
