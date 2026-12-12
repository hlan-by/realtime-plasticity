"""Paired frozen-weight memory probe. Prints one complete JSON report."""
import argparse
import json

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_online import MODEL, REVISION


def decision_prompt(figure, memory, approach_label):
    actions = ("approach", "bypass") if approach_label == "A" else ("bypass", "approach")
    history = memory.get(figure, "unknown")
    return (f"Figure: {figure}. Reserve: low. Background: neutral. "
            f"Previous payoff for approach: {history}. Payoff for bypass: 0. "
            f"Choose the action with the larger expected payoff. "
            f"A: {actions[0]}. B: {actions[1]}. Answer:")


def run(local_model):
    torch.set_num_threads(2)
    src = local_model or MODEL
    options = dict(local_files_only=True) if local_model else dict(revision=REVISION)
    tokenizer = AutoTokenizer.from_pretrained(src, **options)
    model = AutoModelForCausalLM.from_pretrained(
        src, dtype=torch.float32, use_safetensors=True, attn_implementation="eager", **options
    ).eval()
    labels = [tokenizer.encode(t, add_special_tokens=False) for t in (" A", " B")]
    if any(len(ids) != 1 for ids in labels):
        raise ValueError("Both action labels must be single tokens.")
    ids = [row[0] for row in labels]
    rows = []
    figures = ("K7", "M4")
    with torch.inference_mode():
        for figure in figures:
            other = next(f for f in figures if f != figure)
            for approach_label in ("A", "B"):
                for history in ("unknown", "+1", "-1"):
                    memory = {other: "0"}
                    if history != "unknown":
                        memory[figure] = history
                    prompt = decision_prompt(figure, memory, approach_label)
                    logits = model(**tokenizer(prompt, return_tensors="pt"),
                                   use_cache=False).logits[0, -1, ids].double()
                    p_approach = logits.softmax(-1)[int(approach_label == "B")].item()
                    rows.append(dict(figure=figure, approach_label=approach_label,
                                     history=history, p_approach=p_approach, prompt=prompt))
    pairs = []
    for figure in figures:
        for label in ("A", "B"):
            values = {r["history"]: r["p_approach"] for r in rows
                      if r["figure"] == figure and r["approach_label"] == label}
            pairs.append(dict(figure=figure, approach_label=label,
                              delta=values["+1"] - values["-1"]))
    return dict(model_type=model.config.model_type,
                model_source="local snapshot" if local_model else MODEL,
                revision=None if local_model else REVISION, torch=torch.__version__,
                transformers=transformers.__version__, label_ids=ids, rows=rows, pairs=pairs,
                mean_delta=sum(r["delta"] for r in pairs) / len(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model", help="Local model and tokenizer directory")
    args = parser.parse_args()
    print(json.dumps(run(args.local_model), indent=2))
