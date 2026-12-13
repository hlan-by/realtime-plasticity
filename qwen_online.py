"""One coactivation update per signal on a live Qwen2 projection (CPU experiment)."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace

from hormones import HormoneState, load_profile

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
DEFAULT_SIGNAL = "Reserve: low. Select one action. A: recharge. B: explore. Answer:"


@dataclass(frozen=True)
class Event:
    signal_id: int
    version: int
    active_inputs: tuple
    active_outputs: tuple
    hormonal_state: HormoneState = HormoneState()


def propose(event, eligible):
    """External process: return coordinates and operations; owns no model weights."""
    strong, weak = [], []
    inputs, outputs = set(event.active_inputs), set(event.active_outputs)
    for row, col in eligible:
        if col in inputs:
            (strong if row in outputs else weak).append((row, col))
    return event, strong, weak


class WeightOwner:
    """Single writer for one run and one fixed layer map."""
    def __init__(self, weight, width=64):
        self.block = weight[:width, :width]
        self.upper = 2 * self.block.detach().clone()
        self.eligible = [tuple(rc) for rc in (self.block > 0).nonzero().tolist()]
        self.version = 0
        self.settled = {}

    def commit(self, proposal):
        import torch
        event, strong, weak = proposal
        if event.signal_id in self.settled:
            return self.settled[event.signal_id]
        with torch.no_grad():
            candidate = self.block.detach().clone()
            if strong:
                rows, cols = zip(*strong)
                weight = candidate[rows, cols]
                alpha, _ = event.hormonal_state.rates(rows, 0.05, 0.005)
                candidate[rows, cols] = weight + alpha * (self.upper[rows, cols] - weight)
            if weak:
                rows, cols = zip(*weak)
                _, beta = event.hormonal_state.rates(rows, 0.05, 0.005)
                candidate[rows, cols] *= 1 - beta
            self.block.copy_(candidate)
        self.version += 1
        self.settled[event.signal_id] = self.version
        return self.version


def observe(model, tokenizer, projection, owner, signal_id, prompt, action_ids):
    import torch
    cache = []

    def capture(layer, args, output):
        width_out, width_in = owner.block.shape
        x = args[0][0, -1, :width_in].detach().clone()
        y = output[0, -1, :width_out].detach().clone()
        cache.append((x, y))

    handle = projection.register_forward_hook(capture)
    try:
        with torch.inference_mode():
            inputs = tokenizer(prompt, return_tensors="pt")
            if inputs.input_ids.shape[1] == 0:
                raise ValueError("A signal needs at least one input token")
            scores = model(**inputs, use_cache=False).logits[0, -1, action_ids]
            probs = scores.double().softmax(dim=-1).tolist()
    finally:
        handle.remove()
    (x, y), = cache
    def active(t):
        return tuple((t > 0.0001).nonzero().flatten().tolist())
    return Event(signal_id, owner.version, active(x), active(y)), y, probs


def run(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    torch.manual_seed(0)
    source = args.local_model or MODEL
    options = dict(local_files_only=True) if args.local_model else dict(revision=REVISION)
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.float32, use_safetensors=True,
        attn_implementation="eager", **options
    ).eval()
    if model.config.model_type != "qwen2":
        raise ValueError("Expected the Qwen2 architecture used by Qwen2.5")
    action_ids = []
    for action in (" A", " B"):
        ids = tokenizer.encode(action, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected one token for {action!r}, got {ids}")
        action_ids.append(ids[0])
    projection = model.model.layers[-1].mlp.down_proj
    owner = WeightOwner(projection.weight)
    print(json.dumps(dict(model=str(source), revision=None if args.local_model else REVISION,
                          torch=torch.__version__, transformers=transformers.__version__,
                          eligible=len(owner.eligible), action_ids=action_ids)), flush=True)
    signals = args.signal or [DEFAULT_SIGNAL]
    states = load_profile(getattr(args, "hormone_profile", None), len(signals), owner.block.shape[0])
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as agents:
        for signal_id, prompt in enumerate(signals):
            def probe():
                return observe(model, tokenizer, projection, owner, signal_id, prompt, action_ids)
            event, before_y, before = probe()
            event = replace(event, hormonal_state=states[signal_id])
            _, frozen_y, frozen = probe()
            if frozen != before or not torch.equal(before_y, frozen_y):
                raise RuntimeError("Frozen replay differs")
            previous = owner.block.detach().clone()
            proposal = agents.submit(propose, event, owner.eligible).result()
            committed = owner.commit(proposal)
            snapshot = owner.block.detach().clone()
            if owner.commit(proposal) != committed or not torch.equal(snapshot, owner.block):
                raise RuntimeError("Duplicate event changed the weights")
            _, after_y, after = probe()
            examples = {}
            for operation, coordinates in zip(("strengthen", "weaken"), proposal[1:]):
                if coordinates:
                    row, col = coordinates[0]
                    examples[operation] = {
                        "row": row, "col": col,
                        "before": previous[row, col].item(), "after": snapshot[row, col].item(),
                    }
            print(json.dumps(dict(signal_id=signal_id, prompt=prompt,
                                  read_version=event.version, committed_version=committed,
                                  strengthen=len(proposal[1]), weaken=len(proposal[2]),
                                  changed=int((snapshot != previous).sum()), examples=examples,
                                  frozen_max_delta_p=max(abs(a-b) for a,b in zip(before, frozen)),
                                  p_before=before, p_after=after,
                                  choice_before="AB"[int(before[1] > before[0])],
                                  choice_after="AB"[int(after[1] > after[0])],
                                  delta_p_A=after[0]-before[0],
                                  projection_max_abs_change=(after_y-before_y).abs().max().item(),
                                  hormonal_state=asdict(event.hormonal_state), duplicate_replay_ok=True)), flush=True)
    if args.save_model:
        model.save_pretrained(args.save_model)
        tokenizer.save_pretrained(args.save_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model", help="Local Qwen2-format model and tokenizer directory")
    parser.add_argument("--signal", action="append", help="Repeat to submit successive signals")
    parser.add_argument("--hormone-profile", help="JSON with normalized levels and receptor row sensitivities")
    parser.add_argument("--save-model", help="New directory for the resulting weights and tokenizer")
    args = parser.parse_args()
    if args.save_model:
        from pathlib import Path
        Path(args.save_model).mkdir(parents=True, exist_ok=False)
    run(args)
