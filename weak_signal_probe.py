"""Measure local plasticity below the memory-access threshold on a Qwen projection."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from qwen_online import Event, MODEL, REVISION, WeightOwner, propose


class Memory:
    def __init__(self):
        self.attitudes = {"K7": "+1"}
        self.reads = 0

    def recall(self, figure):
        self.reads += 1
        return self.attitudes.get(figure, "unknown")


def run(local_model):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    src = local_model or MODEL
    options = dict(local_files_only=True) if local_model else dict(revision=REVISION)
    tokenizer = AutoTokenizer.from_pretrained(src, **options)
    model = AutoModelForCausalLM.from_pretrained(
        src, dtype=torch.float32, use_safetensors=True, attn_implementation="eager", **options
    ).eval()
    layer = model.model.layers[-1].mlp.down_proj
    prompt = "Observation: K7."
    tokens = tokenizer(prompt, return_tensors="pt")
    limit = 0.03
    conditions = {}
    # Frozen goes first so both arms start at exactly the same weights.
    for plastic in (False, True):
        owner = WeightOwner(layer.weight)
        memory = Memory()
        records, tracked = [], None
        eligible_mask = owner.block.detach() > 0
        baseline = owner.block.detach()[eligible_mask].clone()
        previous_displacement = 0.0
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as agents:
            for signal_id in range(16):
                score = 0.2
                observed = []

                def capture(module, inputs, output):
                    x = inputs[0][0, -1, :owner.block.shape[1]]
                    y = output[0, -1, :owner.block.shape[0]]
                    observed.append(Event(signal_id, owner.version,
                                          tuple((x > 0.0001).nonzero().flatten().tolist()),
                                          tuple((y > 0.0001).nonzero().flatten().tolist())))

                hook = layer.register_forward_hook(capture)
                try:
                    with torch.inference_mode():
                        model.model(**tokens, use_cache=False)
                finally:
                    hook.remove()
                event, = observed
                proposal = agents.submit(propose, event, owner.eligible).result()
                if tracked is None:
                    if not proposal[1]:
                        raise RuntimeError("No coactive eligible edge for the tracking probe")
                    tracked = proposal[1][0]
                before = owner.block[tracked].item()
                version = owner.commit(proposal) if plastic else owner.version
                reads_before = memory.reads
                current = owner.block.detach()[eligible_mask]
                displacement = ((current - baseline) / baseline).abs().mean().item()
                insight = previous_displacement < limit <= displacement
                previous_displacement = displacement
                attitude = memory.recall("K7") if score > 0.5 or insight else None
                records.append(dict(signal_id=signal_id, score=score,
                                    read_version=event.version, committed_version=version,
                                    strengthen=len(proposal[1]), weaken=len(proposal[2]),
                                    tracked_before=before, tracked_after=owner.block[tracked].item(),
                                    displacement=displacement, insight=insight,
                                    memory_reads=memory.reads-reads_before, attitude=attitude))
        conditions["plastic" if plastic else "frozen"] = dict(tracked_row_col=tracked, records=records)
    return dict(prompt=prompt, revision=None if local_model else REVISION,
                torch=torch.__version__, transformers=transformers.__version__,
                gate_threshold=0.5, activation_threshold=0.0001, insight_threshold=limit,
                conditions=conditions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    print(json.dumps(run(parser.parse_args().local_model), indent=2))
