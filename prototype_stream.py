"""Online formation of an open set of prototypes and delayed learning of action values."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file, save_file

from closed_loop import (CAP, STEP, STATES, Sensors, feedback_order, play, probability, prompts, summarize)
from compound_figure import ROOT
from initial_training import Readout, candidate_weights, encode, load_base
from qwen_online import MODEL, REVISION
from trace_probe import digest


SEEDS = tuple(range(401, 413))
MARKS = (("red", "circle"), ("red", "square"), ("blue", "square"), ("blue", "circle"),
         ("green", "circle"), ("green", "square"), ("yellow", "square"), ("yellow", "circle"))
HELD_OUT = (("black", "triangle"), ("black", "star"), ("white", "star"), ("white", "triangle"),
            ("pink", "triangle"), ("pink", "star"), ("purple", "star"), ("purple", "triangle"))
SHADES = dict(red="scarlet", blue="azure", green="emerald", yellow="golden",
              black="ebony", white="ivory", pink="rose", purple="violet")
FUNCTION_WORDS = frozenset("a an with by in and".split())
# Length, number of available markings, wording. Only the simulator sees this schedule.
BLOCKS = ((48, 2, "original"), (48, 4, "original"), (48, 6, "original"), (48, 8, "original"),
          (96, 8, "reordered"), (96, 8, "paraphrase"), (96, 8, "original"))
THRESHOLD = 0.70
ARMS = ("linked", "shuffled", "frozen", "single")


def describe(mark, wording):
    colour, shape = mark
    if wording == "original":
        return f"with a {colour} {shape}"
    if wording == "reordered":
        return f"marked by a {shape} in {colour}"
    if wording != "paraphrase":
        raise ValueError(wording)
    shade = SHADES[colour]
    if shape == "circle":
        return f"bearing a round {shade} mark"
    article = "an" if shade[0] in "aeiou" else "a"
    detail = {"square": "four equal sides and four right angles",
              "triangle": "three sides", "star": "five points"}[shape]
    return f"bearing {article} {shade} mark with {detail}"


def vocabulary(marks):
    return [describe(mark, wording) for wording in ("original", "reordered", "paraphrase")
            for mark in marks]


def extract(args):
    tokenizer, base = load_base(args.local_model)
    adapter = Readout(base.config.hidden_size).eval()
    adapter.load_state_dict(load_file(str(args.adapter)))
    saved = load_file(str(args.checkpoint))
    layer = base.model.layers[-1].mlp.down_proj
    indices = saved["rows"][:, None], saved["cols"]
    if not torch.equal(layer.weight[indices], saved["original"]):
        raise ValueError("Incompatible checkpoint")
    layer.weight[indices] = saved["learned"]
    embeddings = base.get_input_embeddings()

    def vector(phrase, omit):
        words = [word for word in phrase.split() if word not in omit]
        ids = tokenizer.encode(" " + " ".join(words), add_special_tokens=False)
        return F.normalize(F.normalize(embeddings(torch.tensor(ids)), dim=-1).mean(0), dim=0)

    phrases = vocabulary(MARKS) + vocabulary(HELD_OUT)
    hidden = encode(prompts(phrases), tokenizer, base)
    logits = adapter(hidden, candidate_weights("AB", tokenizer, base))
    gap = (logits[:, 0] - logits[:, 1]).reshape(len(STATES), len(phrases), 2)
    prior = (gap[..., 0] - gap[..., 1]) / 2
    # No ensemble centring or reference list is needed by the online learner.
    return dict(prior=prior, filtered=torch.stack([vector(p, FUNCTION_WORDS) for p in phrases]),
                raw=torch.stack([vector(p, ()) for p in phrases]))

class Bank:
    """Append-only addresses keep pending credit valid while the centres move."""
    def __init__(self, threshold=THRESHOLD):
        self.threshold = threshold
        self.sums = None
        self.centres = None
        self.weights = torch.zeros(len(STATES), 0)
        self.counts = []

    def nearest(self, vector):
        if not self.counts:
            return None, None
        similarity, index = (self.centres @ vector).max(0)
        score = float(similarity)
        return (int(index) if score >= self.threshold else None), score

    def observe(self, vector):
        index, score = self.nearest(vector)
        created = index is None
        if created:
            index = len(self.counts)
            self.counts.append(1)
            self.weights = F.pad(self.weights, (0, 1))
            if self.sums is None:
                self.sums = vector[None].clone()
                self.centres = self.sums.clone()
            else:
                self.sums = torch.cat((self.sums, vector[None]))
                self.centres = torch.cat((self.centres, vector[None]))
        else:
            self.counts[index] += 1
            self.sums[index] += vector
            self.centres[index] = F.normalize(self.sums[index], dim=0)
        return index, score, created

    def credit(self, event, payoff):
        state, index = event["state"], event["address"]
        if payoff:
            hormones = Sensors(event["energy"], event["tank"]).modulation()
            up, down = hormones.rates([0], STEP, STEP)
            row = self.weights[state]
            row[index] += float(up[0] if payoff > 0 else -down[0])
            row.div_(max(1., float(row.norm()) / CAP))

    def snapshot(self):
        return dict(sums=self.sums.clone(), weights=self.weights.clone(),
                    counts=torch.tensor(self.counts), threshold=torch.tensor(self.threshold, dtype=torch.float64))

    @classmethod
    def restore(cls, saved):
        bank = cls(float(saved["threshold"]))
        bank.sums = saved["sums"].clone()
        bank.centres = F.normalize(bank.sums, dim=-1)
        bank.weights = saved["weights"].clone()
        bank.counts = saved["counts"].tolist()
        return bank


class Agent:
    def __init__(self, arm, seed, threshold=THRESHOLD):
        self.bank = Bank(-2. if arm == "single" else threshold)
        self.version = 0
        self.batch = []
        self.arm = arm
        self.random = random.Random(seed + 10000)

    def choose(self, state, vector, prior):
        address, score, created = self.bank.observe(vector)
        value = float(self.bank.weights[state, address])
        return dict(address=address, similarity=score, created=created, prior=prior,
                    value=value, margin=prior + value)

    def observe(self, event, tick):
        if self.arm != "frozen":
            self.batch.append(event)
            if len(self.batch) == 4:
                self.release(tick)

    def release(self, tick):
        order = range(len(self.batch))
        if self.arm == "shuffled":
            order = feedback_order(len(self.batch), self.random)
        for event, idx in zip(self.batch, order):
            source = self.batch[idx]
            self.bank.credit(event, source["reward"])
            self.version += int(source["reward"] != 0)
            event.update(source=source["tick"], commit_tick=tick, version=self.version)
        self.batch.clear()


def stream(seed, marks):
    rng = random.Random(seed)
    for length, available, wording in BLOCKS:
        for _ in range(length // available):
            order = list(range(available))
            rng.shuffle(order)
            for figure in order:
                yield figure, describe(marks[figure], wording), rng.random()


class Interface:
    """Hide the simulator's yield slot from the learner."""
    def __init__(self, agent, observations):
        self.agent = agent
        self.observations = iter(observations)

    @property
    def version(self):
        return self.agent.version

    @property
    def weights(self):
        return self.agent.bank.weights

    def decision(self, state, cue):
        vector, scores = next(self.observations)
        return self.agent.choose(state, vector, float(scores[state]))

    def remember(self, event):
        # The decision already stores its state and immutable address.
        pass

    def observe(self, event, tick):
        self.agent.observe(event, tick)

    def release(self, tick):
        self.agent.release(tick)


def grouping(figures, addresses):
    # Evaluate pairs without assigning semantic identities to the bank.
    def pairs(xs):
        return sum(n * (n - 1) // 2 for n in Counter(xs).values())
    shared = pairs(zip(figures, addresses, strict=True))
    same = pairs(figures)
    together = pairs(addresses)
    return dict(references=len(set(addresses)), figures=len(set(figures)),
                merged=together - shared, split=same - shared,
                precision=shared / together if together else None, recall=shared / same if same else None)


def history(figures, addresses):
    results = []
    end = 0
    anchors = {}
    for length, _, _ in BLOCKS:
        start, end = end, end + length
        reused = sum(anchors.get(figures[i]) == addresses[i] for i in range(start, end))
        for i in range(start, end):
            anchors.setdefault(figures[i], addresses[i])
        stats = grouping(figures[:end], addresses[:end])
        stats.update(end=end, reused=reused, new=len(set(addresses[:end])) - len(set(addresses[:start])))
        results.append(stats)
    return results


def trial(cache, seed, reverse, arm, full, marks, threshold):
    inputs = list(stream(seed, marks))
    lookup = {name: (cache["filtered"][i], cache["prior"][:, i]) for i, name in enumerate(vocabulary(marks))}
    agent = Agent(arm, seed, threshold)
    motor = Interface(agent, (lookup[name] for _, name, _ in inputs))
    # In both phases of the body simulator slots 2 and 3 supply 20 and 2 units.
    events = [(2 + (figure % 2 ^ reverse), draw) for figure, _, draw in inputs]
    records, _ = play(motor, events)
    figures = [figure for figure, _, _ in inputs]
    for event, figure in zip(records, figures, strict=True):
        event["figure"] = figure
    blocks = history(figures, [e["address"] for e in records])
    for block, (length, _, _) in zip(blocks, BLOCKS, strict=True):
        part = records[block["end"]-length:block["end"]]
        block.update(summarize(part))
        block["zero_value_flips"] = sum((e["draw"] < probability(e["prior"])) != e["pump"]
                                        for e in part)
    run = dict(seed=seed, reverse=reverse, arm=arm, total=summarize(records), blocks=blocks)
    if full or (seed == SEEDS[0] and not reverse and arm == "linked"):
        run["events"] = records
    return run, agent.bank


def evaluate(cache, full, marks, threshold):
    report = dict(seeds=SEEDS, blocks=BLOCKS, marks=marks, phrases=vocabulary(marks), threshold=threshold,
                  omitted=sorted(FUNCTION_WORDS), runs=[], sensitivity=[])
    snapshot = None
    for seed in SEEDS:
        for reverse in (0, 1):
            for arm in ARMS:
                run, bank = trial(cache, seed, reverse, arm, full, marks, threshold)
                report["runs"].append(run)
                if seed == SEEDS[0] and not reverse and arm == "linked":
                    snapshot = bank.snapshot()
        # The sensory input stream is independent of the chosen actions.
        inputs = list(stream(seed, marks))
        for kind in ("filtered", "raw"):
            lookup = dict(zip(vocabulary(marks), cache[kind], strict=True))
            for cutoff in (0.50, THRESHOLD, 0.80, 0.90):
                bank = Bank(cutoff)
                addresses = [bank.observe(lookup[name])[0] for _, name, _ in inputs]
                blocks = history([f for f, _, _ in inputs], addresses)
                report["sensitivity"].append(dict(seed=seed, kind=kind, threshold=cutoff, blocks=blocks))
    return report, snapshot


def subset(cache, marks):
    offset = 0 if marks == MARKS else len(vocabulary(MARKS))
    part = slice(offset, offset + len(vocabulary(marks)))
    return {key: (value[:, part] if key == "prior" else value[part]) for key, value in cache.items()}


def run_all(cache, full):
    report, tensors = {}, {}
    for key, marks, threshold in (("initial", MARKS, THRESHOLD), ("revised", MARKS, 0.80),
                                  ("held_out", HELD_OUT, 0.80)):
        features = subset(cache, marks)
        result, snapshot = evaluate(features, full, marks, threshold)
        if key == "initial":
            # Same signal-only sweep as in the revised condition.
            del result["sensitivity"]
        bank = Bank.restore(snapshot)
        result["final_matches"] = [bank.nearest(v)[0] for v in features["filtered"]]
        report[key] = result
        tensors.update({key + "_" + name: value for name, value in snapshot.items()})
    return report, tensors


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cache = extract(args)
    report, snapshot = run_all(cache, args.full)
    output = args.output / "prototype-stream.safetensors"
    save_file(snapshot, str(output))
    report.update(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, checkpoint_sha256=digest(args.checkpoint),
                  adapter_sha256=digest(args.adapter), saved_sha256=digest(output))
    if args.local_model:
        report["local_weights_sha256"] = digest(Path(args.local_model) / "model.safetensors")
    path = args.output / "prototype-stream.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key in ("initial", "revised", "held_out"):
        for arm in ARMS:
            rows = [r for r in report[key]["runs"] if r["arm"] == arm]
            print(key, arm, [round(mean(r["blocks"][i]["references"] for r in rows), 2)
                             for i in range(len(BLOCKS))], mean(r["total"]["in_range"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=ROOT / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "inner-loop.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
