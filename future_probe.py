"""Learn the delayed value of inspecting two possible sources of energy."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

import torch
import transformers
from safetensors.torch import load_file, save_file

from active_probe import ACTIONS, context
from closed_loop import DELAY, DRAIN, VOLUME, feedback_order
from compound_figure import ROOT
from drive_probe import SPEND, Valuation, debit, distance
from organism import Action
from outcome_repair import Acquisition, consensus, environment, run
from prototype_stream import HELD_OUT, MARKS, digest, extract, subset
from qwen_online import MODEL, REVISION
from robot_feeding import Cartridge, PumpRobot


TRAIN = tuple(range(901, 933))
TEST = tuple(range(933, 965))
STARTS = (21, 24, 30)
LAGS = (3, 4)
LOCK = 3
END = 18
FLIP = .15
ROLES = ("wait", "higher", "lower")
CONTROLS = 64
MODES = ("learned", "immediate", "always", "withheld", "other", "shuffled")


class ReturnTable:
    """Monte Carlo action values. A trace contains only observables and the choice."""
    def __init__(self):
        self.values = torch.zeros(len(STARTS), len(LAGS), len(ROLES), dtype=torch.float64)
        self.counts = torch.zeros_like(self.values, dtype=torch.int64)

    def update(self, trace, outcome):
        energy, delay, role = trace
        k = STARTS.index(energy), LAGS.index(delay), ROLES.index(role)
        self.counts[k] += 1
        self.values[k] += (outcome - float(self.values[k])) / int(self.counts[k])

    def choose(self, energy, delay):
        if energy < SPEND:
            return "wait"
        k = STARTS.index(energy), LAGS.index(delay)
        if not bool(self.counts[k].all()):
            return "wait"
        return ROLES[int(self.values[k].argmax())]

    def snapshot(self):
        return dict(values=self.values.clone(), counts=self.counts.clone())

    @classmethod
    def load(cls, saved):
        policy = cls()
        policy.values.copy_(saved["values"])
        policy.counts.copy_(saved["counts"])
        return policy


def choose_line(candidates, expected, reference, action, reading, fallback):
    """Infer the left identity from one bit, then consult measured pump yields."""
    if reading is None:
        return fallback
    match = [a for a in candidates if reference[a][action] == reading]
    if len(match) != 1 or any(expected.get(a) is None for a in candidates):
        return fallback
    left = match[0]
    right = next(a for a in candidates if a != left)
    if expected[left] == expected[right]:
        return fallback
    return int(expected[right] > expected[left])


def setup(features, seed, n, prior):
    reverse = seed % 2
    classes = environment("original", reverse)
    agent = Acquisition(seed)
    history = run(features, seed, classes, agent, "learn")
    addresses = [agent.bank.nearest(v)[0] for v in features["filtered"][:8]]
    if None in addresses or len(set(addresses)) != 8:
        raise ValueError("Original descriptions did not separate")
    expected = {a: consensus(agent.samples[a]) for a in addresses}
    actual = {a: (20 if classes[i] == 0 else 2) for i, a in enumerate(addresses)}
    rng = random.Random(seed + 410000)
    fixtures = []
    for _ in range(n):
        # The environment presents a pair in arbitrary order, with hidden plumbing.
        pair = [rng.choice(addresses[::2]), rng.choice(addresses[1::2])]
        rng.shuffle(pair)
        a, b = pair
        reference = {a: {sensor: rng.randrange(2) for sensor in ACTIONS}}
        reference[b] = reference[a].copy()
        reference[b][rng.choice(ACTIONS)] ^= 1
        cells = {sensor: context(Counter({a: 1, b: 1}), reference, sensor) for sensor in ACTIONS}
        ranked = sorted(ACTIONS, key=lambda sensor: -prior.information.mean[cells[sensor]])
        lines = pair.copy()
        rng.shuffle(lines)
        fixtures.append(dict(pair=pair, reference=reference, cells=cells, ranked=ranked,
                             lines=lines, fallback=rng.randrange(2), flip=rng.random() < FLIP))
    return dict(seed=seed, addresses=addresses, expected=expected, actual=actual, fixtures=fixtures,
                pumps=sum(e["pump"] for e in history))


def episode(memory, fixture, start, lag, role, withhold=False, extra_delay=0):
    """Lock a single supply line, then meter five portions without changing lines."""
    f = fixture
    robot = PumpRobot({}, tank=48, energy=start)
    action = None if role == "wait" else f["ranked"][ROLES.index(role)-1]
    if action is not None:
        debit(robot, 0)
    levels = [robot.sense()["energy"]]
    reading = line = stopped = None
    converted = []
    for tick in range(1, END+1):
        # A delivery may cover exact exhaustion on the same tick, never a prior deficit.
        if robot.levels["energy"] < DRAIN:
            stopped = tick
            break
        robot.levels["energy"] -= DRAIN
        for m in robot.step(tick):
            if m.channel == "energy":
                converted.append([tick, m.action_id, m.after-m.before])
        if robot.levels["energy"] == 0:
            stopped = tick
            break
        if action is not None and tick == lag:
            reading = f["reference"][f["lines"][0]][action] ^ int(f["flip"])
        if tick == LOCK:
            line = choose_line(f["pair"], memory["expected"], f["reference"], action,
                               None if withhold else reading, f["fallback"])
        if tick in range(LOCK, LOCK+5*DELAY, DELAY):
            # Only the simulator applies the hidden connection and the true yield.
            units = memory["actual"][f["lines"][line]]
            robot.cartridges["feed"] = Cartridge(VOLUME, units, DELAY + extra_delay)
            robot.step(tick, Action(f"pump-{tick}", str(tick), "feed", "pump"))
        levels.append(robot.sense()["energy"])
    levels.extend([0] * (END+1-len(levels)))
    return dict(start=start, lag=lag, role=role, action=action, reading=reading, line=line,
                levels=levels, converted=converted, stopped=stopped,
                value=-mean(distance(e) for e in levels), recovered=distance(levels[-1]) == 0)


def shuffle_values(rows, replicate):
    """Reassign observed returns within each balance and lag, never across contexts."""
    table = ReturnTable()
    for start in STARTS:
        for lag in LAGS:
            group = [r for r in rows if r["start"] == start and r["lag"] == lag]
            rng = random.Random(510000+replicate*1000+start*10+lag)
            order = feedback_order(len(group), rng)
            for row, index in zip(group, order, strict=True):
                table.update((start, lag, row["role"]), group[index]["value"])
    return table


def decisions(table):
    return [[table.choose(e, lag) for lag in LAGS] for e in STARTS]


def evaluate(cache, prior, full=False):
    policy = ReturnTable()
    report = dict(train=TRAIN, test=TEST, starts=STARTS, lags=LAGS, lock=LOCK, horizon=END,
                  drain=DRAIN, spend=SPEND, flip=FLIP, roles=ROLES, calibration=[], training=[],
                  runs=[], controls=CONTROLS)
    training = report["training"]
    for seed in TRAIN:
        memory = setup(subset(cache, MARKS), seed, 24, prior)
        report["calibration"].append(memory)
        rng = random.Random(seed + 430000)
        for start in STARTS:
            for lag in LAGS:
                roles = list(ROLES) * 8
                rng.shuffle(roles)
                for i, role in enumerate(roles):
                    trace = start, lag, role
                    row = episode(memory, memory["fixtures"][i], *trace)
                    policy.update(trace, row["value"])
                    if not full:
                        row = {k: row[k] for k in ("start", "lag", "role", "value", "recovered")}
                    training.append(dict(seed=seed, index=i, **row))
    report.update(values=policy.values.tolist(), counts=policy.counts.tolist(),
                  choices=decisions(policy), shuffled=[decisions(shuffle_values(training, j))
                                                     for j in range(CONTROLS)])
    for seed in TEST:
        memory = setup(subset(cache, HELD_OUT), seed, 8, prior)
        rows = []
        report["runs"].append(dict(memory=memory, cases=rows))
        for i, f in enumerate(memory["fixtures"]):
            for si, start in enumerate(STARTS):
                for di, lag in enumerate(LAGS):
                    selected = policy.choose(start, lag)
                    immediate = prior.decide(f["cells"], "light", start, "shared")
                    now = "wait" if immediate is None else ROLES[f["ranked"].index(immediate)+1]
                    plan = dict(learned=selected, immediate=now, always="higher", withheld=selected,
                                other="lower" if selected == "higher" else
                                "higher" if selected == "lower" else "wait",
                                shuffled=report["shuffled"][0][si][di])
                    # Offline comparisons reuse a fixture, its noise and fallback draw.
                    outcomes = {r: episode(memory, f, start, lag, r) for r in ROLES}
                    masked = episode(memory, f, start, lag, selected, withhold=True)
                    stress = episode(memory, f, start, lag, selected, extra_delay=1)
                    if not full and seed != TEST[0]:
                        for result in [*outcomes.values(), masked, stress]:
                            del result["levels"], result["converted"]
                    rows.append(dict(index=i, start=start, lag=lag, plan=plan, outcomes=outcomes,
                                     withheld=masked, stress=stress))
    return report, policy.snapshot()


def summaries(report):
    result = []
    for si, start in enumerate(STARTS):
        for di, lag in enumerate(LAGS):
            cells = [r for d in report["runs"] for r in d["cases"]
                     if r["start"] == start and r["lag"] == lag]
            def stats(rows):
                return dict(n=len(rows), paid=sum(r["action"] is not None for r in rows),
                            recovered=sum(r["recovered"] for r in rows),
                            value=mean(r["value"] for r in rows))
            arms = {m: stats([r[m] if m in ("withheld", "stress") else
                              r["outcomes"][r["plan"][m]] for r in cells]) for m in (*MODES, "stress")}
            null = [stats([r["outcomes"][choices[si][di]] for r in cells])
                    for choices in report["shuffled"]]
            result.append(dict(start=start, lag=lag, arms=arms,
                               shuffled_means={k: mean(v[k] for v in null) for k in ("paid", "recovered", "value")}))
    return result


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cache = extract(args)
    prior = Valuation.load(load_file(str(args.policy)))
    report, saved = evaluate(cache, prior, args.full)
    output = args.output / "future-probe.safetensors"
    save_file(saved, str(output))
    restored = ReturnTable.load(load_file(str(output)))
    if decisions(restored) != report["choices"]:
        raise AssertionError("Reloaded inspection policy changed")
    report.update(summary=summaries(report), base=MODEL, revision=None if args.local_model else REVISION,
                  torch=torch.__version__, transformers=transformers.__version__,
                  checkpoint_sha256=digest(args.checkpoint), adapter_sha256=digest(args.adapter),
                  saved_sha256=digest(output), policy_sha256=digest(args.policy))
    if args.local_model:
        report["local_weights_sha256"] = digest(Path(args.local_model) / "model.safetensors")
    path = args.output / "future-probe.json"
    path.write_text(json.dumps(report, indent=None if args.full else 2, allow_nan=False) + "\n",
                    encoding="utf-8")
    print(report["choices"])
    for row in report["summary"]:
        print(row["start"], row["lag"], row["arms"]["learned"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=ROOT / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "inner-loop.safetensors")
    parser.add_argument("--policy", type=Path, default=ROOT / "drive-probe.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
