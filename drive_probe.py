"""Learn the cost of inspection from the same reserve that feeds the pump loop."""
import argparse
import json
import random
from pathlib import Path
from statistics import mean

import torch
import transformers
from safetensors.torch import load_file, save_file

from active_probe import ACTIONS, COST, Policy, context, prepare, resolve
from closed_loop import (DELAY, DRAIN, DRIVE, VOLUME, Sensors, feedback_order,
                         probability, state_index)
from compound_figure import ROOT
from insight_access import Access, encounters, score
from organism import Action
from outcome_repair import identities, transitions
from prototype_stream import HELD_OUT, MARKS, digest, extract, subset
from qwen_online import MODEL, REVISION
from robot_feeding import Cartridge, PumpRobot


TRAIN = tuple(range(801, 833))
TEST = tuple(range(833, 865))
STARTS = (30, 65, 95)
SPEND = 6
SCALE = 20.
MODES = ("wait", "information", "shared", "shuffled", "no_bonus", "consumption",
         "discard", "local_cost")
BANDS = ("shortage", "in_range", "excess")


def distance(energy):
    return DRIVE.deviation("energy", energy).magnitude


def band(energy):
    d = DRIVE.deviation("energy", energy)
    return 0 if d.shortage else 2 if d.excess else 1


def debit(robot, tick):
    before = robot.sense()["energy"]
    if before < SPEND:
        raise ValueError("Insufficient reserve")
    receipt = robot.change(f"probe-{tick}", "payment", tick, "energy", -SPEND)
    return distance(receipt.before) - distance(receipt.after)


class Valuation:
    """The learned inspection gains are held fixed while bodily effects are learned."""
    def __init__(self, information):
        self.information = information
        self.effects = [0.] * 3
        self.counts = [0] * 3
        self.edge = [0.] * SPEND
        self.seen = [0] * SPEND

    def update(self, energy, effect):
        i = band(energy)
        self.counts[i] += 1
        self.effects[i] += (effect - self.effects[i]) / self.counts[i]
        # Learn the actual debit effect near the lower boundary on the same receipts.
        offset = energy - DRIVE.ranges["energy"][0]
        if 0 <= offset < SPEND:
            self.seen[offset] += 1
            self.edge[offset] += (effect - self.edge[offset]) / self.seen[offset]

    def decide(self, cells, tie, energy, mode):
        if mode not in MODES:
            raise ValueError(mode)
        if energy < SPEND or mode == "wait":
            return None
        effect = self.effects[band(energy)] / SCALE
        if mode == "information":
            effect = 0.
        if mode == "local_cost" and band(energy) == 1:
            offset = energy - DRIVE.ranges["energy"][0]
            if offset < SPEND and self.seen[offset]:
                effect = self.edge[offset] / SCALE
        if mode in ("no_bonus", "local_cost"):
            effect = min(0., effect)
        if mode == "consumption":
            return tie if effect > COST else None
        return self.information.choose(cells, tie, 1, price=COST-effect)

    def snapshot(self):
        return dict(**self.information.snapshot(), counts=torch.tensor(self.counts),
                    effects=torch.tensor(self.effects, dtype=torch.float64),
                    edge=torch.tensor(self.edge, dtype=torch.float64), seen=torch.tensor(self.seen))

    @classmethod
    def load(cls, saved):
        policy = cls(Policy.load(saved))
        policy.counts = saved["counts"].tolist()
        policy.effects = saved["effects"].tolist()
        policy.edge = saved["edge"].tolist()
        policy.seen = saved["seen"].tolist()
        return policy


def learn(information, receipts):
    linked, shuffled = Valuation(information), Valuation(information)
    order = feedback_order(len(receipts), random.Random(80201))
    for row, index in zip(receipts, order, strict=True):
        linked.update(row["energy"], row["effect"])
        shuffled.update(row["energy"], receipts[index]["effect"])
        row["shuffled_source"] = index
    return linked, shuffled


def environment(agent, queries, data, features):
    # The controller receives contexts and a balance. Hidden sensor properties
    # are used only by the simulator when it schedules the chosen return.
    props = {k: obj for k, obj, _ in queries}
    cells = {key: {a: context(c, data["reference"], a) for a in ACTIONS}
             for key, c in data["votes"].items()}
    keys = [agent.access.aliases.nearest(v)[0] for v in features["filtered"][16:]]
    return dict(props=props, cells=cells, keys=keys, reference=data["reference"], votes=data["votes"])


def simulate(agent, world, features, seed, start, policy, mode):
    robot = PumpRobot({}, tank=48, energy=start)
    access = Access.restore(agent.access.snapshot())
    draws = list(encounters(seed, 310000))
    randomizer = random.Random(seed + 320000)
    pending, used, records = {}, set(), []
    for tick in range(len(draws) + DELAY):
        if tick:
            robot.levels["energy"] = max(0, robot.levels["energy"] - DRAIN)
        for measurement in robot.step(tick):
            if measurement.channel == "energy":
                record = records[tick-DELAY]
                if measurement.action_id != record["pump_id"]:
                    raise AssertionError("Wrong pump trace")
                record.update(converted=tick, received=measurement.after-measurement.before)
        if tick in pending:
            row, reading = pending.pop(tick)
            k = row["key"]
            address, gain = resolve(world["votes"][k], world["reference"], row["action"], reading)
            if mode == "discard":
                row["discarded"] = True
                address, gain = access.links.get(k), 0.
            if address is None:
                access.links.pop(k, None)
            else:
                access.links[k] = address
            row.update(due=tick, reading=reading, gain=gain, revised=address)
        if tick >= len(draws):
            continue
        i, draw = draws[tick]
        key = world["keys"][i]
        tie, explore = randomizer.choice(ACTIONS), randomizer.random()
        before = robot.sense()["energy"]
        available = key not in used
        action = None
        if available:
            if mode == "explore":
                if before >= SPEND and explore < .25:
                    action = tie
            else:
                action = policy.decide(world["cells"][key], tie, before, mode)
        row = dict(tick=tick, figure=i, key=key, energy=before, available=available, tie=tie,
                   action=action, effect=0, gain=0.)
        records.append(row)
        if action is not None:
            row["effect"] = debit(robot, tick)
            used.add(key)
            pending[tick+DELAY] = row, world["props"][key][action]
        sensors = Sensors(**robot.sense())
        state = state_index(sensors)
        address = access.links.get(key)
        prior = float(features["prior"][state, 16+i])
        chance = probability(score(agent.bank, state, address, prior))
        row.update(balance=sensors.energy, tank=sensors.tank, state=state, address=address,
                   prior=prior, probability=chance, draw=draw, pump=draw < chance)
        if row["pump"]:
            name = "cartridge"
            robot.cartridges[name] = Cartridge(VOLUME, 20 if i % 2 == 0 else 2, DELAY)
            act = Action(f"pump-{tick}", str(tick), name, "pump")
            robot.step(tick, act)
            row["pump_id"] = act.action_id
    if robot.pending or pending:
        raise AssertionError("Outstanding actions")
    return access, records


def metrics(records):
    actions = [e for e in records if e["action"] is not None]
    return dict(probes=len(actions), spent=len(actions)*SPEND,
                by_band=[sum(band(e["energy"]) == j for e in actions) for j in range(3)],
                zero_gain=sum(e["gain"] == 0 for e in actions),
                gain=sum(e["gain"] for e in actions), effect=sum(e["effect"] for e in actions),
                in_range=sum(distance(e["energy"]) == 0 for e in records),
                empty=sum(e["energy"] == 0 for e in records),
                distance=mean(distance(e["energy"]) for e in records),
                excess=sum(band(e["energy"]) == 2 for e in records),
                pumps=sum(e["pump"] for e in records),
                overfills=sum(e["pump"] and e["tank"] + VOLUME > 60 for e in records))


def evaluate(cache, information, full=False):
    report = dict(train=TRAIN, test=TEST, starts=STARTS, spend=SPEND, scale=SCALE,
                  price=COST, delay=DELAY, bands=BANDS, receipts=[], runs=[])
    if full:
        report["exploration"] = []
    features = subset(cache, MARKS)
    for seed in TRAIN:
        agent, queries, data = prepare(features, seed, False)
        world = environment(agent, queries, data, features)
        for start in STARTS:
            _, rows = simulate(agent, world, features, seed, start, None, "explore")
            for row in rows:
                if row["action"] is not None:
                    report["receipts"].append(dict(seed=seed, start=start, tick=row["tick"],
                                                   energy=row["energy"], effect=row["effect"]))
            if full:
                report["exploration"].append(dict(seed=seed, start=start, events=rows))
    linked, shuffled = learn(information, report["receipts"])
    report.update(information=information.mean, effects=linked.effects, counts=linked.counts,
                  shuffled_effects=shuffled.effects, edge=linked.edge, seen=linked.seen)
    features = subset(cache, HELD_OUT)
    for seed in TEST:
        agent, queries, data = prepare(features, seed, False)
        world = environment(agent, queries, data, features)
        cases = []
        for key in world["keys"]:
            cells = world["cells"][key]
            cases.append(dict(key=key, cells=cells, choices={
                mode: [policy.decide(cells, "light", level, mode) for level in STARTS]
                for mode, policy in (("shared", linked), ("shuffled", shuffled),
                                     ("information", linked), ("no_bonus", linked))}))
        entry = dict(seed=seed, cases=cases, initial=data["initial"], original=data["original"],
                     keys=data["keys"], reference=data["reference"], votes=data["votes"], arms=[])
        report["runs"].append(entry)
        for start in STARTS:
            for mode in MODES:
                policy = shuffled if mode == "shuffled" else linked
                access, events = simulate(agent, world, features, seed, start, policy, mode)
                final = identities(features, agent.bank, access)
                row = dict(start=start, mode=mode, final=final,
                           transitions=transitions(entry["initial"], final, [i % 2 for i in range(8)]),
                           total=metrics(events), inspections=[e for e in events if e["action"]])
                if full or seed == TEST[0]:
                    row["events"] = events
                entry["arms"].append(row)
    return report, linked.snapshot()


def verify(saved, report, cache):
    policy = Valuation.load(saved)
    for entry in report["runs"]:
        for case in entry["cases"]:
            if [policy.decide(case["cells"], "light", level, "shared") for level in STARTS] != case["choices"]["shared"]:
                raise AssertionError("Reloaded intervention changed")
    features = subset(cache, HELD_OUT)
    agent, queries, data = prepare(features, TEST[0], False)
    world = environment(agent, queries, data, features)
    for row in report["runs"][0]["arms"]:
        if row["mode"] in ("shared", "local_cost"):
            _, events = simulate(agent, world, features, TEST[0], row["start"], policy, row["mode"])
            if events != row["events"]:
                raise AssertionError("Reloaded choices changed")


@torch.no_grad()
def experiment(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    cache = extract(args)
    policy = Policy.load(load_file(str(args.policy)))
    report, saved = evaluate(cache, policy, args.full)
    output = args.output / "drive-probe.safetensors"
    save_file(saved, str(output))
    verify(load_file(str(output)), report, cache)
    report.update(base=MODEL, revision=None if args.local_model else REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, checkpoint_sha256=digest(args.checkpoint),
                  adapter_sha256=digest(args.adapter), saved_sha256=digest(output),
                  policy_sha256=digest(args.policy))
    if args.local_model:
        report["local_weights_sha256"] = digest(Path(args.local_model) / "model.safetensors")
    path = args.output / "drive-probe.json"
    path.write_text(json.dumps(report, indent=None if args.full else 2, allow_nan=False) + "\n",
                    encoding="utf-8")
    print(report["effects"], report["shuffled_effects"])
    for mode in MODES:
        rows = [r for s in report["runs"] for r in s["arms"] if r["mode"] == mode]
        print(mode, sum(r["total"]["probes"] for r in rows),
              mean(r["total"]["in_range"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--adapter", type=Path, default=ROOT / "initial-linked.safetensors")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "inner-loop.safetensors")
    parser.add_argument("--policy", type=Path, default=ROOT / "active-probe.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    experiment(parser.parse_args())
