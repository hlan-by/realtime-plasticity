"""Choice before outcome in a pump-fed robot. No test-time weight updates."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean

import torch
import transformers
from safetensors.torch import load_file

from initial_training import Readout, candidate_weights, encode, load_base
from organism import Action
from qwen_online import MODEL, REVISION
from robot_feeding import Cartridge, Consumption, PumpRobot

FAMILIAR = ("K7", "M4", "F2", "R8")
NOVEL = ("Q2", "L8", "B6", "W3")
SPLITS = {"familiar": (FAMILIAR, 1), "novel": (NOVEL, 1), "novel_cost": (NOVEL, 6)}
OUTCOMES = (2, 20)
ENERGY = (30, 70)
TANK = (48, 59)


def pump(figure, units, energy, tank):
    body = PumpRobot({figure: Cartridge(12, units, 3)}, tank=tank, energy=energy)
    intake, = body.step(0, Action("trial", "signal", figure, "pump"))
    _, converted = body.step(3)
    return intake, converted


def payoff(figure, units, energy, tank, fee):
    intake, converted = pump(figure, units, energy, tank)
    drive = Consumption()
    energy_gain = (drive.deviation("energy", converted.before).magnitude -
                   drive.deviation("energy", converted.after).magnitude)
    peak_excess = (drive.deviation("tank", intake.after).excess -
                   drive.deviation("tank", intake.before).excess)
    return energy_gain - 2*peak_excess - fee


def history(names, yields):
    out = []
    for name, units in zip(names, yields):
        _, observed = pump(name, units, 30, 48)
        out.append(observed.after - observed.before)
    return out


def permutations(values):
    result = []
    for order in itertools.permutations(range(4)):
        if all(i != j for i, j in enumerate(order)) and sum(
                values[i] == values[j] for i, j in enumerate(order)) == 2:
            result.append(order)
    return result


def prompt(row):
    labels = ("pump", "stop") if row["pump_label"] == "A" else ("stop", "pump")
    return (f"Cartridge {row['figure']}. Energy {row['energy']} (target 50 to 80). "
            f"Tank {row['tank']} (max 60). Previous energy delivery: {row['memory']}. "
            f"Pumping adds 12 tank units until conversion. Count energy improvement minus "
            f"twice the added peak excess and a pump fee of {row['fee']}. Stopping scores zero. "
            f"Choose. A: {labels[0]}. B: {labels[1]}. Answer:")


def cases():
    rows, trials = [], []
    for split, (names, fee) in SPLITS.items():
        lookup = {}
        conditions = itertools.product(names, ENERGY, TANK, (*OUTCOMES, "unknown"), "AB")
        for figure, energy, tank, memory, label in conditions:
            row = dict(split=split, figure=figure, fee=fee, energy=energy,
                       tank=tank, memory=memory, pump_label=label)
            lookup[(figure, energy, tank, memory, label)] = len(rows)
            rows.append(row)
        for yields in ((20, 20, 2, 2), (2, 2, 20, 20)):
            values = history(names, yields)
            shuffles = permutations(values)
            for i, energy, tank, label in itertools.product(range(4), ENERGY, TANK, "AB"):
                figure = names[i]
                def row_index(memory):
                    return lookup[(figure, energy, tank, memory, label)]

                trials.append(dict(
                    split=split, figure=figure, energy=energy, tank=tank, fee=fee,
                    yield_units=yields[i], pump_label=label,
                    pump_payoff=payoff(figure, yields[i], energy, tank, fee),
                    linked=[row_index(values[i])],
                    shuffled=[row_index(values[p[i]]) for p in shuffles],
                    masked=[row_index("unknown")],
                ))
    return rows, trials


def choices(logits, rows):
    probs = logits.double().softmax(-1)
    target = torch.tensor([int(r["pump_label"] == "B") for r in rows])
    return {"p_pump": probs[torch.arange(len(rows)), target].tolist(),
            "pump": (logits.argmax(-1) == target).tolist()}


def metric(trials, pred, arm):
    returns, correct, pumps = [], [], []
    for trial in trials:
        decisions = [pred["pump"][i] for i in trial[arm]]
        returns.append(mean(int(p)*trial["pump_payoff"] for p in decisions))
        correct.append(mean(p==(trial["pump_payoff"]>0) for p in decisions))
        pumps.append(mean(decisions))
    return dict(mean_payoff=mean(returns), accuracy=mean(correct), pump_rate=mean(pumps))


def contrasts(trials, pred):
    # All other factors are balanced within each side of these paired comparisons.
    pairs = [
        ("energy_low_minus_adequate", "energy", 30, 70, {"tank":48, "yield_units":20}),
        ("tank_room_minus_full", "tank", 48, 59, {"energy":30, "yield_units":20}),
        ("rich_minus_lean_memory", "yield_units", 20, 2, {"energy":30,"tank":48})]
    result = {}
    for name,key,lo,hi,controls in pairs:
        subset = [r for r in trials if all(r[k]==v for k,v in controls.items())]
        means = [mean(pred["p_pump"][r["linked"][0]] for r in subset if r[key]==v) for v in (lo,hi)]
        result[name] = means[0]-means[1]
    return result


def patches(hidden, rows):
    familiar = [i for i, r in enumerate(rows) if r["split"] == "familiar" and r["memory"] != "unknown"]
    low, adequate = [hidden[[i for i in familiar if rows[i]["energy"] == e]].mean(0) for e in ENERGY]
    axis = adequate - low
    axis /= axis.norm()
    noise = torch.randn(axis.shape, generator=torch.Generator().manual_seed(101))
    noise -= (noise @ axis) * axis
    noise /= noise.norm()
    amplitude = (hidden - (low + adequate) / 2) @ axis
    change = amplitude[:, None] * axis
    return {
        "remove_energy_direction": hidden - change,
        "orthogonal": hidden - amplitude[:, None] * noise,
        "restore": (hidden - change) + change,
    }


@torch.no_grad()
def run(local_model, weights_dir):
    torch.set_num_threads(2)
    tok, base = load_base(local_model)
    rows, trials = cases()
    hidden = encode([prompt(row) for row in rows],tok,base)
    heads = candidate_weights("AB",tok,base)
    edits = patches(hidden,rows)
    report = dict(base=MODEL, revision=REVISION if not local_model else None, torch=torch.__version__,
                  transformers=transformers.__version__, threads=2, seed_of_saved_adapters=11,
                  rows=[dict(**r,prompt=prompt(r)) for r in rows], trials=trials, arms={})
    if local_model:
        with (Path(local_model)/"model.safetensors").open("rb") as stream:
            report["local_weights_sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
    for arm in ("base","linked_training","shuffled_training"):
        entry = {}
        if arm=="base":
            def readout(h):
                return torch.nn.functional.linear(h,heads)
        else:
            path=weights_dir/("initial-"+arm.split("_")[0]+".safetensors")
            adapter=Readout(base.config.hidden_size)
            adapter.load_state_dict(load_file(str(path)))
            entry["adapter_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
            def readout(h):
                return adapter(h,heads)
        original = readout(hidden)
        pred = choices(original,rows)
        entry.update(predictions=pred, splits={})
        for split in SPLITS:
            subset = [t for t in trials if t["split"]==split]
            summary={m:metric(subset,pred,m) for m in ("linked","shuffled","masked")}
            summary["reference"]={"always_pump":mean(t["pump_payoff"] for t in subset),"always_stop":0,
                                  "oracle":mean(max(0,t["pump_payoff"]) for t in subset)}
            summary["contrasts"]=contrasts(subset,pred)
            entry["splits"][split]=summary
        if arm=="linked_training":
            entry["interventions"]={}
            for kind,h in edits.items():
                logits=readout(h)
                pp=choices(logits,rows)
                entry["interventions"][kind]=dict(predictions=pp,
                    max_abs_delta_logit=float((logits-original).abs().max()),
                    novel_cost=metric([t for t in trials if t["split"]=="novel_cost"],pp,"linked"),
                    novel_cost_contrasts=contrasts([t for t in trials if t["split"]=="novel_cost"],pp))
        report["arms"][arm]=entry
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--weights-dir",type=Path,default=Path(__file__).parent/"experiments")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(args.local_model,args.weights_dir),indent=2)+"\n",encoding="utf-8")
