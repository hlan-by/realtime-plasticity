"""Event-time modulation of local plasticity. Levels and sensitivities are simulator units."""
from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class HormoneState:
    levels: tuple = ()
    # (destination row, multiplier for strengthening, multiplier for weakening)
    gains: tuple = ()

    def rates(self, rows, alpha, beta):
        import torch
        if not self.gains:
            return alpha, beta
        modulation = {r: (a, b) for r, a, b in self.gains}
        factors = [modulation.get(int(r), (1., 1.)) for r in rows]
        return (alpha*torch.tensor([a for a, _ in factors]), beta*torch.tensor([b for _, b in factors]))


def load_profile(path, steps, width):
    if path is None:
        return [HormoneState()] * steps
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    known = {h["id"] for h in json.loads((Path(__file__).parent/"body_interfaces.json").read_text(
        encoding="utf-8"))["hormones"] if "same_signal_as" not in h}
    if len(data["levels"]) not in (1, steps):
        raise ValueError("Provide one constant snapshot or one snapshot per signal")
    rules = data["receptors"]
    seen = set()
    for rule in rules:
        hormone = rule["hormone"]
        if hormone not in known:
            raise ValueError(f"Unknown hormone {hormone}")
        for row in rule["rows"]:
            if type(row) is not int or not 0 <= row < width or (row,hormone) in seen:
                raise ValueError("Invalid or duplicate receptor row")
            seen.add((row,hormone))
        if not all(math.isfinite(rule[k]) for k in ("strengthen","weaken")):
            raise ValueError("Nonfinite receptor sensitivity")
    snapshots = []
    for levels in data["levels"]:
        if any(key not in known or not math.isfinite(level) or not 0 <= level <= 1
               for key,level in levels.items()):
            raise ValueError("Hormone activities must be known and normalized to [0,1]")
        gains = {}
        for rule in rules:
            level = levels.get(rule["hormone"], 0)
            for row in rule["rows"]:
                a,b = gains.get(row,(1.,1.))
                gains[row] = (a+level*rule["strengthen"], b+level*rule["weaken"])
        subtotal = tuple((row,max(0.,min(2.,a)),max(0.,min(2.,b))) for row,(a,b) in sorted(gains.items()))
        snapshots.append(HormoneState(tuple(sorted(levels.items())), subtotal))
    return snapshots if len(snapshots)==steps else snapshots*steps
