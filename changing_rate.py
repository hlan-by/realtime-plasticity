"""Follow-up on fresh streams after observing suppression of late discoveries."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

from reassessment import (ROOT, LENGTH, PRIOR, Filter, Forecast, Decisions, calibration_bits,
                          fit, calibrate, environment, memory, run, digest)


RENEWAL = 1/128
SEEDS = tuple(range(1501, 1533))


class ChangingRate(Filter):
    """After a transition allow the rate to change while preserving current supply belief."""
    def observe(self, receipt):
        super().observe(receipt)
        b = self.belief
        for i, prior in enumerate(PRIOR):
            keep = (1-RENEWAL)*self.weights[i]
            redraw = RENEWAL*prior
            self.beliefs[i] = (keep*self.beliefs[i]+redraw*b)/(keep+redraw)
            self.weights[i] = keep+redraw


def score(events, states, agent, late):
    paid = [e["paid"] for e in events]
    half = LENGTH//2
    return dict(rate=agent.rate, probes=sum(paid), poor_probes=sum(x and y for x, y in zip(states, paid)),
                recovered=sum(e["recovered"] for e in events), distance=-mean(e["value"] for e in events),
                retries=sum(not x and e["paid"] and e["immediate"] < 0
                            for x, e in zip(paid, events[1:])),
                first=next((i for i, x in enumerate(paid[half:]) if x), None) if late else None)


def aggregate(rows, condition, name):
    arms = [r[name] for r in rows if r["condition"] == condition]
    offsets = [a["first"] for a in arms if a["first"] is not None]
    totals = {k: sum(a[k] for a in arms) for k in ("probes", "poor_probes", "recovered", "retries")}
    return dict(**totals, distance=mean(a["distance"] for a in arms),
                sampled=len(offsets), median=median(offsets) if offsets else None)


def experiment(path, output, full):
    output.mkdir(parents=True, exist_ok=False)
    report = json.loads(path.read_bytes())
    base = fit(calibration_bits())
    values, _ = calibrate(report)
    bank = Decisions(base, values)
    rows = []
    for seed, source in zip(SEEDS, report["runs"], strict=True):
        m = memory(source["memory"])
        prefix = {}
        for condition in ("permanent", "late"):
            states, delays = environment(seed, condition)
            if not states[LENGTH//2-1]:
                raise AssertionError("Expected a prior deterioration in this stress test")
            row = dict(seed=seed, condition=condition)
            for name, agent in [("adaptive", Filter(base)), ("fixed", Filter(base, [0., 0., 1., 0.])),
                                ("changing", ChangingRate(base))]:
                events = run(m, seed, delays, bank, agent)
                first = events[:LENGTH//2]
                if name in prefix and prefix[name] != first:
                    raise AssertionError("Hidden recovery affected earlier actions")
                prefix[name] = first
                row[name] = score(events, states, agent, condition == "late")
                if full or seed == SEEDS[0]:
                    row[name]["events"] = events
                if seed == SEEDS[0] and name == "changing" and condition == "permanent":
                    checkpoint = dict(model=asdict(base), renewal=RENEWAL, posterior=agent.snapshot())
            rows.append(row)
    summary = {}
    for c in ("permanent", "late"):
        summary[c] = {k: aggregate(rows, c, k) for k in ("adaptive", "fixed", "changing")}
        print(c, summary[c])
    restored = ChangingRate(Forecast(**checkpoint["model"]), **checkpoint["posterior"])
    result = dict(source_sha256=digest(path), renewal=RENEWAL, length=LENGTH, checkpoint=checkpoint,
                  next_margin=bank.margin(restored.belief, restored.rate), summary=summary, runs=rows)
    file = output / "changing-rate.json"
    file.write_text(json.dumps(result, indent=None if full else 2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "future-probe.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    experiment(args.source, args.output, args.full)
