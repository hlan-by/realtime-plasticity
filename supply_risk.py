"""Exploratory recalibration for unreliable supply using the logged training actions."""
import argparse
import json
import random
from pathlib import Path
from statistics import mean

from safetensors.torch import load_file, save_file

from future_probe import (LAGS, ROLES, STARTS, ReturnTable, decisions, digest, episode)


RATES = (0., .125, .5)


def memory(row):
    # JSON object keys are strings. Restore only the numeric address maps.
    m = dict(row)
    for k in ("actual", "expected"):
        m[k] = {int(a): v for a, v in row[k].items()}
    m["fixtures"] = [dict(f, reference={int(a): v for a, v in f["reference"].items()})
                     for f in row["fixtures"]]
    return m


def train(report, rate):
    """The learner sees only realized trajectories from the original single actions."""
    rng = random.Random(610016)
    sources = {r["seed"]: memory(r) for r in report["calibration"]}
    table = ReturnTable()
    delayed = 0
    for row in report["training"]:
        m = sources[row["seed"]]
        f = m["fixtures"][row["index"]]
        trace = row["start"], row["lag"], row["role"]
        extra = int(rng.random() < rate)
        delayed += extra
        result = episode(m, f, *trace, extra_delay=extra)
        if not extra and result["value"] != row["value"]:
            raise ValueError("Original calibration trajectory changed")
        table.update(trace, result["value"])
    return table, delayed


def compare(report, table, rate):
    """Integrate over the two delivery times after the policy has been frozen."""
    sources = [memory(row["memory"]) for row in report["runs"]]
    rows = []
    for si, start in enumerate(STARTS):
        for di, lag in enumerate(LAGS):
            chosen = table.choose(start, lag)
            outcomes = {}
            for role in ROLES:
                trials = [[episode(m, f, start, lag, role, extra_delay=extra) for extra in (0, 1)]
                          for m in sources for f in m["fixtures"]]
                recover = [sum(pair[k]["recovered"] for pair in trials) for k in (0, 1)]
                value = [mean(pair[k]["value"] for pair in trials) for k in (0, 1)]
                outcomes[role] = dict(recovery_counts=recover, values=value,
                                      expected_recovered=(1-rate)*recover[0]+rate*recover[1],
                                      expected_value=(1-rate)*value[0]+rate*value[1])
            rows.append(dict(start=start, lag=lag, chosen=chosen, n=len(trials), outcomes=outcomes,
                             original=report["choices"][si][di]))
    return rows


def experiment(path, output):
    report = json.loads(path.read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    results, saved = [], {}
    for i, rate in enumerate(RATES):
        table, delayed = train(report, rate)
        if not rate and (table.values.tolist() != report["values"] or decisions(table) != report["choices"]):
            raise AssertionError("Baseline failed to replay")
        saved.update({f"regime_{i}_{k}": t for k, t in table.snapshot().items()})
        results.append(dict(rate=rate, delayed=delayed, values=table.values.tolist(),
                            choices=decisions(table), cases=compare(report, table, rate)))
        print(rate, delayed, decisions(table))
    target = output / "supply-risk.safetensors"
    save_file(saved, str(target))
    state = load_file(str(target))
    for i, result in enumerate(results):
        restored = ReturnTable.load({k: state[f"regime_{i}_{k}"] for k in ("values", "counts")})
        if decisions(restored) != result["choices"]:
            raise AssertionError("Recalibrated policy changed")
    data = dict(source_sha256=digest(path), saved_sha256=digest(target), results=results)
    (output / "supply-risk.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiment(args.report, args.output)
