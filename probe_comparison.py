"""Evaluate all distinct reallocations of each learned plan from a saved JSON report.

Offline evaluator only. No object identity or unchosen property is available to the policy.
"""
import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean


def identify(row, index, action):
    if action is None:
        return row["initial"][index]
    keys, original = row["keys"], row["original"]
    reference = row["reference"]
    observed = reference[str(original[index])][action]
    votes = row["votes"][str(keys[index])]
    viable = sorted(((n, int(a)) for a, n in votes.items() if reference[a][action] == observed),
                    reverse=True)
    if viable and viable[0][0] >= 4 and (len(viable) == 1 or viable[0][0] - viable[1][0] >= 3):
        return original.index(viable[0][1])
    return None


def plans(actions):
    slots = tuple(range(len(actions)))
    for light in combinations(slots, actions.count("light")):
        remaining = [i for i in slots if i not in light]
        for press in combinations(remaining, actions.count("press")):
            yield ["light" if i in light else "press" if i in press else None for i in slots]


def evaluate(rows):
    observed, expected, corrections = [], [], []
    for row in rows:
        order = row["order"]
        table = [{a: identify(row, i, a) for a in (None, "light", "press")} for i in order]
        for mode, result in row["results"].items():
            for i, choices, event in zip(order, table, result["events"], strict=True):
                if choices[event["action"]] != result["final"][i]:
                    raise ValueError(f"Unexpected final link in {mode} at {row['seed']}")
        actions = [e["action"] for e in row["results"]["learned"]["events"]]

        def score(plan):
            correct = repaired = 0
            for i, choices, a in zip(order, table, plan, strict=True):
                if choices[a] == i:
                    correct += 1
                    repaired += row["initial"][i] not in (None, i)
            return correct, repaired

        observed.append(score(actions))
        scores = [score(plan) for plan in plans(actions)]
        expected.append(mean(n for n, _ in scores))
        corrections.append(mean(k for _, k in scores))
    comparisons = Counter("higher" if n > x else "equal" if n == x else "lower"
                          for (n, _), x in zip(observed, expected, strict=True))
    return dict(correct=sum(n for n, _ in observed), expected_correct=sum(expected),
                repaired=sum(k for _, k in observed), expected_repaired=sum(corrections),
                correct_by_schedule=dict(comparisons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(json.loads(args.report.read_bytes())["test"]), indent=2))
