"""Audit the published stream with a scalar replay in the eight-prompt Gram matrix."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean


def check(ok, message):
    if not ok:
        raise ValueError(message)


def actions(margins):
    # At exactly equal candidate logits, argmax chooses token A.
    return [v > 0 or (v == 0 and i % 2 == 0) for i, v in enumerate(margins)]


def values(phase):
    return [14 if (i // 2 in ((0, 2) if phase == 0 else (1, 2))) else -4 for i in range(8)]


def audit(report):
    gram, prior = report["gram"], report["prior"]
    table = []
    for run in report["runs"]:
        for arm, series in run["arms"].items():
            coeff = [0.] * 8
            def predicted():
                return [p + sum(c*g for c, g in zip(coeff, row)) for p, row in zip(prior, gram)]
            def agree(a, b):
                check(max(abs(x-y) for x, y in zip(a, b)) < 0.0001, "margin replay")
            pay = [[], []]
            anchors, targets, clips = [], [], 0
            next_choice, immediate = [], []
            past = {}
            for number, (block, record) in enumerate(zip(run["blocks"], series["records"], strict=True)):
                phase, events = block["phase"], block["events"]
                check(phase == number // report["phase_blocks"], "phase mismatch")
                check([e["id"] for e in events] == list(range(4 * number, 4 * number + 4)),
                      "event IDs out of order")
                correct = [v > 0 for v in values(phase)]
                agree(predicted(), record["before"])
                decisions = actions(record["before"])
                measured = {e["id"]: e["payoff"] for e in events}
                sources = [u["source"] for u in record["updates"]]
                if arm == "shuffled":
                    check(set(sources) == set(measured) and
                          all(s != e["id"] for s, e in zip(sources, events)) and
                          sum(measured[s] == e["payoff"] for s, e in zip(sources, events)) == 2,
                          "unbalanced permutation")
                else:
                    check(sources == [e["id"] for e in events], "mislinked outcome")
                for e in events:
                    i = e["row"]
                    check(e["payoff"] == values(phase)[i], "simulator value mismatch")
                    check(e["tick"] + 3 == e["due"] <= block["release"], "premature release")
                    pay[phase].append(e["payoff"] if decisions[i] else 0)
                    if (phase, i) in past:
                        old = past[phase, i]
                        next_choice.append(int(decisions[i] == correct[i]) - int(old == correct[i]))
                for e, change in zip(events, record["updates"], strict=True):
                    i = e["row"]
                    check(change["id"] == e["id"], "update ID mismatch")
                    agree([predicted()[i]], [change["before"]])
                    if arm != "frozen":
                        coeff[i] += report["step"] * (1 if measured[change["source"]] > 0 else -1)
                        norm = sqrt(max(0, sum(c*(p-b) for c,p,b in zip(coeff,predicted(),prior))))
                        check((norm > report["cap"]) == change["clipped"], "clipping mismatch")
                        if norm > report["cap"]:
                            coeff = [c * report["cap"] / norm for c in coeff]
                            clips += 1
                    agree([predicted()[i]], [change["after"]])
                    immediate.append((change["after"] - change["before"]) * (1 if correct[i] else -1))
                    past[phase, i] = decisions[i]
                agree(predicted(), record["after"])
                norm = sqrt(max(0, sum(c*(p-b) for c,p,b in zip(coeff,predicted(),prior))))
                agree([norm], [record["weight_norm"]])
                chosen = actions(record["after"])
                anchors.append(sum(chosen[i] == correct[i] for i in range(4,8)))
                targets.append(sum(chosen[i] == correct[i] for i in range(4)))
            cut = report["phase_blocks"]
            stable = next((i+1 for i in range(cut) if min(targets[cut+i:]) == 4), None)
            table.append(dict(seed=run["seed"], arm=arm, gain_1=mean(pay[0]), gain_2=mean(pay[1]),
                              anchor_before=anchors[cut-1], anchor_min=min(anchors[cut:]),
                              anchor_end=anchors[-1], targets_before=targets[cut-1],
                              targets_end=targets[-1], stable_reversal_block=stable,
                              clips=clips, final_norm=series["records"][-1]["weight_norm"],
                              next_improved=next_choice.count(1), next_worsened=next_choice.count(-1),
                              next_total=len(next_choice), immediate_correct_direction=sum(x>0 for x in immediate),
                              update_us=series["median_update_us"]))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.report.read_text(encoding="utf-8"))), indent=2))
