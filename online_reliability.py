"""Online supply reliability from one deadline observation per pump sequence."""
import argparse
import json
import random
from pathlib import Path
from statistics import mean, median

from future_probe import (DELAY, DRAIN, END, FLIP, LOCK, ROLES, ROOT, SPEND, VOLUME, choose_line,
                          debit, digest, distance, episode)
from organism import Action
from robot_feeding import Cartridge, PumpRobot
from supply_risk import memory


RESERVE = 24
PERIOD = 40
ALPHA = .1
PRIOR = .25
BLOCK = 32
RATES = (.05, .65)
SEEDS = tuple(range(1001, 1033))
MODES = ("recent", "lifetime", "inspect", "wait", "lagged", "shuffled")
STABLE = 3


def calibrate(report):
    """Reuse just the chosen actions at reserve 24 and lag 3, with one timing per trial."""
    sources = {r["seed"]: memory(r) for r in report["calibration"]}
    rng = random.Random(610016)
    samples = [{r: [] for r in ROLES} for _ in range(2)]
    for row in report["training"]:
        delay = int(rng.random() < .5)
        if (row["start"], row["lag"]) != (RESERVE, LOCK):
            continue
        m = sources[row["seed"]]
        f = m["fixtures"][row["index"]]
        role = row["role"]
        outcome = episode(m, f, RESERVE, LOCK, role, extra_delay=delay)
        missed = not any(tick == LOCK + DELAY for tick, _, _ in outcome["converted"])
        if missed != bool(delay):
            raise AssertionError("Deadline unavailable in this calibration context")
        samples[int(missed)][role].append(outcome["value"])
    values = [{r: mean(v) for r, v in group.items()} for group in samples]
    return values, [{r: len(v) for r, v in group.items()} for group in samples]


class Monitor:
    """One persistent forecast. No schedule, switch flag or hidden rate enters the update."""
    def __init__(self, values, probability=PRIOR, count=0):
        self.values = values
        self.probability = probability
        self.count = count

    def scores(self):
        p = self.probability
        return {r: (1-p)*self.values[0][r]+p*self.values[1][r] for r in ROLES}

    def choose(self):
        scores = self.scores()
        return max(scores, key=scores.get)

    def update(self, missed, lifetime=False):
        self.count += 1
        step = 1/(self.count+1) if lifetime else ALPHA
        self.probability += step * (int(missed) - self.probability)

    def snapshot(self):
        return dict(values=self.values, probability=self.probability, count=self.count)


class Confirmation:
    """Hold the last choice until an alternative has led three times in a row."""
    def __init__(self):
        self.current = self.candidate = None
        self.streak = 0

    def choose(self, proposed):
        if self.current is None:
            self.current = proposed
        if proposed == self.current:
            self.candidate, self.streak = None, 0
        else:
            if self.candidate != proposed:
                self.candidate, self.streak = proposed, 0
            self.streak += 1
            if self.streak == STABLE:
                self.current = proposed
                self.candidate, self.streak = None, 0
        return self.current


class Feedback:
    """The lag and shuffle controls consume only completed past blocks."""
    def __init__(self, policy, mode, seed):
        self.policy = policy
        self.mode = mode
        self.rng = random.Random(seed+810000)
        self.buffer = []
        self.ready = []

    def deliver(self, index, missed):
        if self.mode in ("inspect", "wait"):
            return None
        source = index
        if self.mode in ("lagged", "shuffled"):
            self.buffer.append((index, missed))
            delivered = self.ready.pop() if self.ready else None
            if len(self.buffer) == BLOCK:
                if self.mode == "shuffled":
                    self.rng.shuffle(self.buffer)
                self.ready = self.buffer[::-1]
                self.buffer = []
            if delivered is None:
                return None
            source, missed = delivered
        self.policy.update(missed, self.mode == "lifetime")
        return source


def schedule(seed, stable=None):
    """Only the simulator and retrospective evaluation receive these probabilities."""
    periods = random.Random(seed+710000)
    bits = random.Random(seed+720000)
    rows, segments = [], []
    for i in range(6):
        rate = RATES[(seed+i) % 2] if stable is None else stable
        length = periods.randint(40, 64)
        segments.append(dict(start=len(rows), length=length, rate=rate))
        rows.extend(int(bits.random() < rate) for _ in range(length))
    return rows, segments


def fixtures(templates, seed, size):
    """Reuse learned address maps. Draw fresh connections, sensor errors and fallback lines."""
    rng = random.Random(seed+730000)
    for _ in range(size):
        index = rng.randrange(len(templates))
        f = dict(templates[index])
        lines = list(f["pair"])
        rng.shuffle(lines)
        f.update(lines=lines, fallback=rng.randrange(2), flip=rng.random() < FLIP)
        yield index, f


def cycle(robot, start, m, f, role, extra, observe=None):
    """One valve opportunity in a continuous body, including work and backup power."""
    if robot.pending or robot.levels != {"energy": RESERVE, "tank": 48}:
        raise ValueError("Body has not reached the next operating point")
    sensor = None if role == "wait" else f["ranked"][ROLES.index(role)-1]
    if sensor is not None:
        debit(robot, start)
    readings = [robot.levels["energy"]]
    stopped = line = missed = None
    work = backup = dumped = 0
    for t in range(1, PERIOD):
        tick = start + t
        if t <= END and stopped is None:
            if robot.levels["energy"] < DRAIN:
                stopped = t
            robot.levels["energy"] = max(0, robot.levels["energy"] - DRAIN)
        events = robot.step(tick)
        if t == LOCK + DELAY:
            # One deadline only. Later portions share the delay and are correlated.
            missed = not any(e.channel == "energy" and e.action_id == f"feed-{start+LOCK}"
                             for e in events)
            if observe is not None:
                observe(missed)
        if stopped is not None and not backup:
            # Disconnect the load. A late portion cannot reverse the shutdown.
            dumped += robot.levels["energy"]
            robot.levels["energy"] = 0
        if t <= END:
            if stopped is None and not robot.levels["energy"]:
                stopped = t
            if stopped is None and t == LOCK:
                bit = None if sensor is None else f["reference"][f["lines"][0]][sensor] ^ f["flip"]
                line = choose_line(f["pair"], m["expected"], f["reference"], sensor, bit, f["fallback"])
            if stopped is None and t in range(LOCK, LOCK+5*DELAY, DELAY):
                amount = m["actual"][f["lines"][line]]
                robot.cartridges["feed"] = Cartridge(VOLUME, amount, DELAY+extra)
                robot.step(tick, Action(f"feed-{tick}", str(tick), "feed", "pump"))
            readings.append(robot.levels["energy"])
        elif t >= END+2:
            if stopped is not None and not backup:
                backup = RESERVE
                robot.change(f"dock-{tick}", "restart", tick, "energy", backup)
            load = min(DRAIN, max(0, robot.levels["energy"]-RESERVE))
            robot.levels["energy"] -= load
            work += load
    if missed is None or robot.pending or robot.levels != {"energy": RESERVE, "tank": 48}:
        raise AssertionError("Unsettled supply cycle")
    return dict(missed=missed, sensor=sensor, line=line, stopped=stopped, energy=readings[-1],
                recovered=distance(readings[-1]) == 0, value=-mean(distance(e) for e in readings),
                backup=backup, work=work, dumped=dumped)


def run(m, values, seed, delays, mode="recent", checkpoint=None):
    robot = PumpRobot({}, tank=48, energy=RESERVE)
    offset = 0
    monitor = Monitor(values)
    if checkpoint is not None:
        if mode != "recent" or checkpoint["seed"] != seed:
            raise ValueError("Wrong boundary checkpoint")
        offset = checkpoint["next"]
        monitor = Monitor(**checkpoint["monitor"])
        if offset != monitor.count or not 0 <= offset <= len(delays):
            raise ValueError("Invalid completed cycle count")
    feedback = Feedback(monitor, mode, seed)
    hold = Confirmation()
    events = []
    for i, (extra, (index, f)) in enumerate(zip(delays, fixtures(m["fixtures"], seed, len(delays)),
                                                strict=True)):
        if i < offset:
            continue
        p = monitor.probability
        role = {"inspect": "higher", "wait": "wait"}.get(mode) or monitor.choose()
        if mode == "confirmed":
            role = hold.choose(role)
        updates = []
        result = cycle(robot, PERIOD*i, m, f, role, extra,
                       lambda missed: updates.append(feedback.deliver(i, missed)))
        source, = updates
        events.append(dict(index=i, template=index, forecast=p, role=role, source=source,
                           after=monitor.probability, **result))
    return events


def summarize(events):
    return dict(n=len(events), probes=sum(e["sensor"] is not None for e in events),
                recovered=sum(e["recovered"] for e in events),
                backup=sum(e["backup"] > 0 for e in events),
                distance=-mean(e["value"] for e in events), work=sum(e["work"] for e in events),
                brier=mean((e["forecast"]-e["missed"])**2 for e in events),
                changes=sum(a["role"] != b["role"] for a, b in zip(events, events[1:])))


def responses(events, segments, values):
    results = []
    for part in segments[1:]:
        start, length = part["start"], part["length"]
        target = Monitor(values, part["rate"]).choose()
        match = [e["role"] == target for e in events[start:start+length]]
        delay = next((i for i in range(length-STABLE+1) if all(match[i:i+STABLE])), None)
        results.append(dict(start=start, target=target, delay=delay, aligned_before=events[start-1]["role"] == target,
                            first=sum(match[:10]), last=sum(match[-10:])))
    return results


def evaluate(report, full):
    values, counts = calibrate(report)
    result = dict(values=values, counts=counts, alpha=ALPHA, prior=PRIOR, block=BLOCK, rates=RATES,
                  period=PERIOD, reserve=RESERVE, stable=STABLE, runs=[], stationary=[])
    for seed, source in zip(SEEDS, report["runs"], strict=True):
        m = memory(source["memory"])
        delays, segments = schedule(seed)
        entry = dict(seed=seed, memory_seed=m["seed"], segments=segments, arms={})
        for mode in MODES:
            events = run(m, values, seed, delays, mode)
            row = dict(total=summarize(events), responses=responses(events, segments, values))
            if full or seed == SEEDS[0]:
                row["events"] = events
            entry["arms"][mode] = row
        result["runs"].append(entry)
        for rate in RATES:
            fixed, _ = schedule(seed, rate)
            events = run(m, values, seed, fixed)
            row = dict(seed=seed, rate=rate, total=summarize(events))
            if full:
                row["events"] = events
            result["stationary"].append(row)
    return result


def aggregate(result, modes=MODES):
    totals = {}
    for mode in modes:
        rows = [r["arms"][mode] for r in result["runs"]]
        size = sum(r["total"]["n"] for r in rows)
        summary = {k: sum(r["total"][k] for r in rows)
                   for k in ("n", "probes", "recovered", "backup", "changes", "work")}
        for k in ("brier", "distance"):
            summary[k] = sum(r["total"][k]*r["total"]["n"] for r in rows)/size
        for direction in ("wait", "higher"):
            changes = [c for r in rows for c in r["responses"] if c["target"] == direction]
            eligible = [c for c in changes if not c["aligned_before"]]
            times = [c["delay"] for c in eligible if c["delay"] is not None]
            summary[direction] = dict(n=len(changes), eligible=len(eligible), detected=len(times),
                                      median=median(times) if times else None,
                                      first=sum(c["first"] for c in changes),
                                      last=sum(c["last"] for c in changes))
        totals[mode] = summary
    return totals


def followup(report, values, full):
    modes = ("recent", "confirmed")
    result = dict(runs=[], stationary=[])
    for seed, source in zip(range(1101, 1133), report["runs"], strict=True):
        m = memory(source["memory"])
        for rate in (None, *RATES):
            delays, segments = schedule(seed, rate)
            entry = dict(seed=seed, rate=rate, arms={})
            for mode in modes:
                events = run(m, values, seed, delays, mode)
                row = dict(total=summarize(events))
                if rate is None:
                    row["responses"] = responses(events, segments, values)
                if full or seed == 1101:
                    row["events"] = events
                entry["arms"][mode] = row
            if rate is None:
                entry["segments"] = segments
                result["runs"].append(entry)
            else:
                result["stationary"].append(entry)
    result["totals"] = aggregate(result, modes)
    return result


def experiment(path, output, full):
    output.mkdir(parents=True, exist_ok=False)
    report = json.loads(path.read_bytes())
    result = evaluate(report, full)
    result.update(source_sha256=digest(path), totals=aggregate(result))
    result["followup"] = followup(report, result["values"], full)
    first = result["runs"][0]
    events = first["arms"]["recent"]["events"]
    index = len(events)//2
    state = dict(seed=SEEDS[0], next=index, monitor=dict(values=result["values"],
                 probability=events[index-1]["after"], count=index))
    saved = output / "reliability-state.json"
    saved.write_text(json.dumps(state, indent=2)+"\n", encoding="utf-8")
    restored = json.loads(saved.read_bytes())
    replay = run(memory(report["runs"][0]["memory"]), result["values"], SEEDS[0],
                 schedule(SEEDS[0])[0], checkpoint=restored)
    if replay != events[index:]:
        raise AssertionError("Restart changed later actions")
    result["state_sha256"] = digest(saved)
    file = output / "online-reliability.json"
    file.write_text(json.dumps(result, indent=None if full else 2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(result["totals"]["recent"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "future-probe.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    experiment(args.source, args.output, args.full)
