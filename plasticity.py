"""Online learning in a two-input, one-output spiking network (standard library)."""
import asyncio
import math
from dataclasses import dataclass

TAU_MS = 20
TRACE_CUTOFF = 0.05
STEP = 0.0002


@dataclass(frozen=True)
class Response:
    signal_id: int
    # (event time in ms relative to onset, input index)
    inputs: tuple
    output_ms: float | None
    version: int


class Network:
    def __init__(self):
        self.weights = [0.30, 0.90]
        self.version = 0
        self.lock = asyncio.Lock()

    def respond(self, signal_id, inputs):
        """One output spike at most. Each input fires at most once per episode."""
        spikes = tuple(sorted(inputs))
        seen = set()
        for when, channel in spikes:
            if channel not in (0, 1) or channel in seen or not math.isfinite(when) or when < 0:
                raise ValueError("Expected distinct input channels and finite nonnegative times")
            seen.add(channel)
        voltage = 0.0
        previous = 0.0
        output_ms = None
        for when, channel in spikes:
            voltage *= math.exp(-(when - previous) / TAU_MS)
            voltage += self.weights[channel]
            if voltage >= 0.8:
                output_ms = when + 1.0
                break
            previous = when
        return Response(signal_id, spikes, output_ms, self.version)

    async def apply(self, updates):
        # The critical section contains no await. A response sees one weight version.
        async with self.lock:
            for channel, delta in updates:
                self.weights[channel] = min(1.0, max(0.0, self.weights[channel] + delta))
            self.version += 1


class Observer:
    def __init__(self, network):
        self.network = network
        self.active = set()
        self.next_id = 0
        self.peak = 0

    def submit(self, inputs):
        loop = asyncio.get_running_loop()
        onset = loop.time()
        response = self.network.respond(self.next_id, inputs)
        self.next_id += 1
        self.active.add(response.signal_id)
        self.peak = max(self.peak, len(self.active))
        task = loop.create_task(self.observe(response, onset))
        task.add_done_callback(lambda _: self.active.discard(response.signal_id))
        return response, task

    async def observe(self, response, onset):
        last_ms = max([response.output_ms or 0, *(t for t, _ in response.inputs)])
        lifetime_ms = last_ms - TAU_MS * math.log(TRACE_CUTOFF)
        deadline = onset + lifetime_ms / 1000
        await asyncio.sleep(max(0, deadline - asyncio.get_running_loop().time()))
        updates = []
        if response.output_ms is not None:
            for when, channel in response.inputs:
                dt = response.output_ms - when
                if dt:
                    direction = 1 if dt > 0 else -1
                    updates.append((channel, direction * STEP * math.exp(-abs(dt) / TAU_MS)))
        if updates:
            await self.network.apply(updates)


async def demo():
    network = Network()
    observer = Observer(network)
    # A weak cue followed by a strong driver. Reverse their order in half the trials.
    tasks = []
    for i in range(1000):
        inputs = [(0, 0), (9, 1)] if i % 2 == 0 else [(0, 1), (11, 0)]
        _, task = observer.submit(inputs)
        tasks.append(task)
    await asyncio.gather(*tasks)
    print(f"peak={observer.peak} active={len(observer.active)} commits={network.version}")
    print(f"cue={network.weights[0]:.6f} driver={network.weights[1]:.6f}")


if __name__ == "__main__":
    asyncio.run(demo())
