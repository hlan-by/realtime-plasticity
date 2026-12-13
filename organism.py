"""Functional contracts for an organism interacting with its environment.

The motivating observations are a contact stimulus, a sucking movement, a
measured transfer and a later change of internal state. Signals and quantities
have names so other sensory modalities and effectors can use the same ports.
"""
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Stimulus:
    signal_id: str
    tick: int
    figure: str
    features: tuple[str, ...]


@dataclass(frozen=True)
class Action:
    action_id: str
    signal_id: str
    figure: str
    movement: str


@dataclass(frozen=True)
class Measurement:
    event_id: str
    action_id: str
    tick: int
    channel: str
    before: int
    after: int


@dataclass(frozen=True)
class Deviation:
    shortage: int
    excess: int

    @property
    def magnitude(self):
        return self.shortage + self.excess


class Reflex(Protocol):
    def respond(self, stimulus: Stimulus) -> str | None:
        """Return the elicited movement when the sensory condition holds."""
        ...


class Body(Protocol):
    def sense(self) -> dict[str, int]:
        """Read current internal channels on the organism's own scale."""
        ...

    def step(self, tick: int, action: Action | None = None) -> tuple[Measurement, ...]:
        """Advance the body and emit observed consequences with their origin."""
        ...


class Drive(Protocol):
    def deviation(self, channel: str, value: int) -> Deviation:
        """Read the direction and magnitude of an internal departure from range."""
        ...


class ExperienceMemory(Protocol):
    def record(self, observation: Measurement, improvement: int) -> bool:
        """Attach one observation to its action. Return True on first delivery."""
        ...


def deliver(observation: Measurement, drive: Drive, memory: ExperienceMemory) -> bool:
    before = drive.deviation(observation.channel, observation.before)
    after = drive.deviation(observation.channel, observation.after)
    return memory.record(observation, before.magnitude - after.magnitude)
