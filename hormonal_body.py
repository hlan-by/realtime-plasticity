"""A receptor-gated resource-transfer example. Values are synthetic units per tick."""
from dataclasses import dataclass


@dataclass
class EnergyPools:
    available: float
    buffer: float


def transfer(pools, insulin, glucagon, storage_receptor=True, release_receptor=True):
    """h102 and h088 affect opposite fluxes. No resource is created by a message."""
    if not (0 <= insulin <= 1 and 0 <= glucagon <= 1 and
            pools.available >= 0 and pools.buffer >= 0):
        raise ValueError("Check levels and resource pools")
    # Requested gross flows use the pools that were present at the start of the tick.
    inward = min(pools.available, 4*insulin) if storage_receptor else 0
    outward = min(pools.buffer, 3*glucagon) if release_receptor else 0
    pools.available += outward-inward
    pools.buffer += inward-outward
    return {"store": inward, "release": outward}


if __name__ == "__main__":
    for receptors in ((True, True), (False, True)):
        pools = EnergyPools(10, 5)
        for levels in ((1, 0), (0, 1)):
            print(receptors, levels, transfer(pools, *levels, *receptors), pools)
