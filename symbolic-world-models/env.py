"""A generic toy production cell (nothing company-specific).

State variables
  machine   : idle | running | down
  queue     : jobs waiting in front of the machine (0..QUEUE_CAP)
  finished  : finished jobs waiting to ship (0..FG_CAP)
  wear      : tool wear counter (0..WEAR_LIMIT)
  shipped   : total shipped (a counter, never capped)

Actions: arrive, start, complete, repair, ship.
An action whose preconditions are not met is a no-op (nothing changes).
"""
from dataclasses import dataclass, replace, asdict

QUEUE_CAP = 3
FG_CAP = 3
WEAR_LIMIT = 3
ACTIONS = ["arrive", "start", "complete", "repair", "ship"]


@dataclass(frozen=True)
class State:
    machine: str
    queue: int
    finished: int
    wear: int
    shipped: int

    def as_dict(self):
        return asdict(self)


INITIAL = State("idle", 0, 0, 0, 0)


def step(s: State, a: str, regime: str = "A") -> State:
    """Ground-truth dynamics. regime 'A' is the original cell; regime 'B' is a
    changed cell where the machine breaks at wear 2 instead of 3 (a hidden change)."""
    limit = WEAR_LIMIT if regime == "A" else 2
    if a == "arrive":
        if s.queue < QUEUE_CAP:
            return replace(s, queue=s.queue + 1)
    elif a == "start":
        if s.machine == "idle" and s.queue > 0:
            return replace(s, machine="running", queue=s.queue - 1)
    elif a == "complete":
        if s.machine == "running":
            wear = s.wear + 1
            finished = min(s.finished + 1, FG_CAP)
            machine = "down" if wear >= limit else "idle"
            return replace(s, machine=machine, wear=wear, finished=finished)
    elif a == "repair":
        if s.machine == "down":
            return replace(s, machine="idle", wear=0)
    elif a == "ship":
        if s.finished > 0:
            return replace(s, finished=s.finished - 1, shipped=s.shipped + 1)
    return s
