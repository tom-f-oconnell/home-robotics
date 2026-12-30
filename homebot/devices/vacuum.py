"""A robot vacuum. Only a stand-in so far: on a real one, start() and state() map onto the
start command and state topic of Valetudo or Home Assistant."""

from __future__ import annotations


class MockVacuum:
    """`look()` returns (share of the open floor it can cover, ids of things in its way)."""

    def __init__(self, look):
        self.look, self.runs, self.status = look, [], "docked"

    def start(self) -> dict:
        cover, hit = self.look()
        self.runs.append({"covered": round(cover, 3), "ran_into": hit})
        self.status = "docked"  # the run is not simulated: it is over at once
        return self.runs[-1]

    def state(self) -> str:
        return self.status
