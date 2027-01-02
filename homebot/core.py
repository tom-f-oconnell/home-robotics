"""Skills, checks and the context a skill runs in.

A skill is a small, reusable unit of behaviour ("pinch an edge with two hands", "wipe an
area") with:
  * parameters (JSON-friendly, so an LLM can fill them in),
  * a start condition it checks before moving,
  * success checks it measures after moving,
  * a recovery hint (what the task runner or an LLM should try when it fails).

Every check says where its number came from (`source`):
  * "robot"      - the robot's own sensors (joint positions, gripper opening, finger
                   contact, tracking error). Available on real hardware too.
  * "perception" - a camera-based estimate. On the real robot this is a detector;
                   in simulation it is computed from rendered images or labels.
  * "sim_state"  - simulator ground truth (object poses, contacts). Only exists in
                   simulation, which is why it is the most trusted source there and
                   why each such check names its real-robot stand-in.
  * "device"     - another machine's API (OctoPrint).
  * "llm"        - an LLM's opinion. Never mixed into the measured checks: it is
                   stored next to them in a separate judgement file.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

SOURCES = ("robot", "perception", "sim_state", "device", "llm")


@dataclass
class Check:
    name: str
    passed: bool | None
    value: Any = None
    threshold: Any = None
    source: str = "sim_state"
    detail: str = ""
    real_robot: str = ""  # how this would be measured on hardware, for sim_state checks

    def __post_init__(self):
        assert self.source in SOURCES, self.source
        # numpy booleans would otherwise reach the report as the strings "True"/"False",
        # and the string "False" counts as true
        if self.passed is not None:
            self.passed = bool(self.passed)

    def to_dict(self):
        d = asdict(self)
        d["value"], d["threshold"] = plain(self.value), plain(self.threshold)
        return d


def plain(v):
    """A JSON-ready copy of a check value: numpy arrays and scalars become lists and
    Python numbers, floats are rounded to 5 places."""
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return v
    if isinstance(v, float):
        return round(v, 5)
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [plain(x) for x in v]
    return str(v)


@dataclass
class SkillResult:
    ok: bool
    checks: list[Check] = field(default_factory=list)
    failure: str | None = None  # short machine-readable reason, e.g. "grip_lost:right"
    outputs: dict = field(default_factory=dict)  # values later steps may use

    @staticmethod
    def from_checks(checks, failure_prefix="", outputs=None):
        bad = [c.name for c in checks if c.passed is False]
        return SkillResult(not bad, checks, (failure_prefix + ",".join(bad)) if bad else None, outputs or {})


@dataclass
class Skill:
    name: str
    fn: Callable
    description: str
    start: str  # start condition, in words (the code checks it too)
    success: str  # what the success checks measure
    recovery: str  # what to try when it fails
    hands: str = "any"  # "one", "two" or "any"
    status: str = "tested"  # "tested" (in the library) or "candidate" (written, not yet promoted)
    tags: tuple[str, ...] = ()

    def params(self) -> dict:
        """Parameter names, defaults and annotations, for describing to an LLM."""
        out = {}
        for n, p in inspect.signature(self.fn).parameters.items():
            if n == "ctx":
                continue
            out[n] = {
                "default": None if p.default is inspect.Parameter.empty else p.default,
                "required": p.default is inspect.Parameter.empty,
                "type": getattr(p.annotation, "__name__", str(p.annotation)),
            }
        return out

    def describe(self) -> dict:
        return dict(name=self.name, description=self.description, params=self.params(), start=self.start,
                    success=self.success, recovery=self.recovery, hands=self.hands, status=self.status,
                    tags=list(self.tags))


SKILLS: dict[str, Skill] = {}


def skill(name=None, *, start: str, success: str, recovery: str, hands="any", status="tested", tags=()):
    """Register a skill function `fn(ctx, **params) -> SkillResult`. The docstring's first
    paragraph is the description an LLM sees."""

    def wrap(fn):
        n = name or fn.__name__
        desc = inspect.cleandoc(fn.__doc__ or "").split("\n\n")[0].replace("\n", " ")
        SKILLS[n] = Skill(n, fn, desc, start, success, recovery, hands, status, tuple(tags))
        return fn

    return wrap


@dataclass
class Context:
    """What a skill can use. `world` answers "where is X" (simulator truth or perception),
    `tools` is the house tool database, `rec` records diagnostics, `memory` carries
    values between steps (e.g. which hand holds what)."""

    robot: Any
    world: Any
    tools: Any
    rec: Any = None
    devices: dict = field(default_factory=dict)  # e.g. {"octoprint": OctoPrintClient}
    memory: dict = field(default_factory=dict)
    truth: Any = None  # the simulator's answers, for final checks: not the same as `world` if the robot goes by its eyes

    def note(self, msg: str, **data):
        if self.rec is not None:
            self.rec.event("note", msg=msg, **plain(data))


def run_skill(ctx: Context, name: str, args: dict) -> SkillResult:
    sk = SKILLS[name]
    t0 = time.time()
    try:
        res = sk.fn(ctx, **args)
    except Exception as e:  # a crash is a failed step with its reason, not a dead run
        import traceback

        res = SkillResult(False, [], f"exception:{type(e).__name__}: {e}",
                          {"traceback": traceback.format_exc(limit=6)})
    res.outputs.setdefault("wall_s", round(time.time() - t0, 2))
    return res
