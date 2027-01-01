"""Dusting a dresser with a slightly damp rag: the kitchen of the counter task (sink, box of fresh rags, tub, hamper) with a dresser a
few steps further along the same wall.

    python -m homebot.run dust_damp --candidates --robot tall_onepost_tray --seeds 1
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(REPO), str(REPO / "sim" / "dusting")) if p not in sys.path]
from decor import DECOR  # noqa: E402

from homebot.simple_env import Rect, common_checks  # noqa: E402

_s = importlib.util.spec_from_file_location("counter_wiping_scene", REPO / "sim" / "counter_wiping" / "scene.py")
cw = importlib.util.module_from_spec(_s)
_s.loader.exec_module(cw)

HALF, HIGH = (0.50, 0.225), 0.82  # m: half width and depth, height of the top
AT = (2.35, cw.sink.DEPTH - HALF[1])
LOOSE = ("candle", "photo_frame", "small_box")


def layout(seed: int) -> dict:
    """Where things stand on the dresser, in its own frame: x to the right, y towards the wall."""
    rng = np.random.default_rng([seed, 5])
    j = lambda s: float(rng.uniform(-s, s)) if seed else 0.0  # noqa: E731
    side = 1 if seed % 2 else -1
    return {"vase": (side * (0.34 + j(0.03)), 0.07 + j(0.01), 0.0), "candle": (-side * (0.32 + j(0.05)), -0.02 + j(0.06), 0.0),
            "photo_frame": (-side * (0.08 + j(0.06)), 0.10 + j(0.03), j(0.3)), "small_box": (side * (0.10 + j(0.03)), -0.06 + j(0.05), j(0.5))}


class DresserTally(cw.Tally):
    """The same bookkeeping for the dresser's top."""

    def __init__(self, env, things):
        super().__init__(env, ("water",))
        self.x, self.y = np.arange(AT[0] - HALF[0] + cw.CELL / 2, AT[0] + HALF[0], cw.CELL), np.arange(AT[1] - HALF[1] + cw.CELL / 2, AT[1] + HALF[1], cw.CELL)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")
        self.top = np.ones(self.X.shape, bool)
        self.wiped, self.film = {"water": np.zeros(self.X.shape, bool)}, np.zeros(self.X.shape)
        self.counter, self.z = {self.m.geom("dresser_g").id}, HIGH
        self.vase = things["vase"]

    def under(self, m, d):
        return np.hypot(self.X - AT[0] - self.vase[0], self.Y - AT[1] - self.vase[1]) < 0.05


def setup(seed, run_dir=None):
    things = layout(seed)
    xml = (f'<geom name="wall_2" type="box" size="1 0.03 1.2" pos="3.2 {cw.sink.DEPTH + 0.03} 1.2" rgba="0.9 0.9 0.87 1"/>'
           f'<body name="dresser" pos="{AT[0]} {AT[1]} 0"><geom name="dresser_g" type="box" size="{HALF[0]} {HALF[1]} {HIGH / 2}" pos="0 0 {HIGH / 2}" rgba="0.55 0.4 0.28 1" friction="0.6 0.005 0.0001"/></body>'
           '<body name="view_d" pos="2.3 0.3 0.8"/><camera name="dresser_cam" pos="1.2 -1.6 1.9" mode="targetbody" target="view_d" fovy="50"/>')
    entries = [dict(id="dresser", name="dresser", kind="surface", sim_body="dresser", uses=["put things on"], damp_ok=True, location=dict(place="bedroom", pos=[*AT, 0], known=True),
                    top=dict(center=[*AT, HIGH], half_size=list(HALF), yaw=0.0))]
    for k, (x, y, yaw) in things.items():
        d = DECOR[k]
        xml += d.body(AT[0] + x, AT[1] + y, HIGH, yaw)
        e = d.entry() | dict(mass_kg=d.kg, location=dict(frame="world", known=True, pos=[AT[0] + x, AT[1] + y, HIGH], yaw_deg=math.degrees(yaw)),
                             looks=dict(rgb=[round(255 * float(c)) for c in d.geoms[0][3].split()[:3]], limp=False, length=None, hollow=False))
        e |= dict(kind="loose") if k in LOOSE else dict(kind="fixture", stays="fragile")
        entries.append(e)
    ctx, env, rec = cw.setup(seed, run_dir, dict(xml=xml, entries=entries, loose=LOOSE, footprints=[Rect((AT[0], AT[1] + 0.5), (HALF[0], HALF[1] + 0.5))]))
    env.hooks.remove(env.props["tally"])
    t = env.props["tally"] = DresserTally(env, things)
    env.hooks.append(t)
    return ctx, env, rec


CHECKS = {k: cw.CHECKS[k] for k in ("wiped_water", "things_back", "no_drips", "used_rags_in_hamper", "tap_shut")} | common_checks()
PROXIES = cw.PROXIES
