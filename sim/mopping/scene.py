"""Mopping the floor of a furnished room with a WetJet: the scene, what the floor remembers,
and the final checks. The skills are in homebot/skills/candidates/mopping.py and the route
planner in homebot/coverage.py.

    python -m homebot.run mop_room --candidates --robot tall_onepost --seeds 0
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(REPO), str(REPO / "sim" / "rooms")) if p not in sys.path]
from room import make_room  # noqa: E402

from homebot import coverage  # noqa: E402
from homebot.core import Check  # noqa: E402
from homebot.simple_env import SimpleEnv, common_checks, make_context  # noqa: E402
from sim.household import wetjet  # noqa: E402

PRESS_N = 1.5  # the pad wipes when it lies flat and presses on the floor with at least this much
HALL = 1.6  # m of hall in front of the doorway that the robot may use


class Floor:
    """What has happened to each floor cell. Runs after every physics step.

    sprayed: some solution landed there; mopped: the pad went over it, flat and pressed down;
    wet: either of the two (the pad only once something was sprayed), until dry() is called. `rolled` lists wheels on wet floor."""

    EVERY = 0.01  # s between looks

    def __init__(self, m, cells, size, nx, ny, origin, robot):
        self.m, self.cells, self.size, self.nx, self.ny, self.origin, self.robot = m, cells, size, nx, ny, origin, robot
        n = len(cells)
        self.sprayed, self.mopped, self.wet = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        self.passes = np.zeros(n, np.int16)
        self.under = np.zeros(n, bool)
        self.rolled, self.rolled_cells, self.spray_s, self.presses, self.pad_force = [], set(), 0.0, 0, 0.0
        self.pad_moved_m, self.wheel_was = 0.0, set()
        self.drag_max = 0.0
        self.dry_minutes = 0.0
        self.pad = m.geom("wetjet_pad").id
        self.floor = m.geom("floor").id
        self.nozzle = m.site("wetjet_nozzle").id
        self.button = m.joint("wetjet_button").qposadr[0]
        self._on_t = -9.0
        self._next, self._f6, self._last = 0.0, np.zeros(6), None

    def _box(self, x, y, r):
        i0, i1 = int((x - r - self.origin[0]) / self.size), int((x + r - self.origin[0]) / self.size) + 1
        j0, j1 = int((y - r - self.origin[1]) / self.size), int((y + r - self.origin[1]) / self.size) + 1
        i0, i1, j0, j1 = max(i0, 0), min(i1, self.nx), max(j0, 0), min(j1, self.ny)
        if i0 >= i1 or j0 >= j1:
            return np.zeros(0, int)
        return (np.arange(i0, i1)[:, None] * self.ny + np.arange(j0, j1)).ravel()

    def step(self, m, d):
        if d.time < self._next:
            return
        self._next = d.time + self.EVERY
        f = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if self.pad in (c.geom1, c.geom2) and self.floor in (c.geom1, c.geom2):
                mujoco.mj_contactForce(m, d, i, self._f6)
                f += float(self._f6[0])
        self.pad_force = f
        p, R = d.geom_xpos[self.pad], d.geom_xmat[self.pad].reshape(3, 3)
        now = np.zeros(len(self.cells), bool)
        if f > PRESS_N and abs(R[2, 2]) > 0.998:
            idx = self._box(p[0], p[1], 0.17)
            loc = (self.cells[idx] - p[:2]) @ R[:2, :2]
            idx = idx[(np.abs(loc[:, 0]) < wetjet.PAD[0]) & (np.abs(loc[:, 1]) < wetjet.PAD[1])]
            now[idx] = True
            self.passes[now & ~self.under] += 1
            self.mopped |= now
            if self.spray_s > 0:  # until the first spray the pad is dry: taking the mop out of its holder wets nothing
                self.wet |= now
            if self._last is not None:
                self.pad_moved_m += float(np.linalg.norm(p[:2] - self._last))
            self._last = p[:2].copy()
        else:
            self._last = None
        self.under = now
        on = d.qpos[self.button] > 0.75 * wetjet.BUTTON_TRAVEL
        if on:
            self.spray_s += self.EVERY
            self.presses += d.time - self._on_t > 0.5  # a bounce is not another press
            self._on_t = d.time
            n, N = d.site_xpos[self.nozzle], d.site_xmat[self.nozzle].reshape(3, 3)
            idx = self._box(n[0], n[1], wetjet.SPRAY_LEN + 0.05)
            loc = (self.cells[idx] - n[:2]) @ N[:2, :2]
            w0, w1 = wetjet.SPRAY_HALF_W
            hit = (loc[:, 0] > 0.02) & (loc[:, 0] < wetjet.SPRAY_LEN) & (np.abs(loc[:, 1]) < w0 + (w1 - w0) * loc[:, 0] / wetjet.SPRAY_LEN)
            self.sprayed[idx[hit]] = True
            self.wet[idx[hit]] = True
        base = self.robot.base_pose()
        now_on = set()
        for k, (q, r) in enumerate(zip(coverage.wheel_points(base), coverage.WHEEL_R)):
            idx = self._box(q[0], q[1], r)
            idx = idx[np.hypot(*(self.cells[idx] - q).T) < r]
            if len(idx) and self.wet[idx].any():
                now_on.add(k)
                self.rolled_cells |= set(idx[self.wet[idx]].tolist())
                if k not in self.wheel_was:
                    self.rolled.append({"t": round(float(d.time), 2), "wheel": ["left front", "right front", "left rear", "right rear"][k],
                                        "at": [round(float(v), 2) for v in q]})
        self.wheel_was = now_on

    def dry(self, minutes: float):
        """The floor has been left alone for `minutes` (time is skipped, not simulated)."""
        self.wet[:] = False
        self.dry_minutes += minutes


def holder_place(room):
    """Point on the hall side of the wall beside the doorway, and the way into that wall."""
    dy, dw = room.door
    below, above = dy - dw / 2 + room.width / 2, room.width / 2 - dy - dw / 2
    y = dy - dw / 2 - 0.40 if below > above else dy + dw / 2 + 0.40
    return (-room.length / 2 - 0.05, y), 0.0


CHAIR_KG = 4.5  # a plain wooden dining chair, a guess


def chair_item(room, name) -> dict:
    """A chair's entry in the house tool list: held by the top edge of its back with both hands,
    and where it waits while the floor is mopped: beside the doorway, on the side without the mop."""
    f = next(f for f in room.furniture if f.name == name)
    side = -1 if holder_place(room)[0][1] > room.door[0] else 1
    at = (-room.length / 2 - 0.05 - 0.50, room.door[0] + side * (room.door[1] / 2 + 0.42))
    return {
        "id": name, "name": "dining chair", "kind": "furniture", "sim_body": name,
        "location": {"room": "dining", "place": "at the table", "frame": "world", "pos": [*map(float, f.xy), 0.0], "yaw_deg": math.degrees(f.yaw), "known": True},
        "spots": {"hall": {"pos": [*at, 0.0], "tolerance_m": 0.12}, "home": {"pos": [*map(float, f.xy), 0.0], "yaw_deg": math.degrees(f.yaw)}},
        "uses": ["sitting"], "half_size_m": [0.212, 0.21],
        "grasp_points": {"back_left": {"pos": [-0.20, 0.13, 0.870], "approach": [0, 0, -1], "opening": [1, 0, 0]},
                         "back_right": {"pos": [-0.20, -0.13, 0.870], "approach": [0, 0, -1], "opening": [1, 0, 0]}},
        "limits": ["Look that nobody and nothing (a cat) is on it or under it before moving it."],
    }


def build(seed: int | None = 0, robot: str | None = None, chairs: int = 2, movable=()):
    room = make_room(seed, chairs=chairs)
    wall, yaw = holder_place(room)
    start = (-room.length / 2 - 0.95, room.door[0], 0.0)
    env = SimpleEnv(room.mjcf(extra_worldbody=wetjet.mjcf(wall, yaw), extra_top=wetjet.CONTACT, movable={n: CHAIR_KG for n in movable}), start=start, robot=robot, seed=seed,
                    keep_out=room.keep_out)
    size = 0.05
    x0, x1 = -room.length / 2 - HALL, room.length / 2
    nx, ny = int(round((x1 - x0) / size)), int(round(room.width / size))
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * size, -room.width / 2 + (np.arange(ny) + 0.5) * size, indexing="ij")
    floor = Floor(env.model, np.c_[gx.ravel(), gy.ravel()], size, nx, ny, (x0, -room.width / 2), env.robot)
    env.hooks.append(floor.step)
    env.props.update(room=room, floor=floor, exit_pose=start, hall=HALL, standing={"wetjet": ((wall[0] - 0.13, wall[1]), (0.16, 0.16), 0.0)})
    env.robot.wait(0.3)
    return env, room, wetjet.item(wall, yaw)


def setup(seed, run_dir, movable=()):
    """movable: names of chairs that can be moved out of the way (see scene_chairs.py)."""
    env, room, item = build(seed, movable=movable)
    env.model.vis.global_.offwidth = 1280
    ctx = make_context(env, [item, *(chair_item(room, n) for n in movable)], run_dir, cameras=("overview", "top"), video_cams=("overview", "top"), tracked=("wetjet",),
                       contact_bodies={"right": ["wetjet"], "left": ["wetjet_button"]},
                       layout={"length": room.length, "width": room.width, "door": list(room.door),
                               "furniture": {f.name: [*map(float, f.xy), float(f.yaw)] for f in room.furniture}})
    ctx.memory["floor"] = env.props["floor"]
    return ctx, env, ctx.rec


def _mopped(ctx):
    fl, plans = ctx.memory["floor"], ctx.memory.get("mop_plans", [])
    if not plans:
        return Check("floor_mopped", False, None, 0.9, "sim_state", "nothing was planned")
    want = plans[0].want
    planned = np.any([p.done for p in plans], axis=0) & want
    got = fl.mopped & want
    share = float((got & planned).sum() / max(planned.sum(), 1))
    a = fl.size ** 2
    return Check("floor_mopped", share >= 0.9,
                 {"of_planned": round(share, 3), "of_open_floor": round(float(got.sum() / want.sum()), 3),
                  "planned_of_open_floor": round(float(planned.sum() / want.sum()), 3),
                  "sprayed_of_mopped": round(float((fl.sprayed & got).sum() / max(got.sum(), 1)), 3),
                  "mopped_m2": round(float(got.sum() * a), 2), "open_floor_m2": round(float(want.sum() * a), 2),
                  "spray_seconds": round(fl.spray_s, 1), "presses": fl.presses},
                 0.9, "sim_state", "share of the planned floor that the pad went over, flat and pressing",
                 real_robot="look for the wet sheen with the head camera, or a pad gone dirty; mostly not measurable")


def _dry_wheels(ctx):
    fl = ctx.memory["floor"]
    return Check("no_wheel_on_wet_floor", not fl.rolled, {"times": len(fl.rolled), "cells": len(fl.rolled_cells), "first": fl.rolled[:5]}, 0,
                 "sim_state", "wheels that rolled onto floor that was sprayed or mopped and not yet dry",
                 real_robot="the same map kept by the robot, with its own position estimate")


def _mop_home(ctx):
    p, R = ctx.world.pose("swiffer_wetjet")
    home = np.array(ctx.tools.get("swiffer_wetjet")["location"]["pos"], float)
    e, up = float(np.linalg.norm(p[:2] - home[:2])), float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    held = any(all(ctx.robot.touching(h, "wetjet")) for h in ctx.robot.hands)
    fork = ctx.world.touching("swiffer_wetjet", "wetjet_holder")
    return Check("mop_back_in_holder", e < 0.05 and up < 12 and fork and not held,
                 {"off_m": round(e, 3), "lean_deg": round(up, 1), "against_fork": fork, "still_held": held}, "5 cm, < 12 deg, leaning in the fork",
                 "sim_state", real_robot="head camera sees it in the holder")


def _stray(ctx):
    """The usual check, except that what the hands hold may rest against the palm (link 6)."""
    seen = ctx.robot.other_contact
    palm = {k: v for k, v in seen.items() if k[0] in ("link_r6", "link_l6") and (k[1] == "wetjet" or k[1].startswith("chair_"))}
    try:
        for k in palm:
            seen.pop(k)
        c = common_checks()["no_stray_contact"](ctx)
    finally:
        seen.update(palm)
    return c


CHECKS = {"floor_mopped": _mopped, "no_wheel_on_wet_floor": _dry_wheels, "mop_back_in_holder": _mop_home, **common_checks(), "no_stray_contact": _stray}
PROXIES = (
    "what a hand holds resting against its palm does not count as stray contact",
    "water is a mark on 5 cm floor cells: sprayed where the nozzle points while the button is down, mopped where the pad lies flat and presses; no puddles, streaks or dirt",
    "floor dries when the task says it waited; the minutes are skipped, not simulated",
    "the mop's weights, joint, button and spray shape are guesses from shop listings, not measured",
    "furniture, walls and the mop's place come from the simulator, not from cameras",
    "the base goes exactly where its position says; a real one drifts by centimetres unless it corrects itself",
    "the base is only driven the way a differential drive can move, but its wheels do not slip or leave tracks",
)
