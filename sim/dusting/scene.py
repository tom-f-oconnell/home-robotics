"""A living room to dust: a bookcase, a dresser, a TV stand and a coffee table with ordinary things on them, and
a fluffy duster in a stand on the wall. Also what the dust remembers, and the final checks. The skills are in
homebot/skills/candidates/dusting.py, the strokes come from homebot/surfaces.py.

    python sim/dusting/run.py 0 out_dir
"""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(REPO), str(REPO / "sim" / "rooms"), str(REPO / "sim" / "dusting")) if p not in sys.path]
import room as rm  # noqa: E402
from decor import DECOR  # noqa: E402

from homebot.core import Check  # noqa: E402
from homebot.simple_env import SimpleEnv, common_checks, make_context  # noqa: E402
from homebot.surfaces import Cover, Thing, Top  # noqa: E402
from sim.household import duster  # noqa: E402

BOARD = 0.018
STAND_Z = 0.62  # floor of the duster's stand


# ---------------------------------------------------------------- furniture
# In a piece's own frame +y points to the wall, x to the right as seen from the front.
def bookcase(name, xy, yaw, width=0.80, depth=0.28, boards=(0.08, 0.43, 0.78, 1.13, 1.48, 1.80)):
    hx, hy, H = width / 2, depth / 2, boards[-1]
    parts = [((s * (hx - BOARD / 2), 0, H / 2), (BOARD / 2, hy, H / 2), rm.WHITE) for s in (-1, 1)]
    parts.append(((0, hy - 0.003, H / 2), (hx, 0.003, H / 2), rm.WHITE))
    parts += [((0, 0, z - BOARD / 2), (hx - BOARD, hy, BOARD / 2), rm.WHITE) for z in boards]
    f = rm.Furniture(name, xy, yaw, parts, (hx, hy), [])
    f.shelves = [(f"{name}_{k + 1}", (0, -0.003, z), (hx - BOARD, hy - 0.003), boards[k + 1] - BOARD - z if k + 1 < len(boards) else None,
                  ("back", "left", "right") if k + 1 < len(boards) else ()) for k, z in enumerate(boards)]
    return f


def box_piece(name, xy, yaw, width, depth, height, rgba):
    f = rm.Furniture(name, xy, yaw, [((0, 0, height / 2), (width / 2, depth / 2, height / 2), rgba)], (width / 2, depth / 2), [])
    f.shelves = [(name, (0, 0, height), (width / 2, depth / 2), None, ())]
    return f


def table_piece(name, xy, yaw, width, depth, height):
    f = rm._table(name, xy, yaw, width, depth, height)
    f.shelves = [(name, (0, 0, height), (width / 2, depth / 2), None, ())]
    return f


def tops_of(f) -> list[Top]:
    return [Top(n, tuple(f.to_world(c)), h, f.yaw, ceil, closed or ("back",)) for n, c, h, ceil, closed in f.shelves]  # all of them stand against a wall


# what may stand where: (things, how many of them)
SETS = {
    "dresser": (("lamp", "photo_frame", "candle", "small_box", "clock"), 4),
    "tv_stand": (("tv", "console", "remote"), 3),
    "coffee_table": (("remote", "candle", "small_box", "vase"), 2),
    "bookcase_2": (("books_a", "figurine"), 2),
    "bookcase_3": (("books_b", "clock"), 2),
    "bookcase_4": (("books_c", "photo_frame"), 2),
    "bookcase_5": (("plant", "figurine", "router"), 2),
}


def _spot(rng, top, dec, taken, back):
    hx, hy = top.half
    for _ in range(3000):
        yaw = 0.0 if dec.id.startswith("books") else float(np.clip(rng.normal(0, 0.12), -0.25, 0.25))
        w, d = dec.half
        w, d = w + abs(math.sin(yaw)) * d, d + abs(math.sin(yaw)) * w
        x = rng.uniform(-hx + w + 0.02, hx - w - 0.02)
        y = hy - d - 0.015 - abs(rng.normal(0, 0.01)) if back else rng.uniform(-hy + d + 0.03, hy - d - 0.02)
        if all(abs(x - a) > w + b + 0.05 or abs(y - c) > d + e + 0.05 for a, c, b, e in taken):
            return x, y, yaw
    return None


def make_layout(seed: int = 0):
    rng = np.random.default_rng([seed, 41])
    L, W = 4.6 + 0.2 * rng.integers(3), 3.8 + 0.2 * rng.integers(3)
    dw = 0.95
    dy = -W / 2 + 0.75
    gap = 0.015
    w_tv = rng.uniform(1.3, 1.6)
    pieces = [
        bookcase("bookcase", (rng.uniform(0.9, L / 2 - 0.6), W / 2 - 0.14 - gap), 0.0),
        box_piece("dresser", (rng.uniform(-1.3, -0.7), W / 2 - 0.23 - gap), 0.0, rng.uniform(0.9, 1.2), 0.46, rng.uniform(0.78, 1.05), rm.WOOD),
        box_piece("tv_stand", (L / 2 - 0.20 - gap, -0.35), -math.pi / 2, w_tv, 0.40, rng.uniform(0.48, 0.60), rm.DARK),
        table_piece("coffee_table", (rng.uniform(-0.3, 0.2), -W / 2 + 0.55), 0.0, 0.90, 0.50, rng.uniform(0.42, 0.48)),
    ]
    pieces[3].xy = (pieces[3].xy[0], -W / 2 + 0.25 + gap)  # against the wall for now: one side to work from
    pieces[3].yaw = math.pi
    room = rm.Room(seed, L, W, (dy, dw), pieces)
    tops = {t.name: t for f in pieces for t in tops_of(f)}
    things, used = [], {}
    for tn, (kinds, n) in SETS.items():
        top, taken = tops[tn], []
        kinds = [k for k in kinds if k not in used]
        fixed = [k for k in kinds if k in ("tv", "lamp", "console", "plant") or k.startswith("books")]
        rest = [k for k in kinds if k not in fixed]
        rng.shuffle(rest)
        for k in (fixed + rest)[:n]:
            dec = DECOR[k]
            back = dec.half[0] > 0.1 or k in ("router", "lamp")
            s = ((0.0, top.half[1] - 0.13, 0.0)) if k == "tv" else _spot(rng, top, dec, taken, back)
            if s is None:
                continue
            taken.append((s[0], s[1], 0.20 if k == "tv" else dec.half[0], dec.half[1] if k != "tv" else 0.12))
            p = top.world(s[:2])
            used[k] = (tn, float(p[0]), float(p[1]), float(top.yaw + s[2]), float(top.center[2]))
    # the duster's stand, on the wall beside the doorway
    stand = ((-L / 2 + duster.CUP[0] + 0.045, dy + dw / 2 + 0.55, STAND_Z), 0.0)
    return room, tops, used, stand


def outlines(dec, x, y, yaw) -> list[Thing]:
    """What the strokes have to keep clear of, for a thing standing there."""
    out = []
    for (dx, dy), half, height, low in dec.outlines or (((0, 0), dec.half, dec.height, 0.0),):
        c, s = math.cos(yaw), math.sin(yaw)
        out.append(Thing(dec.id, (x + c * dx - s * dy, y + s * dx + c * dy), half, yaw, height, low))
    return out


# ---------------------------------------------------------------- dust
class Dust:
    """Dust on 1 cm cells of every top. A cell is clean once fluff pressed on it: under each piece of the fluff, as wide as it is
    squeezed flat there. Dust under things counts as there; it has to be dusted after moving them. Runs after every physics step."""

    EVERY = 0.01

    def __init__(self, m, tops, tool="duster"):
        self.m = m
        self.covers = {n: Cover(t) for n, t in tops.items()}
        self.gid = [m.geom(f"{tool}_fluff{i}").id for i in range(duster.N)]
        self.half = float(m.geom_size[self.gid[0]][1])
        self.next, self.force, self.peak, self.press_s, self.f6 = 0.0, 0.0, 0.0, 0.0, np.zeros(6)
        self.forces = []

    def step(self, m, d):
        if d.time < self.next:
            return
        self.next = d.time + self.EVERY
        f = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in self.gid or c.geom2 in self.gid:
                mujoco.mj_contactForce(m, d, i, self.f6)
                if abs(c.frame[2]) > 0.9:
                    f += float(self.f6[0])
        self.force = f
        pressed = False
        for g in self.gid:
            p, ax = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)[:, 2]
            b = m.body(m.geom_bodyid[g])
            for cov in self.covers.values():
                t = cov.top
                up = p[2] - t.center[2]
                if not 0 < up < duster.R + 0.01:
                    continue
                loc = t.local(p)
                if np.any(np.abs(loc) > np.array(t.half) + 0.1):
                    continue
                give = float(d.qpos[m.joint(b.jntadr[0]).qposadr[0]] * d.xmat[b.id].reshape(3, 3)[2, 0] + d.qpos[m.joint(b.jntadr[0] + 1).qposadr[0]] * d.xmat[b.id].reshape(3, 3)[2, 1])
                if give < 0.002:
                    continue
                pressed = True
                u = ax[:2] / max(np.hypot(*ax[:2]), 1e-6)
                w = math.sqrt(max(duster.R ** 2 - max(duster.R - give, 0) ** 2, 0)) * np.array([-u[1], u[0]])
                e = u * self.half * abs(np.hypot(*ax[:2]))
                cov.press([p[:2] + e + w, p[:2] + e - w, p[:2] - e - w, p[:2] - e + w])
        if pressed:
            self.press_s += self.EVERY
            self.forces.append(f)
            self.peak = max(self.peak, f)


# ---------------------------------------------------------------- the scene for homebot
def build(seed=0, robot="tall_onepost"):
    room, tops, used, stand = make_layout(seed)
    extra = duster.mjcf(*stand) + "".join(DECOR[k].body(x, y, z, yaw) for k, (_, x, y, yaw, z) in used.items())
    s = stand[0]
    room.add_footprint("duster_stand", s[:2], (0.06, 0.06))
    start = (-room.length / 2 - 0.75, room.door[0], 0.0)
    xml = room.mjcf(extra_worldbody=extra, extra_top=duster.CONTACT)
    env = SimpleEnv(xml, start=start, robot=robot, seed=seed, keep_out=room.keep_out)
    dust = Dust(env.model, tops)
    env.hooks.append(lambda m, d: dust.step(env.model, env.data))
    env.props.update(room=room, tops=tops, dust=dust, used=used)
    return env, room, duster.item(*stand)


def setup(seed, run_dir, robot=None):
    from homebot.nav import Navigator

    env, room, item = build(seed, robot or "tall_onepost")
    L, W = room.length / 2, room.width / 2
    env.robot.navigator = Navigator(bounds=(-L - 0.95, L, -W, W), origin=(0.0, room.door[0]), door=(-L, room.door[0], 0.0))
    used = env.props["used"]
    ctx = make_context(env, [item, *(DECOR[k].entry() for k in used)], run_dir, cameras=("overview", "top"), video_cams=("overview",), tracked=("duster",), loose=tuple(used),
                       contact_bodies={"left": ["duster"], "right": ["duster"]}, layout={"length": room.length, "width": room.width, "things": used})
    ctx.memory["tops"], ctx.memory["dust"] = env.props["tops"], env.props["dust"]
    ctx.memory["on_top"] = {k: v[0] for k, v in used.items()}
    env.robot.wait(0.5)
    p, R = ctx.truth.pose("duster")  # its fluff gives, so it hangs a little lower in the stand than drawn
    ctx.tools.get("duster")["location"].update(pos=p.tolist(), R=R.tolist(), stand="duster_stand")  # by camera: looks for the stand before it puts the duster in
    ctx.memory["stood_at"] = {k: tuple(v.copy() for v in ctx.truth.pose(k)) for k in used}
    if ctx.world is not ctx.truth:  # by camera: the robot remembers where each thing was, to within a few cm, and has to look
        for k, (p, R) in {"duster": (p, R), **ctx.memory["stood_at"]}.items():
            ctx.world.place(k, p, R)
            ctx.world.mislay(k)
        duster.eyes(ctx.world)
    return ctx, env, ctx.rec


BESIDE = 0.04  # m: a strip round each thing that the duster's stem keeps out of


def _dusted(ctx):
    d, plan = ctx.memory["dust"], ctx.memory.get("dusting", {})
    out, tot, got, open_tot, open_got = {}, 0.0, 0.0, 0.0, 0.0
    for n in plan:
        cov = d.covers[n]
        standing = Cover(cov.top, [t for k in ctx.truth.loose_objects() if ctx.memory["on_top"].get(k) == n for t in _outline_now(ctx, k)])
        cov.free = standing.free
        clear = standing.free & Cover(cov.top, [dataclasses.replace(t, half=(t.half[0] + BESIDE, t.half[1] + BESIDE)) for t in standing.things]).free
        open_tot, open_got = open_tot + clear.sum(), open_got + (clear & cov.done).sum()
        out[n] = round(cov.share(), 3)
        tot, got = tot + cov.free.sum(), got + (cov.free & cov.done).sum()
    share = float(got / max(tot, 1))
    away = float(open_got / max(open_tot, 1))
    return Check("surfaces_dusted", away >= 0.9, {"away_from_things": round(away, 3), "all": round(share, 3), **out}, 0.9, "sim_state",
                 f"share the fluff pressed on of the surface over {100 * BESIDE:.0f} cm from anything standing; all: of everything not under a thing", real_robot="before and after pictures in raking light")


def _outline_now(ctx, k):
    p, R = ctx.truth.pose(k)
    return outlines(DECOR[k], p[0], p[1], math.atan2(R[1, 0], R[0, 0]))


def _nothing_knocked(ctx):
    out = {}
    for k, (p0, R0) in ctx.memory["stood_at"].items():
        p, R = ctx.truth.pose(k)
        cos = (np.trace(R0.T @ R) - 1) / 2
        out[k] = {"moved_mm": round(1000 * float(np.linalg.norm(p - p0))), "turned_deg": round(math.degrees(math.acos(np.clip(cos, -1, 1)))), "upright": bool(R[2, 2] > 0.95)}
    bad = [k for k, v in out.items() if not v["upright"] or v["moved_mm"] > 20 or (v["turned_deg"] > 15 and not ctx.tools.get(k).get("round"))]  # a round candle looks the same however it is turned
    return Check("things_as_before", not bad, {"wrong": bad, **{k: v for k, v in out.items() if v["moved_mm"] > 2}}, "20 mm, 15 deg unless round, upright", "sim_state",
                 real_robot="head camera compares with the picture from before")


def _stray(ctx):
    """The usual check, except that the duster may rest against the palm, and fingers may touch what they moved."""
    seen, moved = ctx.robot.other_contact, ctx.memory.get("handled", [])
    palm = {k: v for k, v in seen.items() if (k[0] in ("link_r6", "link_l6") and k[1].startswith("duster")) or (k[0].startswith("link_r") and k[0][6:] in ("6", "7l", "7r") and k[1] in moved)}
    for k in palm:
        seen.pop(k)
    try:
        return common_checks()["no_stray_contact"](ctx)
    finally:
        seen.update(palm)


def _duster_home(ctx):
    p, R = ctx.truth.pose("duster")
    e = float(np.linalg.norm(p - np.array(ctx.tools.get("duster")["location"]["pos"])))
    held = any(all(ctx.robot.touching(h, "duster")) for h in ctx.robot.hands)
    return Check("duster_back", e < 0.06 and not held, round(e, 3), 0.06, "sim_state", real_robot="head camera")


CHECKS = {"surfaces_dusted": _dusted, "things_as_before": _nothing_knocked, "duster_back": _duster_home, **common_checks(), "no_stray_contact": _stray}
PROXIES = (
    "dust is a mark on 1 cm cells: gone where the fluff pressed on it; none is pushed along, falls to the floor or stays behind a dirty duster",
    "the fluff is four soft-sprung cylinders, its stiffness, weight and friction are guesses",
    "furniture, and what stands on it, comes from the simulator",
)
