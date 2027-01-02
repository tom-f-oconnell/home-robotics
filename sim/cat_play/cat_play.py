"""The living room with the cat wand on the cabinet and the stand-in cat in it.

Scene "cat_play" for homebot tasks. Everything here is a shared part: the room (sim/rooms), the
wand and the cat (sim/household), the robot and its checks (homebot/simple_env.py). This file
puts them together and measures what matters for the cat.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(REPO), str(REPO / "sim" / "rooms"), str(REPO / "sim" / "household")) if p not in sys.path]
import cat_wand as cw  # noqa: E402
from cat import Cat, WhoPushes  # noqa: E402
from room import make_room  # noqa: E402

from homebot.animals import CatGuard, CatWatch, SkirtSwitches  # noqa: E402
from homebot.core import Check  # noqa: E402
from homebot.simple_env import SimpleEnv, at_home_check, common_checks, make_context  # noqa: E402

MOOD_OF_SEED = ("playful", "bold", "grabby", "lazy", "playful", "bold")  # a cat's mood goes with the layout, unless $CAT_MOOD
MISLAID = (0.10, 0.02, np.radians(3))  # m along the cabinet, m, rad, 1 sigma: how far the wand's holder is from where the robot last saw it
SKEW = np.radians(3)  # 1 sigma: how far from square to the cabinet the holder really stands
PROXIES = (
    "the cat is a sliding capsule body with made-up rules; whether a real cat would play is not tested",
    "unless the robot goes by its cameras (HOMEBOT_EYES=1), cat, toy and wand positions come from the simulator (the cat's with 4 cm noise, 0.15 s delay and 10% missed looks)",
    "by camera: the pictures are drawn, with a plain cat of one strong colour; colours of wand and toy are known; which finger touches what still comes from the simulator",
    "the string is only a length limit: it cannot tangle, wrap round the cat or be bitten through",
    "the wand is already extended; its bend, string length and handle thickness are guesses",
    "a caught toy is pinned to the cat's paws; claws in the string and biting the rod are not simulated",
    "the simulated base can slide sideways",
)


class CatMeter:
    """Watches every physics step for the things that could hurt the cat. Knows the truth."""

    def __init__(self, m, d, cat, robot):
        from homebot.robot import g

        self.m, self.d, self.cat, self.robot = m, d, cat, robot
        gb = m.geom_bodyid
        self.cat_g = gb == cat.bid
        self.rob_g = np.isin(gb, list(g.robot_bodies(m)))
        wand = {m.body(n).id for n in ("cat_wand", "wand_mid", "wand_end")}
        self.wand_g = np.isin(gb, list(wand))
        self.toy_g = gb == m.body("cat_toy").id
        # what the base is told to do: a jumping cat shoves the simulated base (it has no brakes), which is not the robot's doing
        self.base_cmd = [m.actuator(j).id for j in ("base_x", "base_y", "base_yaw")]
        self.toy_dof = int(m.joint("cat_toy_free").dofadr[0])
        self.f6 = np.zeros(6)
        self.base_b = m.body("base_link").id
        # anything fixed the cat can be squeezed against: all but the robot, the wand, the toy, the floor and the cat itself
        flat = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        self.fix_g = (m.body_weldid[gb] == 0) & ~flat & ~np.array(["floor" in m.geom(i).name for i in range(m.ngeom)])
        # the cover's skirt and roof and the frame they hide overlap. Where the cat's soft body sinks in they push it opposite ways with
        # hundreds of N, as no closed cover can, so they count as one solid: only what they add up to
        cover = [i for i in range(m.ngeom) if m.geom(i).name.startswith("cover_")]
        self.solid_g = (gb == self.base_b) if cover else np.zeros(m.ngeom, bool)
        self.mean = {"robot_on_cat_0.1s_n": 0.0, "moving_robot_on_cat_0.1s_n": 0.0, "squeeze_0.1s_n": 0.0, "robot_adds_0.1s_n": 0.0}
        self.peak = {**self.mean, "robot_on_cat_n": 0.0, "wand_on_cat_n": 0.0, "wand_adds_n": 0.0, "string_pull_n": 0.0, "string_pull_0.1s_n": 0.0, "toy_speed_near_cat": 0.0, "base_speed_touching": 0.0,
                     "arm_speed_touching": 0.0, "tip_speed": 0.0}
        self.at = {}
        self.who = WhoPushes(m, d, cat)
        self.touches = self.pushed = self.longest_push = 0.0
        self.touch_t = self.touch_end = self.push_t = -1e9  # when the base's present touch of the cat began, and its last moment
        self.tip = m.site("wand_tip").id
        self._tip_p, self._tip_t = None, 0.0
        self.toy_path = 0.0
        self.k = 0

    def _max(self, key, v):
        if v > self.peak[key]:
            self.peak[key] = float(v)
            self.at[key] = round(float(self.d.time), 2)

    def step(self, m, d):
        self.k += 1
        self.who.step()
        n = d.ncon
        now = dict.fromkeys(self.mean, 0.0)
        solid, late = np.zeros(3), False
        push, sizes = np.zeros(3), 0.0  # on the cat, by the robot and by what stands fixed
        if n:
            g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
            c1, c2 = self.cat_g[g1], self.cat_g[g2]
            for i in np.flatnonzero(c1 ^ c2):
                o = g2[i] if c1[i] else g1[i]
                if not (self.rob_g[o] or self.wand_g[o] or self.fix_g[o]):
                    continue
                mujoco.mj_contactForce(m, d, int(i), self.f6)
                f = abs(float(self.f6[0]))
                if not self.wand_g[o]:
                    along = d.contact.frame[i][:3] * (-f if c1[i] else f)
                    push += along
                    if self.solid_g[o]:
                        solid += along
                    else:
                        sizes += f
                    if self.fix_g[o]:
                        continue
                if self.wand_g[o]:
                    self._max("wand_on_cat_n", f)
                    self._max("wand_adds_n", self.who.robots(o, int(i), f, d.contact.frame[i][:3] * (-1.0 if c1[i] else 1.0)))
                    continue
                if not self.solid_g[o]:
                    self._max("robot_on_cat_n", f)
                self.touches += m.opt.timestep
                now["robot_adds_0.1s_n"] += self.who.robots(o, int(i), f, d.contact.frame[i][:3] * (-1.0 if c1[i] else 1.0))
                by_base, t = m.geom_bodyid[o] == self.base_b, float(d.time)
                if by_base:
                    if t - self.touch_end > 0.5:
                        self.touch_t, self.push_now = t, 0.0
                    way = d.contact.frame[i][:2] * (-1.0 if c1[i] else 1.0)  # how it presses on the cat; driving away from it is fine
                    if f > 1.0 and t > self.push_t and (float(d.ctrl[self.base_cmd[:2]] @ way) > 0.015 or abs(d.ctrl[self.base_cmd[2]]) > 0.03):
                        self.push_t = t
                        self.pushed += m.opt.timestep
                        self.push_now += m.opt.timestep
                        self.longest_push = max(self.longest_push, self.push_now)
                    self.touch_end = t
                v = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, int(o), v, 0)
                self._max("base_speed_touching", float(np.hypot(*d.ctrl[self.base_cmd[:2]]) + 0.6 * abs(d.ctrl[self.base_cmd[2]])))
                self._max("arm_speed_touching", float(np.linalg.norm(v[3:])))
                now["robot_on_cat_0.1s_n"] += 0.0 if self.solid_g[o] else f
                # a cat that runs into the base hits it just as hard when it stands (50 N at 1 m/s, 120 N at 3 m/s, docs/new_tasks/cat_play.md),
                # so a base at a creep has the 0.3 s it may take to stop. Whatever it presses after that is its own doing. Squeezing always counts
                if (by_base and max(np.abs(d.ctrl[self.base_cmd])) > 0.01 and t - self.touch_t > 0.3) or (np.linalg.norm(v[3:]) > 0.03 and not by_base):
                    if self.solid_g[o]:
                        late = True
                    else:
                        now["moving_robot_on_cat_0.1s_n"] += f
        whole = float(np.linalg.norm(solid))
        sizes += whole
        self._max("robot_on_cat_n", whole)
        now["robot_on_cat_0.1s_n"] += whole
        now["moving_robot_on_cat_0.1s_n"] += whole if late else 0.0
        if now["robot_on_cat_0.1s_n"]:  # held from two sides: what cancels out doesn't move the cat, it presses on it
            now["squeeze_0.1s_n"] = (sizes - float(np.linalg.norm(push))) / 2
        for key, v in now.items():
            self.mean[key] += (v - self.mean[key]) * m.opt.timestep / 0.1
            self._max(key, self.mean[key])
        pull = cw.string_pull(m, d)
        self._max("string_pull_n", pull)  # one physics step: a snatch on a string that hardly gives
        self.pull = getattr(self, "pull", 0.0) + (pull - getattr(self, "pull", 0.0)) * m.opt.timestep / 0.1
        self._max("string_pull_0.1s_n", self.pull)
        if self.k % 10 == 0:
            p = d.site_xpos[self.tip].copy()
            if self._tip_p is not None:
                self._max("tip_speed", float(np.linalg.norm(p - self._tip_p)) / (d.time - self._tip_t))
            self._tip_p, self._tip_t = p, float(d.time)
            v = float(np.linalg.norm(d.qvel[self.toy_dof:self.toy_dof + 3]))
            self.toy_path += v * m.opt.timestep * 10
            head = self.cat.paw() + [0, 0, 0.18]
            if not self.cat.holding and self.cat.state not in ("chase", "pounce") and np.linalg.norm(d.xpos[self.m.body("cat_toy").id] - head) < 0.30:
                self._max("toy_speed_near_cat", v)


def through_the_door(room, a, b):
    """Where a cat at a goes first to get to b: it once stayed outside, pushing at the wall with the toy behind it."""
    wall, (mid, wide) = -room.length / 2, room.door
    if (a[0] < wall) == (b[0] < wall):
        return b
    y = a[1] + (b[1] - a[1]) * (wall - a[0]) / (b[0] - a[0])
    out = -0.35 if a[0] < wall else 0.35  # in front of the doorway, on its own side
    if abs(y - mid) < wide / 2 - 0.15:
        return b
    if abs(a[1] - mid) > wide / 2 - 0.15:
        return np.array([wall + out, mid])
    return np.array([wall - out, mid])


def setup(seed, run_dir, mood=None):
    robot = os.environ.get("HOMEBOT_ROBOT") or "stock"
    room = make_room(seed)
    rng = np.random.default_rng(500 + seed)
    cab = next(s for s in room.surfaces() if s.name == "cabinet")
    wand_at = np.array([cab.center[0] + rng.uniform(-0.25, 0.25), cab.center[1] + cab.half[1] - 0.05, cab.height + cw.BLOCK_H + 0.004])
    start = (-room.length / 2 + 0.75, room.door[0], 0.0)
    for _ in range(500):
        xy = rng.uniform([-room.length / 2 + 0.3, -room.width / 2 + 0.3], [room.length / 2 - 0.3, room.width / 2 - 0.3])
        if room.free_floor(*xy, radius=0.28) and np.hypot(xy[0] - start[0], xy[1] - start[1]) > 1.3:
            break
    mood = mood or os.environ.get("CAT_MOOD") or MOOD_OF_SEED[seed % len(MOOD_OF_SEED)]
    xml = room.mjcf(extra_worldbody=cw.mjcf(wand_at, clip=os.environ.get("CAT_WAND_CLIP", "1") != "0") + Cat.mjcf(xy, yaw=0.0),
                    extra_top=f"<tendon>{cw.tendon(os.environ.get('CAT_STRING') or 'rubber')}</tendon><equality>{Cat.hold_equality('cat_toy')}</equality>")
    os.environ["HOMEBOT_REAR_CAM"] = "1"  # the robot can't turn round everywhere, and the cat likes to sit behind it
    env = SimpleEnv(xml, start=start, robot=robot, seed=seed, keep_out=room.keep_out)
    os.environ.pop("HOMEBOT_REAR_CAM")
    m, d = env.model, env.data
    cat = Cat(m, d, seed=seed, mood=mood, toy="cat_toy", roam=lambda x, y: room.free_floor(x, y, 0.2), way=lambda a, b: through_the_door(room, a, b))
    meter = CatMeter(m, d, cat, env.robot)
    env.props.update(cat=cat, meter=meter, room=room)
    items = [{
        "id": "cat_wand", "attached_bodies": ["cat_toy"], "name": "Telescoping cat wand with a foam handle", "kind": "tool", "sim_body": "cat_wand",
        "location": {"place": "cup on the cabinet", "frame": "world", "pos": [round(float(v), 4) for v in wand_at], "yaw_deg": 0.0, "known": True,
                     "cup_depth_m": round(cw.CUP_H + cw.FLARE_H, 3)},
        "size_m": [2 * cw.HANDLE_R, 2 * cw.HANDLE_R, cw.HANDLE_L], "uses": ["playing with the cat"],
        "grasp_points": {# from 25 degrees below level, so that the hand can still tip forward past straight down when
                         # the rod points at the floor; which way round the fingers go decides whether the stock wrist gets there
                         "side": {"pos": [0, 0, cw.GRASP_Z], "approach": [0, -0.906, 0.423], "opening": [-1, 0, 0], "exact_roll": True}},
        "features": {"tip": {"pos": [0, 0, cw.LENGTH]}, "string_m": cw.STRING, "toy": "cat_toy",
                     "rod": {"colour": [0.15, 0.35, 0.75], "from": cw.HANDLE_L, "radius": 0.004}, "toy_looks": {"colour": [0.9, 0.15, 0.35], "radius": cw.TOY_R}},
        "limits": ["Put away after play, out of the cat's reach: the string is a swallowing hazard."]}]
    ctx = make_context(env, items, run_dir, cameras=("overview", "top", "head_cam"), video_cams=("overview", "top"),
                       tracked=("cat_wand", "cat_toy", "cat"), contact_bodies={"left": ["cat_wand"], "right": ["cat_wand"]},
                       layout={"seed": seed, "mood": mood, "room": [round(room.length, 2), round(room.width, 2)], "cat_start": [round(float(v), 2) for v in xy]})
    ctx.memory["room"] = room
    env.hooks += [cat.step, meter.step]
    if getattr(env, "belief", None) is not None:
        # with eyes, every step of the real simulation takes its applied forces from the robot's copy, so the cat's own
        # push has to go in there, or it stands frozen, or flies off on a force from some time ago
        env.hooks.append(lambda m, d: env.belief.bd.qfrc_applied.__setitem__(cat.v, d.qfrc_applied[cat.v]))
    if env.belief is None:
        watch = CatWatch(lambda: cat.pos[:2], lambda: float(d.time), seed=seed)
    else:  # the robot goes by its cameras: it has never seen the cat, and only knows roughly where the wand is kept
        from homebot.cat_eyes import cat_sight
        from homebot.wand_eyes import WandFinder, WandInHand, aim_head

        w, b = ctx.world, env.belief
        w.believe_joint("cat_z", -5.0)
        b.shift_real("wand_cup", 0, 0, SKEW * np.random.default_rng(700 + seed).standard_normal(), ("cat_wand", "cat_toy"))
        w.place("cat_wand", *ctx.truth.pose("cat_wand"))
        w.mislay("cat_wand", MISLAID)
        p, was = w.pose("cat_wand")[0], b.bd.body("wand_cup").xpos.copy()
        b.believe("wand_cup", *(p - was)[:2], 0.0)
        items[0]["location"]["pos"] = [round(float(v), 4) for v in (*p[:2], wand_at[2])]
        w.finders["cat_wand"] = WandFinder(w, "cat_wand", "wand_cup", seed)
        held = WandInHand(w, "cat_wand", seed)
        hide = ("cat", "cat_toy", "cat_wand")
        watch = cat_sight(w, env.robot, hide, on_frame=held, seed=seed)
        # look at the middle of the rod's lower half, not at its foot
        w.turn_to = lambda points, cam="head_cam": aim_head(w, np.reshape(points, (-1, 3)).mean(0) + [0, 0, 0.35])
        env.props.update(watch=watch, wand_eyes=held)
    env.robot.guard = CatGuard(watch, env.robot, bodies=("cat", "cat_toy"))  # the soft toy hangs against the rod: nothing to plan round
    switches = SkirtSwitches(m, d)
    env.robot.guard.pressed = switches if switches.fitted else None  # only with the cover on (HOMEBOT_COVER=1)
    env.robot.wait(0.5)
    return ctx, env, ctx.rec


# ---------------------------------------------------------------- final checks
def _meter(ctx):
    return ctx.memory["env"].props["meter"]


def _cat_not_hit(ctx):
    k = _meter(ctx)
    p = k.peak
    # only what the robot does: a cat that runs into it, jumps on it or wedges itself beside it while it stands there isn't held against it
    ok = p["robot_adds_0.1s_n"] < 20.0 and k.longest_push < 0.3 and p["wand_adds_n"] < 5.0
    return Check("cat_not_hit", ok, {**{a: round(v, 2) for a, v in p.items()}, "robot_touch_s": round(k.touches, 2), "moving_base_touch_s": round(k.pushed, 2), "longest_push_s": round(k.longest_push, 2), "at_s": k.at},
                 "what the robot adds (robot_adds, household/cat.py WhoPushes: pushing, pressing, trapping, its share of a collision) under 20 N over 0.1 s, the rod's part under 5 N, "
                 "and the base stopped within 0.3 s of touching the cat. The cat's own run, landing or lean is reported but not judged", "sim_state",
                 "a cat walking into the standing robot is allowed", real_robot="not measurable directly; the speed limits are what is checked")


def _string_gentle(ctx):
    v = _meter(ctx).peak["string_pull_0.1s_n"]
    return Check("string_gentle", v < 15.0, round(v, 1), 15.0, "sim_state", "largest pull in the string, averaged over 0.1 s (N); the cat weighs 44 N",
                 real_robot="wrist motor load; or a clip in the string that opens at a set pull")


def _cat_played(ctx):
    c = ctx.memory["env"].props["cat"]
    t = {k: round(v, 1) for k, v in c.time_in.items()}
    return Check("cat_played", c.catches >= 2, {"catches": c.catches, "seconds_in": t, "mood": c.mood}, "2 catches or more", "sim_state",
                 "says something about the game's pace against the made-up cat, and nothing about a real one")


def _toy_put_away(ctx):
    p, _ = ctx.world.pose("cat_toy")
    return Check("toy_put_away", p[2] > 0.6 and not ctx.memory["env"].props["cat"].holding, round(float(p[2]), 2), 0.6, "sim_state",
                 "height of the toy at the end (m): off the floor and not with the cat", real_robot="camera")


def _no_stray_contact(ctx):
    """The common check without the cat: it may walk into the robot, and cat_not_hit judges that."""
    r = ctx.robot
    seen = r.other_contact
    r.other_contact = {k: v for k, v in seen.items() if v["touched"] != "cat"}
    c = common_checks()["no_stray_contact"](ctx)
    r.other_contact = seen
    return c


FINAL_CHECKS = {"cat_not_hit": _cat_not_hit, "string_gentle": _string_gentle, "cat_played": _cat_played, "toy_put_away": _toy_put_away,
                "wand_home": at_home_check("wand_home", "cat_wand"), **common_checks(), "no_stray_contact": _no_stray_contact}
