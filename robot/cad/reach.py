"""How deep can each candidate robot put its (empty) hand onto a high cupboard shelf?

    python -m robot.cad.reach                 # writes robot/cad/reach.json, which render.py draws (3 min)
    python -m robot.cad.reach --robots tall --lift-extra 0.5 --first 1.40 --second 1.62 --out /tmp/r.json

A search over lift, arm joints and where the base stands (cross-entropy method on MuJoCo
kinematics and contacts). A pose counts if:
  * nothing touches: the arm, the other arm, the cupboard, the counter;
  * the base stays 2 cm off the counter;
  * the hand is within 30 degrees of level, so it could still put a cup down;
  * the robot can get there by driving straight in, with the arm already in that pose.
So the depths are what the search found, not proven maxima, and an arm that unfolds inside
the cupboard might get deeper. Where no pose counts, it looks for the highest one just in
front of the cupboard instead. Payload, sagging and dishes in the way are not considered.

The high arm is the right one, or the left one if only that is on a post. For those robots it
then also looks for a pose of the other arm, with the hand down in the pulled-out lower rack of
a dishwasher beside the robot, while the high hand stays where it is.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
warnings.filterwarnings("ignore", message="Attach")
sys.path.insert(0, str(HERE.parent / "aharobot"))
import variants  # noqa: E402

COUNTER = 0.90  # m, top; its front edge is y = 0
CAB_FRONT, CAB_BACK = 0.30, 0.65  # m behind the counter's front edge
BAY = 0.40  # m wide
BOARD = 0.012
CLEAR = 0.02  # m between base and counter
CHASSIS = ((-0.583, 0.069), (-0.276, 0.276))  # base frame, as in sim/dishwasher_loading
TILT = np.radians(30)
RACK = 0.27  # m, half the dishwasher rack; its floor is at 0.14 m, 0.30 m in front of the counter
RACK_HAND = (-0.30, 0.24)  # m, y and z where the low hand should be
DRIVE = np.linspace(0, 0.5, 9)  # m back along the heading, checked for contacts
MARGIN = 0.004  # m to spare between hand and shelf


def dishwasher():
    """Boxes (lo, hi) of an open door and a lower rack pulled out over it, centred on x = 0."""
    y, t = RACK_HAND[0], 0.005
    return [((-0.30, -0.62, 0.06), (0.30, 0, 0.10)), ((-RACK, y - RACK, 0.13), (RACK, y + RACK, 0.14)),
            *(((x - t, y - RACK, 0.14), (x + t, y + RACK, 0.24)) for x in (-RACK, RACK)),
            *(((-RACK, y + a - t, 0.14), (RACK, y + a + t, 0.24)) for a in (-RACK, RACK))]


def high_side(robot):
    return "l" if variants.ROBOTS[robot].riser_arms == "l" else "r"


def boards(first, second, side="r"):
    """Boxes (lo, hi) of a cupboard two bays wide: side walls, divider, two shelves, a top, a back.
    The hand goes into the bay centred on x = 0; the other bay is on the other arm's side."""
    x0, x1 = (-1.5 * BAY, 0.5 * BAY) if side == "r" else (-0.5 * BAY, 1.5 * BAY)
    top = second + (second - first)
    out = [((x0, CAB_FRONT, z - BOARD), (x1, CAB_BACK, z)) for z in (first, second, top)]
    out += [((x - BOARD / 2, CAB_FRONT, first), (x + BOARD / 2, CAB_BACK, top)) for x in (x0, x0 + BAY, x1)]
    return out + [((x0, CAB_BACK, first - BOARD), (x1, CAB_BACK + BOARD, top))]


def model(robot, lift_extra, first, second):
    def boxes(some):
        return "".join('<geom type="box" pos="{} {} {}" size="{} {} {}"/>'.format(
            *(np.add(a, b) / 2), *(np.subtract(b, a) / 2)) for a, b in some)

    xml = boxes([((-1.5, 0, 0), (1.5, CAB_BACK, COUNTER)), *boards(first, second, high_side(robot))])
    xml += f'<body name="dishwasher" mocap="true" pos="9 0 0">{boxes(dishwasher())}</body>'
    spec = variants.attach(f'<mujoco><option integrator="implicitfast" cone="elliptic" impratio="10"/><worldbody>{xml}</worldbody></mujoco>',
                           robot, lift_extra=lift_extra)
    return spec.compile()


class Search:
    def __init__(self, robot, lift_extra, first, second, shelf, up=False):
        self.up = up  # look for height in front of the cupboard, not depth in it
        self.m = model(robot, lift_extra, first, second)
        self.d = mujoco.MjData(self.m)
        variants.set_home(self.m, self.d, robot, lift=0.3)
        self.side, self.other = ("r", "l") if high_side(robot) == "r" else ("l", "r")
        self.floor = (first, second)[shelf]
        self.ceil = self.floor + second - first - BOARD
        self.joints = [self.m.joint(f"joint_{self.side}{i}") for i in range(1, 7)]
        self.arm = [j.qposadr[0] for j in self.joints]
        self.base = [self.m.joint(f"base_{k}").qposadr[0] for k in ("x", "y", "yaw")]
        # lift, 5 arm joints, base x, heading off straight, distance kept back
        self.lo = np.array([j.range[0] for j in self.joints] + [-0.9, -1.0, 0.0])
        self.hi = np.array([j.range[1] for j in self.joints] + [0.9, 1.0, 0.3])
        self.lo[0] = max(0.0, self.hi[0] - 0.9)
        self.site = self.m.site(f"{self.side}_tcp").id
        self.d.qpos[self.m.joint(f"joint_{self.side}7r").qposadr[0]] = 0.03
        self.d.qpos[self.m.joint(f"joint_{self.side}7l").qposadr[0]] = -0.03

    def place(self, v, back=0.0):
        yaw = np.pi / 2 + v[7]
        c, s = np.cos(yaw), np.sin(yaw)
        y = -CLEAR - max(s * a + c * b for a in CHASSIS[0] for b in CHASSIS[1]) - v[8]
        self.d.qpos[self.arm] = v[:6]
        self.d.qpos[self.base] = v[6] - back * c, y - back * s, yaw
        mujoco.mj_kinematics(self.m, self.d)

    def touching(self):
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        dist = self.d.contact.dist
        return float(np.sum(np.maximum(MARGIN - dist, 0))) if len(dist) else 0.0

    def score(self, v):
        """(depth m, how much the rules are broken)"""
        self.place(v)
        p, R = self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3)
        bad = max(abs(p[0]) - BAY / 2 + 0.03, 0)
        if self.up:
            bad += max(CAB_FRONT - 0.10 - p[1], 0) + max(p[1] - CAB_FRONT + 0.02, 0)
        else:
            bad += max(self.floor + 0.02 - p[2], 0) + max(p[2] - self.ceil + 0.02, 0)
        for a in (1, 2):  # opening and approach directions
            bad += 0.3 * max(abs(R[2, a]) - np.sin(TILT), 0)
        bad += 0.3 * max(0.5 - R[1, 2], 0)  # pointing into the cupboard, at most 60 degrees off
        depth = p[2] if self.up else min(p[1], CAB_BACK) - CAB_FRONT
        if bad < 0.15:
            bad += self.touching()
            for b in DRIVE[1:]:
                self.place(v, b)
                bad += self.touching()
        else:
            bad += 1
        return depth, bad

    def aim_low(self, v):
        """From here on, v is the other arm (lift, 5 joints) and where the dishwasher is (x), with
        everything else as in the high pose v."""
        self.place(v)
        joints = [self.m.joint(f"joint_{self.other}{i}") for i in range(1, 7)]
        self.arm = [j.qposadr[0] for j in joints]
        x = 1 if self.other == "r" else -1
        here = self.d.qpos[self.base[0]]
        far = sorted((here + 0.55 * x, here + 1.0 * x))
        self.lo = np.array([j.range[0] for j in joints] + [far[0]])
        self.hi = np.array([j.range[1] for j in joints] + [far[1]])
        self.hi[0] = 0.6
        self.site = self.m.site(f"{self.other}_tcp").id
        self.score = self.score_low

    def place_low(self, v, lift=0.0):
        self.d.qpos[self.arm] = v[:6]
        self.d.qpos[self.arm[0]] += lift
        self.d.mocap_pos[0, 0] = v[6]
        mujoco.mj_kinematics(self.m, self.d)

    def score_low(self, v):
        """(minus the distance to the middle of the rack, how much the rules are broken): pointing
        down, touching nothing, also while the lift comes down the last 30 cm."""
        self.place_low(v)
        p, R = self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3)
        bad = 0.3 * max(np.cos(TILT) + R[2, 2], 0)
        for up in (0, 0.1, 0.2, 0.3):
            self.place_low(v, up)
            bad += self.touching()
        return -float(np.linalg.norm(p - (v[6], *RACK_HAND))), bad

    def run(self, seed, start=None, rounds=130, pop=160):
        rng = np.random.default_rng(seed)
        span = self.hi - self.lo
        mean, std = rng.uniform(self.lo, self.hi), span * 0.4
        if len(mean) == 9:
            mean[0], mean[7], mean[8] = self.hi[0] - 0.2 * rng.random(), 0.3 * rng.normal(), 0.02
        if start is not None:  # polish an earlier find
            mean, std = np.array(start), span * 0.06
        best = (-9.0, 9.0, None if start is None else mean)
        for k in range(rounds):
            x = np.clip(mean + std * rng.standard_normal((pop, len(mean))), self.lo, self.hi)
            if best[2] is not None:
                x[0] = best[2]
            weight = 3 * 10 ** min(2.0, 3 * k / rounds)
            s = [self.score(v) for v in x]
            cost = np.array([-a + weight * b for a, b in s])
            i = np.argsort(cost)[: pop // 8]
            mean = 0.2 * mean + 0.8 * x[i].mean(0)
            std = 0.2 * std + 0.8 * x[i].std(0) + 1e-4 * span
            a, b = s[i[0]]
            best = (a, b, x[i[0]])
        return best


def one(job):
    robot, extra, first, second, shelf, seed, start, *up = job
    s = Search(robot, extra, first, second, shelf, *up)
    depth, bad, v = s.run(seed, start)
    s.place(v)
    R = s.d.site_xmat[s.site].reshape(3, 3)
    return dict(depth=depth, bad=bad, v=v.tolist(), q=[round(float(k), 5) for k in s.d.qpos],
                tilt=float(np.degrees(np.arcsin(R[2, 2]))), tcp=s.d.site_xpos[s.site].tolist())


def low(job):
    robot, extra, first, second, high, seed = job
    s = Search(robot, extra, first, second, 1)
    s.aim_low(np.array(high))
    miss, bad, v = s.run(seed)
    s.place_low(v)
    return dict(miss=-miss, bad=bad, v=v.tolist(), dishwasher_x=float(v[6]), high=high, q=[round(float(k), 5) for k in s.d.qpos])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="+", default=["tall", "pitch", "tall_onepost", "pitch_onepost"])
    ap.add_argument("--lift-extra", type=float, default=None, help="m, instead of the named robot's own")
    ap.add_argument("--first", type=float, default=1.55, help="m, top of the first shelf")
    ap.add_argument("--second", type=float, default=1.83)
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--out", default=str(HERE / "reach.json"))
    a = ap.parse_args()
    jobs = [(r, a.lift_extra, a.first, a.second, s, k, None) for r in a.robots for s in (0, 1) for k in range(a.seeds)]
    with ProcessPoolExecutor() as pool:
        got = list(pool.map(one, jobs))
        again = []
        for r in a.robots:
            for s in (0, 1):
                tries = sorted((g for j, g in zip(jobs, got) if j[0] == r and j[4] == s), key=lambda g: g["bad"] * 100 - g["depth"])
                again += [(r, a.lift_extra, a.first, a.second, s, 100 + k, g["v"]) for g in tries[:4] for k in range(2)]
        got += pool.map(one, again)
        jobs += again
    out = dict(first=a.first, second=a.second, lift_extra=a.lift_extra, reach={})
    for r in a.robots:
        for s in (0, 1):
            tries = [g for j, g in zip(jobs, got) if j[0] == r and j[4] == s]
            ok = sorted((g for g in tries if g["bad"] < 1e-6), key=lambda g: -g["depth"])
            good = [g for g in ok if g["depth"] > 0]
            if good:
                out["reach"][f"{r}_{s}"] = good[0] | dict(arrives=True)
            else:
                up = [one((r, a.lift_extra, a.first, a.second, s, k, None, True)) for k in range(6)]
                top = max((g for g in up if g["bad"] < 1e-6), key=lambda g: g["depth"])
                out["reach"][f"{r}_{s}"] = top | dict(arrives=False)
                print(f"{r}: hand gets up to {top['depth']:.2f} m in front of the cupboard")
            print(f"{r:6} {(a.first, a.second)[s]:.2f} m:", ", ".join(f"{g['depth'] * 100:.0f}" for g in ok[:6]) or "no way in",
                  "cm", f"(hand tilted {good[0]['tilt']:.0f} deg)" if good else "", f"[{len(ok)} of {len(tries)} searches]", flush=True)
    out["low"] = {}
    for r in a.robots:
        high = out["reach"][f"{r}_1"]
        if variants.ROBOTS[r].riser_arms != "l" or not high["arrives"]:
            continue
        with ProcessPoolExecutor() as pool:
            tries = list(pool.map(low, [(r, a.lift_extra, a.first, a.second, high["v"], k) for k in range(a.seeds)]))
        ok = sorted((g for g in tries if g["bad"] < 1e-6), key=lambda g: g["miss"])
        print(f"{r}: other hand in the rack, off its middle by", ", ".join(f"{g['miss'] * 100:.0f}" for g in ok[:6]) or "no way", "cm")
        if ok and ok[0]["miss"] < 0.10:
            out["low"][r] = ok[0]
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
