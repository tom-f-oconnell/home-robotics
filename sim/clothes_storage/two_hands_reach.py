"""Can both hands hold a folded garment by the same edge, pick it off the side table and lay
it in a drawer? Arm positions only, no physics: base + right arm are solved for, the left arm follows.

    python sim/clothes_storage/two_hands_reach.py --robot tall_onepost,pitch_onepost

The garment is the T-shirt (20 x 22 cm), into an otherwise empty drawer, the motions those of
put_away.lay_paths, with a hand `apart`/2 to either side of where the one hand would be. Printed: base poses that work, out of those tried.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import put_away as pa  # noqa: E402

dr, fs, g, al, sm = pa.dr, pa.fs, pa.g, pa.al, pa.sm
TOES = np.radians((0, 12, 24))  # hands turned towards each other; the pinched edge has to allow this much pivoting
R_, L_ = pa.S, pa.Holder.side


def follow(c2, d2, side, q0, p1, R, step=0.03):
    """fs.follow for either arm."""
    d2.qpos[c2.qadr[side]] = q0
    mujoco.mj_kinematics(c2.m, d2)
    p0 = g.tcp_pose(c2.m, d2, side)[0].copy()
    n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step)))
    path = []
    for k in range(1, n + 1):
        q, err = c2._ik_once(side, p0 + (p1 - p0) * k / n, False, 80, None, R)
        if err > 0.006 or np.abs(q[1:] - q0[1:]).max() > 0.7:
            return None
        d2.qpos[c2.qadr[side]] = q0 = q
        path.append(q)
    return path


def toed(R, off, toe):
    """The hand turned within the garment's plane so that it points towards the other one."""
    a, u = R[:, 2], off / np.linalg.norm(off)
    z = np.cos(toe) * a - np.sin(toe) * u
    return np.stack([np.cross(R[:, 1], z), R[:, 1], z], 1)


def both_ik(c, d2, q, targets, iters=120, stay=False):
    """Base and both arms together, from q = (base, right arm, left arm). Returns (q, error as in Controller.ik_pose).
    stay: leave the base where it is."""
    m = c.m
    base = [m.joint(j).id for j in ("base_x", "base_y", "base_yaw")]
    adr = np.r_[m.jnt_qposadr[base], c.qadr[R_], c.qadr[L_]].astype(int)
    dof = np.r_[m.jnt_dofadr[base], c.dadr[R_], c.dadr[L_]].astype(int)
    lo = np.r_[-9, -9, -9, m.jnt_range[c.jids[R_], 0], m.jnt_range[c.jids[L_], 0]]
    hi = np.r_[9, 9, 9, m.jnt_range[c.jids[R_], 1], m.jnt_range[c.jids[L_], 1]]
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for it in range(iters + 1):
        d2.qpos[adr] = q
        mujoco.mj_kinematics(m, d2)
        mujoco.mj_comPos(m, d2)
        e, J, err = [], [], 0.0
        for side, (p, R) in targets.items():
            site = m.site(f"{side}_tcp").id
            Rc = d2.site_xmat[site].reshape(3, 3)
            if Rc[:, 0] @ R[:, 0] < 0:  # half a turn is the same grip
                R = R @ np.diag([-1.0, -1.0, 1.0])
            rot = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            gap = p - d2.site_xpos[site]
            err = max(err, np.linalg.norm(gap) + 0.05 * np.linalg.norm(rot) + (1.0 if Rc[:, 2] @ R[:, 2] < 0 else 0.0))
            mujoco.mj_jacSite(m, d2, jp, jr, site)
            e += [gap, 0.3 * rot]
            J += [jp[:, dof], 0.3 * jr[:, dof]]
        if err < 0.002 or it == iters:
            return q, err
        e, J = np.concatenate(e), np.vstack(J)
        if stay:
            J[:, :3] = 0
        step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(e)), e)
        q = np.clip(q + np.clip(step, -0.15, 0.15), lo, hi)


def search(w, paths, apart, tries, seed=0, why=None):
    """paths: [(poses, direction of the garment's edge)]. Returns (base, [(q right, q left)], path) or None."""
    m = w.m
    ctrl = al.Controller(m, w.d)
    d2 = mujoco.MjData(m)
    c2 = al.Controller(m, d2)
    rng = np.random.default_rng(seed)
    why = Counter() if why is None else why
    options = [(k, s, poses, toe) for k, (poses, _) in enumerate(paths) for toe in TOES for s in (1, -1)]
    for t in range(tries):
        k, s, poses, toe = options[t % len(options)]
        off = s * apart / 2 * paths[k][1]
        d2.qpos[:] = w.d.qpos
        first = len(poses) // 2
        p, R = poses[first]
        Rr, Rl = toed(R, off, toe), toed(R, -off, toe)
        q, err, good = fs.base_arm_ik(c2, d2, p + off, Rr, rng)
        if err > 0.004 or not good or (ctrl.pitch_arm and q[6] < 0):
            why["right hand can't reach"] += 1
            continue
        d2.qpos[c2.qadr[R_]] = q[3:]
        g._set_base(m, d2, *q[:3])
        ql, el = c2._ik_search(L_, p - off, Rl, 120, 0.004)
        qq, el = both_ik(c2, d2, np.r_[q, ql], {R_: (p + off, Rr), L_: (p - off, Rl)})
        if el > 0.006 or (ctrl.pitch_arm and qq[6] < 0):
            why["both hands together can't reach"] += 1
            continue
        q, ql = qq[:9], qq[9:]
        g._set_base(m, d2, *q[:3])
        both = {first: (q[3:], ql)}
        bad = None
        for order in (range(first + 1, len(poses)), range(first - 1, -1, -1)):
            prev = both[first]
            for i in order:
                a = [follow(c2, d2, sd, prev[j], poses[i][0] + o, Ro) for j, (sd, o, Ro) in enumerate(((R_, off, Rr), (L_, -off, Rl)))]
                if None in a:
                    bad = "an arm can't follow"
                    break
                n = max(map(len, a))
                a = [[x[min(len(x) - 1, round((u + 1) * len(x) / n) - 1)] for u in range(n)] for x in a]
                both[i] = prev = (a[0][-1], a[1][-1])
                for qr, qq in zip(*a):
                    bad = bad or hit(w, c2, d2, qr, qq)
                if bad:
                    break
            if bad:
                break
        bad = bad or hit(w, c2, d2, *both[first])
        if bad:
            why[bad] += 1
            continue
        return q[:3], [both[i] for i in range(len(poses))], k, toe
    return None


def hit(w, c2, d2, qr, ql):
    d2.qpos[c2.qadr[R_]], d2.qpos[c2.qadr[L_]] = qr, ql
    mujoco.mj_forward(w.m, d2)
    hits = g.robot_collisions(w.m, d2, ["garment"], touch_ok=g.FINGERS[R_] + g.FINGERS[L_], touch_tol=0.006, self_collide=True)
    return f"{hits[0][0]} on {hits[0][1]}" if hits else None


def pick_path(w):
    size = dr.TYPES["tshirt"][0]
    edge = w.d.body("garment").xpos - [0, size[1] / dr.SEGMENTS / 2, 0]
    R = g.tcp_frame(pa.Y, pa.Z)
    p = edge + pa.NUDGE * pa.Y
    return [([(p - 0.10 * pa.Y, R), (p, R), (p + 0.10 * pa.Z, R)], pa.X)]


def job(a):
    robot, what, facing, apart, tries = a
    region = dr.Region(0 if what == "pick" else what, (-0.13, 0.13), "tshirt", "flat", facing)
    w = dr.World(robot=robot, kind="tshirt", home=dr.Home([region]))
    if what == "pick":
        paths = pick_path(w)
    else:
        w.open_now(what)
        w.d.qpos[w.m.joint("garment_free").qposadr[0]] += 5  # out of the way
        size = dr.TYPES["tshirt"][0]
        fy = dr.turned_size(size, facing)[1]
        spot = sm.Spot(what, np.array([0, dr.IN_D / 2 - 0.01 - fy / 2]), 0.0, "flat", facing, "floor")
        edge = pa.X if facing in ("front", "back") else pa.Y
        paths = []
        for held in ("spine", "open"):  # up to where the hands let go and leave
            for poses, at in pa.lay_paths(w, spot, size, held):
                paths.append((poses[: at + 2], edge))
    why = Counter()
    r = search(w, paths, apart, tries, why=why)
    return a, r is not None, None if r is None else (r[2], round(np.degrees(r[3])), sum(why.values()) + 1), why.most_common(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost,pitch_onepost")
    ap.add_argument("--apart", default="0.14", help="m between the hands")
    ap.add_argument("--tries", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(r, "pick", "front", float(s), a.tries) for r in a.robot.split(",") for s in a.apart.split(",")]
    jobs += [(r, i, f, float(s), a.tries) for r, i, f, s in itertools.product(a.robot.split(","), range(4), dr.FACING, a.apart.split(","))]
    with ProcessPoolExecutor(a.workers) as ex:
        for (r, what, f, s, _), ok, found, why in ex.map(job, jobs):
            print(f"{r:14s} {'pick' if what == 'pick' else f'drawer {what} {f}':16s} {100 * s:.0f} cm apart: "
                  + (f"yes (way {found[0]}, toe-in {found[1]} deg, try {found[2]})" if ok else "no") + f"   {why}", flush=True)


if __name__ == "__main__":
    main()
