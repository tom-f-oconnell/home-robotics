"""The robot driving round a simulated house: wheels that slip, and the head camera with its faults (robot/vision/camera.py).

It is moved along its path, without the physics of driving: what counts here is what it sees, how wrong its wheels are and
whether its outline touches anything. Against furniture it stops, and feels it. Loose things on the floor it runs over;
that is counted in `ran_over`. `true` is for scoring only.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

ROBOT = Path(__file__).resolve().parents[2] / "robot"
sys.path[:0] = [p for p in (str(ROBOT), str(ROBOT / "aharobot"), str(ROBOT / "mapping")) if p not in sys.path]
import variants  # noqa: E402
from house import _box_of  # noqa: E402
from belief import Wheels  # noqa: E402
from slam import compose, inverse  # noqa: E402
from vision.camera import OAKD, Camera, CameraPair  # noqa: E402

# Arms folded up over the base, inside its outline, for driving round a home. Found by a random search.
FOLDED = {
    "scara": dict(r1=0.5, r2=-1.57, r3=1.46, r4=-2.66, r5=0.74, r6=1.17, l1=0.5, l2=1.57, l3=-1.54, l4=1.23, l5=-1.1, l6=0.42),
    "pitch": dict(r1=0.5, r2=0.0, r3=-1.61, r4=-2.02, r5=1.2, r6=-1.54, l1=0.25, l2=0.0, l3=-1.62, l4=-2.6, l5=-0.57, l6=2.36),
}


class SimBase:
    def __init__(self, house, start, seed=0, wheels: Wheels | None = None, picture=(720, 960)):
        self.h, self.m, self.d = house, house.m, house.d
        m, d = self.m, self.d
        self.w, self.rng = wheels or Wheels(), np.random.default_rng(4100 + seed)
        self.scale = 1 + self.w.scale * self.rng.standard_normal()
        self.tscale = 1 + self.w.turn * self.rng.standard_normal()
        self.true = np.array(start, float)
        self.odom = np.zeros(3)
        for k, v in FOLDED[variants.ROBOTS[house.robot].arms].items():
            d.qpos[m.joint(f"joint_{k}").qposadr[0]] = v
        self.adr = [int(m.joint(j).qposadr[0]) for j in ("base_x", "base_y", "base_yaw")]
        self.head = [int(m.joint(j).qposadr[0]) for j in ("joint_head_pan", "joint_head_tilt")]
        low = variants._base_points(m)
        low = low[low[:, 2] < 0.35]
        self.body = (float(low[:, 0].min()), float(low[:, 0].max()), float(np.abs(low[:, 1]).max()))
        oak = os.environ.get("HOMEBOT_HEAD") == "oakd"
        self.cam = Camera(m, "head_cam", size=picture, pair=OAKD if oak else CameraPair(), seed=seed)
        self.cid = m.camera("head_cam").id
        root = m.body("base_link").id
        self.own = np.array([m.body_rootid[b] == root for b in m.geom_bodyid])
        self.junk = {m.body(t.body).id: t.name for t in house.things if t.kind == "junk"}
        self.ran_over, self.touched = set(), []
        self.pictures, self.seed, self.moved = 0, seed, []
        self.keep = None  # a folder for the jobs of set_aside
        self._place(self.true)

    def _place(self, p):
        self.d.qpos[self.adr] = p
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)

    def _hit(self, p):
        """The furniture the robot would be in at p; loose things it covers are noted."""
        self._place(p)
        mujoco.mj_collision(self.m, self.d)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            a, b = int(c.geom1), int(c.geom2)
            if self.own[a] == self.own[b] or c.dist > 0:
                continue
            o = b if self.own[a] else a
            if self.m.geom_type[o] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            body = int(self.m.geom_bodyid[o])
            at = compose(inverse(p), (*self.d.contact[i].pos[:2], 0))
            if body in self.junk:
                self.ran_over.add(self.junk[body])
                continue
            return self.m.body(body).name, self._strip(at)
        return None

    def _strip(self, at):
        """Which part of its bumper feels it, as on a robot vacuum: (front 1 or back -1, left 1, middle 0 or right -1)."""
        x0, x1, w = self.body
        return 1 if at[0] > (x0 + x1) / 2 else -1, int(np.sign(at[1])) if abs(at[1]) > w / 3 else 0

    def _move(self, want, n):
        """want: the whole motion as a pose seen from here, as the wheels measure it."""
        w, r = self.w, self.rng
        s, a = want[0], want[2]
        real = np.array([s * self.scale + w.slip * math.sqrt(abs(s)) * r.standard_normal(), 0.0,
                         a * self.tscale + (w.slip_turn * math.sqrt(abs(s)) + w.pivot * math.sqrt(abs(a))) * r.standard_normal()])
        t0, o0 = self.true.copy(), self.odom.copy()
        for k in range(1, n + 1):
            q = compose(t0, _part(real, k / n))
            hit = self._hit(q)
            if hit:
                self._place(self.true)
                self.touched.append(hit[0])
                return hit[1]
            self.true, self.odom = q, compose(o0, _part(np.array(want, float), k / n))
        return None

    def turn(self, a):
        return self._move((0, 0, a), max(1, math.ceil(abs(a) / 0.05)))

    def ahead(self, s):
        return self._move((s, 0, 0), max(1, math.ceil(abs(s) / 0.03)))

    def set_aside(self, at, floor, good=()):
        """Picks up the loose thing at `at` and puts it down somewhere on `floor` (cells), all seen from the robot: with physics, in set_aside.py, as a program of its
        own for the memory it takes. What the robot takes for a loose thing may be none; the simulator knows."""
        import set_aside as sa

        house = lambda p: compose(self.true, (*p, 0))[:2]  # noqa: E731
        at = house(at)
        b = self._loose_at(at)
        if b is None:
            return dict(moved=False, why="nothing loose there")
        self._place(self.true)
        job = sa.job_for(self.h, b, self.true, [house(p) for p in floor], at, self.seed, [house(p) for p in good])
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(self.keep or tmp) / f"aside_{len(self.moved)}.pkl"
            f.write_bytes(pickle.dumps(job))
            r = subprocess.run([sys.executable, str(Path(sa.__file__)), str(f)], capture_output=True, text=True)
            if r.returncode:
                return dict(moved=False, why="the simulation failed: " + r.stderr.strip()[-200:])
            got = json.loads(f.with_suffix(".json").read_text())
        name = self.m.body(b).name
        self.moved.append({"thing": name, **{k: got.get(k) for k in ("picked", "put", "why", "moved_m", "kg", "simulated_s", "took_s", "touched_itself")}})
        to = self._carried(b, job["pieces"], got)
        # its wheels have measured the way it went while it did this, no better than on any other way
        rel = compose(inverse(self.true), got["base"])
        w, r = self.w, self.rng
        self.odom = compose(self.odom, (*(rel[:2] + 0.02 * r.standard_normal(2)), rel[2] + w.turn * r.standard_normal() * 2))
        was, self.true = self.true.copy(), np.array(got["base"], float)
        self._place(self.true)
        back = np.array([compose(inverse(was), (*q, 0))[:2] for q in (to[0], *to[2])])
        return dict(moved=bool(got.get("put")), to=back[0].tolist(), outline=back[1:], size=to[1], why=got.get("why"), thing=name)

    def _loose_at(self, at):
        """The thing that somebody could pick up within a hand's width of a place: low, small and not fixed."""
        best = None
        for b, c, h in self.loose():
            e = float(np.hypot(*np.maximum(np.abs(c[:2] - at) - h[:2], 0)))
            if e < 0.15 and (best is None or e < best[0]):
                best = e, b
        return best and best[1]

    def loose(self):
        """(body, middle, half size) of everything low and small that lies on the floor and that somebody could pick up."""
        for b in range(1, self.m.nbody):
            if self.m.body_parentid[b] or self.m.body(b).name.startswith(("wall", "door", "window", "room", "base_link")):
                continue
            c, h = _box_of(self.m, self.d, b)
            if c[2] - h[2] < 0.05 and 0.004 < 2 * h[2] < 0.45 and 2 * max(h[:2]) < 1.1:
                yield b, c, h

    def _carried(self, b, pieces, got):
        """Put the thing where it ended up, in the house and in its true floor plan. Returns its middle and its size there."""
        R, a, to = (np.array(got[k], float) for k in ("turn", "from", "to"))
        pts = np.vstack([p for p, *_ in pieces])
        new = (pts - a) @ R.T + to
        q, q0 = np.zeros(4), np.zeros(4)
        self.m.body_pos[b] = R @ (self.d.xpos[b] - a) + to
        mujoco.mju_mat2Quat(q, R.ravel())
        mujoco.mju_mulQuat(q0, q, self.d.xquat[b].copy())
        self.m.body_quat[b] = q0
        t = self.h.truth
        for p, lay in ((pts, False), (new, True)):
            lo, hi = t.cell(p.min(0)), t.cell(p.max(0))
            H = t.height[lo[1]: hi[1] + 1, lo[0]: hi[0] + 1]
            if lay:
                i = np.unique(t.cell(p), axis=0) - lo
                H[i[:, 1], i[:, 0]] = np.maximum(H[i[:, 1], i[:, 0]], float(p[:, 2].max()))
            else:
                H[H < p[:, 2].max() + 0.05] = 0
        for x in self.h.things:
            if x.body == self.m.body(b).name:
                x.pos, x.half = (new.min(0) + new.max(0)) / 2, (new.max(0) - new.min(0)) / 2
        mid = (new.min(0) + new.max(0)) / 2
        self.moved[-1] |= {"pos": self.m.body_pos[b].tolist(), "quat": q0.tolist(), "mid": mid.tolist()}
        return mid[:2], float(np.hypot(*(new.max(0) - new.min(0))[:2])), np.unique(np.round(new[:, :2] / 0.05), axis=0) * 0.05

    def look(self, pan=0.0, tilt=0.0):
        self.d.qpos[self.head] = np.clip(pan, -1.57, 1.57), tilt
        self._place(self.true)
        fr = self.cam.see(self.d)
        self.pictures += 1
        c, s = math.cos(self.true[2]), math.sin(self.true[2])
        Z = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        return fr.rgb, fr.depth, fr.f, (Z @ (fr.pos - [*self.true[:2], 0]), Z @ fr.R)

    def close(self):
        self.cam.close()


def _part(q, t):
    return np.array([q[0] * t, q[1] * t, q[2] * t])


def free_start(house, body, rng, room=None, clear=0.75, tries=4000):
    """A place where somebody could put the robot down: nothing within `clear` of the point it turns about."""
    tr = house.truth
    iy, ix = np.nonzero(tr.height < 0.004)
    gy, gx = np.mgrid[0: tr.height.shape[0], 0: tr.height.shape[1]] * 0.05
    bad = tr.height >= 0.004
    for k in rng.permutation(len(iy))[:tries]:
        x, y = tr.x0 + (ix[k] + 0.5) * 0.05, tr.y0 + (iy[k] + 0.5) * 0.05
        if room and tr.room_of(x, y) != room:
            continue
        if not bad[np.hypot(gx + 0.025 + tr.x0 - x, gy + 0.025 + tr.y0 - y) < clear].any():
            return np.array([x, y, rng.uniform(-math.pi, math.pi)])
    raise RuntimeError("no room to put the robot down")


__all__ = ["SimBase", "free_start", "inverse"]
