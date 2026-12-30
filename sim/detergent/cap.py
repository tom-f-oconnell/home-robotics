"""The other way: the full cap goes into the drum with the clothes. Afterwards the robot takes it out and puts it back.

    MUJOCO_GL=egl python sim/detergent/cap.py --drops 6              # find-and-return, both designs, front and top loader
    python sim/detergent/cap.py --put                                # the full cap into the front loader's drum

After the wash the clothes come out first; the cap is then somewhere on the floor of the empty drum (dropped there at
random, see `drop`). A cap that leaves with the clothes is not covered. The cap's position comes from the simulator, the
door is open, and the drum's sizes are estimates.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from dose import CUP_Y, GRIP, S, WASHER_X, Fail, Run, X, Y, Z, front, g, grip_R  # noqa: F401


class Cap(Run):
    def drop(self, seed):
        """The empty cap, tumbled in the empty drum."""
        rng = np.random.default_rng(seed)
        m, d = self.m, self.d
        for b in self.balls:  # washed away
            a = m.jnt_qposadr[m.body(b).jntadr[0]]
            d.qpos[a:a + 3] = [3 + 0.03 * (b % 7), 3 + 0.03 * (b // 7), 0.01]
        a = m.jnt_qposadr[m.body(self.cup).jntadr[0]]
        lo = 0.17 if self.a["washer"] == "drum" else 0.14
        d.qpos[a:a + 3] = [WASHER_X + rng.uniform(-0.12, 0.12), rng.uniform(lo, 0.50 if self.a["washer"] == "drum" else 0.40), 0.55]
        q = rng.normal(size=4)
        d.qpos[a + 3:a + 7] = q / np.linalg.norm(q)
        mujoco.mj_forward(m, d)
        self.c.run(3.0)
        p, R = self.cup_pose()
        self.res |= dict(depth_cm=round(100 * p[1]), side_cm=round(100 * (p[0] - WASHER_X)), lies="upright" if R[2, 2] > 0.9 else "upside down" if R[2, 2] < -0.9 else "on its side")

    def take_options(self):
        p, R = self.cup_pose()
        a = R[:, 2]
        mid = p + a * 0.035
        opts = []
        if abs(a[2]) > 0.7:  # standing, either way up: sideways or sloping, across it
            for yaw in np.arange(0.2, np.pi, 0.45):
                for lean in (0.3, 0.6, 0.9, 1.2, 1.57):
                    for flip in (False, True):
                        opts.append((mid, grip_R(yaw, lean, flip)))
        else:
            h = np.array([a[0], a[1], 0]) / np.hypot(*a[:2])
            for u in (h, -h):  # across it: the hand along the cap's axis, sloping down to straight down
                for lean in (0.5, 0.8, 1.1, 1.57):
                    if u[1] < -0.3 and lean < 1.5:
                        continue
                    for flip in (False, True):
                        opts.append((mid, grip_R(np.arctan2(u[1], u[0]), lean, flip)))
        out = []
        for q, R in opts:
            back = q - 0.10 * R[:, 2] if self.a["washer"] == "drum" else q + 0.1 * Z
            out.append([(back, R), (q - 0.0 * Z, R)])
        return out

    def in_and_out(self, options, tries, close):
        """Through the door to the cap and out again, without touching the machine: a road map from outside to the cap."""
        c = self.c
        why = Fail("no way in")
        for seed in range(5):
            try:
                plan, k = self.stand(S, options, tries=tries, seed=seed)
                x, y, w = plan.base
                if not self.can(options[k], plan.qs[0], plan.base):
                    raise Fail("arm can't go the last 10 cm")
            except Fail as e:
                why = e
                continue
            start = self.d.qpos.copy(), self.d.ctrl.copy()
            self.go_to((x, y, w))  # the arm is home, beside the machine's front
            try:
                self._level([plan.qs[0]], 500, None, seed)
                return plan, k
            except Fail as e:
                why = e
                self.d.qpos[:], self.d.ctrl[:] = start
                self.d.qvel[:] = 0
                mujoco.mj_forward(self.m, self.d)
        raise why

    def find(self, seed):
        c = self.c
        self.c.run(0.3)
        self.drop(seed)
        c.move_joints("l", np.r_[self.m.jnt_range[c.jids["l"][0], 1] * 0.8, self.d.qpos[c.qadr["l"]][1:]], 1.5)
        opts = self.take_options()
        g.set_gripper(c, S, 0.045, 0.3)
        plan, k = self.in_and_out(opts, 1500, True)
        way = self.way
        self.follow(S, opts[k])
        c.set(g.GRIPPER[S], 0.0)
        c.run(0.8)
        if not g.holding(self.m, self.d, S, "cup"):
            raise Fail("no grip on the cap")
        self.follow(S, [opts[k][0]])
        self.play(way[::-1])
        self.back_off()
        if not g.holding(self.m, self.d, S, "cup"):
            raise Fail("lost the cap on the way out")
        self.res["taken_out"] = True
        # upright on the shelf beside the jug, then from the side, and under the tap
        at = np.array([-0.36, CUP_Y, self.a["tap_h"] + 0.003])
        for over in (False, True):  # upside down if it must, then it's turned over in the hand's next grip
            o = []
            for s in np.arange(0, 2 * np.pi, np.pi / 12):
                t = self.hand_for(at + 0.07 * Z * over, g.rot_about(Z, s) @ np.diag([1, -1, -1] if over else [1, 1, 1]))
                o.append([(t[0] + 0.08 * Z, t[1]), t])
            try:
                plan, k = self.stand(S, o, tries=2500)
                break
            except Fail:
                if over:
                    raise
        self.res["set_down"] = "upside down" if over else "upright"
        self.level([plan.qs[0]], tilt=None)
        self.go_to(plan.base)
        self.follow(S, o[k])
        g.set_gripper(c, S, 0.045, 0.6)
        self.let_go()
        self.back_off()
        if abs(self.cup_pose()[1][2, 2]) < 0.99:
            raise Fail("cap not standing on the shelf")
        self.side_grip()
        self.put_back()

    def side_grip(self):
        p, R = self.cup_pose()
        at = p + GRIP * R[:, 2]
        o = []
        for lean in (0.0, 0.3):
            for yaw in np.pi / 2 + np.array([0, 0.4, -0.4, 0.8, -0.8]):
                for flip in (False, True):
                    R = grip_R(yaw, lean, flip)
                    o.append([(at - 0.12 * R[:, 2], R), (at, R)])
        self.grasp(o, "beside the jug")
        p, R = g.tcp_pose(self.m, self.d, S)
        self.follow(S, [(p + 0.01 * Z, R), (p + [0, -0.12, 0.01], R)])
        self.back_off()

    def put(self):
        """The full cap from the shelf into the drum, upright, 20 cm in, on clothes that reach 15 cm up."""
        self.c.run(0.8)
        self.watch = True
        self.side_grip()
        p = np.array([WASHER_X, 0.22, 0.485])
        o = []
        for s in np.arange(0, 2 * np.pi, np.pi / 12):
            t = self.hand_for(p, g.rot_about(Z, s))
            o.append([(t[0] + [0, -0.30, 0.04], t[1]), (t[0] + 0.04 * Z, t[1]), t])
        why = None
        for seed in range(10):
            try:
                plan, k = self.stand(S, o, tries=1500, seed=seed)
                if not self.can(o[k], plan.qs[0], plan.base):
                    raise Fail("arm can't follow into the drum")
                self._level([plan.qs[0]], 350, 7.0, seed)
                break
            except Fail as e:
                why = e
        else:
            raise why
        self.go_to(plan.base)
        self.follow(S, o[k])
        g.set_gripper(self.c, S, 0.045, 0.6)
        self.res |= dict(in_cup=self.in_cup(), liquid_tilt_deg=round(self.eff))
        self.follow(S, [(o[k][1][0], o[k][1][1])])
        self.follow(S, [o[k][0]])
        self.back_off()
        q, R = self.cup_pose()
        self.res |= dict(stands=bool(R[2, 2] > 0.98), off_mm=round(1000 * float(np.linalg.norm((q - p)[:2]))))


def job(j):
    a, seed, put = j
    r = Cap(a)
    if put:
        i = r.m.geom("clothes").id if "clothes" in [r.m.geom(k).name for k in range(r.m.ngeom)] else None
        assert i is not None
    try:
        r.put() if put else r.find(seed)
        r.res["ok"] = True
    except Fail as e:
        r.res |= dict(ok=False, why=str(e)[:300])
    r.res["seconds"] = round(r.d.time)
    return {"robot": a["robot"], "washer": a["washer"], "seed": seed} | r.res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost_tray,pitch_onepost_tray")
    ap.add_argument("--washer", default="drum,top")
    ap.add_argument("--drops", type=int, default=6)
    ap.add_argument("--put", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.put:
        jobs = [(dict(robot=r, washer="drum", tap_h=1.0, holder=False, clothes=True), 0, True) for r in a.robot.split(",")]
    else:
        jobs = [(dict(robot=r, washer=w, tap_h=1.0, holder=False), s, False) for w in a.washer.split(",") for s in range(a.drops) for r in a.robot.split(",")]
    res = []
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(job, jobs):
            res.append(r)
            print(json.dumps(r, default=float), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
