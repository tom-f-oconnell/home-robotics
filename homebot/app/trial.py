"""Pauses a chore at random moments and checks what the plan asks: it stops within 0.5 simulated seconds, drops nothing, and the run still passes.

    python -m homebot.app.trial clear_floor --seed 0 --pauses 20
    python -m homebot.app.trial clear_floor --seed 0 --pauses 0        # the same run without any, to compare with
    python -m homebot.app.trial clear_floor --seed 0 --pauses 0 --nudge 1   # and with a push of a few micrometres at the start: how much luck is in a run?
    python -m homebot.app.trial clear_floor --seed 0 --aborts 20       # Abort instead, at 20 random moments of one run

For Abort the program is forked at each moment: the copy ends the chore there and is judged, while the run itself goes on. Judged from the simulator's
state: hands empty, nothing dropped, knocked over or spilled, the robot hasn't touched itself, and every thing really lies where the app says.

Nothing of the hub runs here, only the Link that it would talk to.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


class Pauser:
    """Stands in for a person with the phone."""

    def __init__(self, link, n, seed, first=5.0, span=400.0):
        self.link, rng = link, np.random.default_rng(seed)
        self.when = sorted(rng.uniform(first, span, n).tolist())
        self.long = rng.uniform(1.0, 4.0, n).tolist()
        self.out, self.now, self._next = [], None, 0.0
        link.send = self.hear

    def hear(self, msg):
        if "ack" in msg and not msg["ok"]:
            self.out[-1]["refused"] = msg["why"]
            self.link.pause = False  # go on with the trial all the same

    def __call__(self, m, d):
        """After every step of the simulation."""
        t = float(d.time)
        if self.now is None:
            if self.when and t >= self.when[0]:
                self.link.tell({"do": "pause", "id": 1})
                self.now = {"at": round(self.when.pop(0), 2), "t0": t, "step": self.link.task_step, "held": self.link.held(self.link.ctrl), "stopped_s": None, "peak": 0.0}
                self.out.append(self.now)
            return
        w = self.link
        v = float(np.hypot(*d.qvel[self.wheels[:2]]) + 0.45 * abs(d.qvel[self.wheels[2]]))
        arm = float(np.abs(d.qvel[self.arms]).max())
        if v > 0.01 or arm > 0.05:
            self.now["stopped_s"] = None
        elif self.now["stopped_s"] is None:
            self.now["stopped_s"] = round(t - self.now["t0"], 3)
        if t - self.now["t0"] > 0.5 + self.long[0]:
            self.now["held_after"] = w.held(w.ctrl)
            self.long.pop(0)
            w.tell({"do": "resume", "id": 2})
            self.now = None


class Aborter:
    """Forks a copy of the run at each moment and has the chore aborted there."""

    def __init__(self, link, n, seed, out, first=3.0, span=400.0, side_by_side=None):
        self.link, self.out = link, Path(out)
        self.when = sorted(np.random.default_rng(seed + 7).uniform(first, span, n).tolist())
        self.room = side_by_side or max(1, (os.cpu_count() or 2) - 1)
        self.children, self.child, self.ctx, self.env = set(), False, None, None
        self.out.mkdir(parents=True, exist_ok=True)

    def __call__(self, m, d):
        if self.child or not self.when or d.time < self.when[0]:
            return
        t = self.when.pop(0)
        while len(self.children) >= self.room:
            self.children.discard(os.wait()[0])
        pid = os.fork()
        if pid:
            self.children.add(pid)
            if not self.when:
                while self.children:
                    self.children.discard(os.wait()[0])
                os._exit(0)  # nothing more to learn from the rest of the run
            return
        self.child, self.t, self.step, self.held = True, t, self.link.task_step, {}  # first of all, so that a copy that fails says so
        self.before = self._world()
        self.step, self.held = self.link.task_step, self.link.held(self.link.ctrl)
        from ..put_down import held_now

        self.carried = set(held_now(self.ctx))
        self.touched, self.riding = dict(self.ctx.robot.self_contact), self._riding()
        self.wet = self._spilled()
        self.link.tell({"do": "abort", "id": 1})

    def _world(self):
        m, d = self.env.model, self.env.data
        out = {}
        truth = self.ctx.truth or self.ctx.world
        for i in truth.loose_objects() or [i for i in self.ctx.tools.items if truth.bodies(i)]:
            b = m.body(truth.bodies(i)[0]).id if truth.bodies(i) else None
            if b is not None and m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == 0:
                out[i] = d.xpos[b].copy(), float(d.xmat[b][8]), d.xmat[b].reshape(3, 3).copy(), int(m.body_rootid[b])
        return out

    def _riding(self):
        """The loose things that lie on what the hands held, like a print on its sheet."""
        m, d, held = self.env.model, self.env.data, self.carried
        pairs = m.body_rootid[m.geom_bodyid[d.contact.geom[:d.ncon]]]
        return {int(b) for p in pairs for a, b in (p, p[::-1]) if int(a) in held and int(b) not in held}

    def _on_a_top(self, root):
        from ..put_down import Held, tops

        P = Held(self.ctx, root, ()).points()
        return any(abs(P[:, 2].min() - c[2]) < 0.03 and (np.abs(P.mean(0)[:2] - c[:2]) < np.hypot(*half)).all() for _, c, half, _ in tops(self.ctx))

    def _in_something(self, p, root):
        """Whether it lies inside a bin, a cup or a bowl now."""
        m, d = self.env.model, self.env.data
        for i, t in self.ctx.tools.items.items():
            o, names = t.get("opening"), (self.ctx.truth or self.ctx.world).bodies(i) if t.get("sim_body") else ()
            if o is None or not names or "center" not in o:
                continue
            b = m.body(names[0]).id
            q = d.xmat[b].reshape(3, 3).T @ (p - d.xpos[b]) - np.asarray(o["center"], float)
            if int(m.body_rootid[b]) != root and (np.abs(q[:2]) < np.asarray(o["half_size"][:2], float) + 0.005).all() and q[2] < 0.01:
                return True
        return False

    def _spilled(self):
        """What the scene counts as spilled, if it counts anything."""
        for p in getattr(self.env, "props", {}).values():
            for name in ("spilled", "spilled_ml", "spilt", "spilt_g"):
                v = getattr(p, name, None)
                if v is not None and not callable(v):
                    return float(np.sum(v))
        return 0.0

    def judge(self, told):
        """In the copy, once the hands should be empty."""
        from ..put_down import Held, held_now, said, tops

        ctx, t_end = self.ctx, float(self.env.data.time)
        ctx.robot.wait(1.0)
        bad, now, slid = [], self._world(), []
        if held_now(ctx):
            bad.append("still holds something")
        mine = {h["item"]: h for h in told}
        for h in told:
            if h["how"] in ("dropped", "taken or dropped") or str(h["where"]).startswith("fell "):
                bad.append(f"dropped the {h['thing']}")
        for i, (p0, up0, R0, root) in self.before.items():
            p, up, R, _ = now[i]
            tool = ctx.tools.items.get(i, {})  # crumbs and kibbles aren't in the list of things
            name = tool.get("name", i)
            turned = float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1))))
            tipped = abs(up0) > 0.9 and abs(up) < 0.8
            if i in mine:
                where = mine[i]["where"]
                top = next((q for q in tops(ctx) if q[0] == where), None)
                P = ctx.truth.surface_points(i) if ctx.truth is not None else Held(ctx, root, ()).points()
                if top is not None and not (abs(P[:, 2].min() - top[1][2]) < 0.03 and (np.abs(P.mean(0)[:2] - top[1][:2]) < np.hypot(*top[2])).all()):
                    bad.append(f"the {name} isn't on the {where}: lowest {P[:, 2].min():.3f} of {top[1][2]:.3f}, middle {np.round(P.mean(0)[:2] - top[1][:2], 2).tolist()} of {np.round(top[2], 2).tolist()}")
                if where == "the floor" and P[:, 2].min() > 0.03:
                    bad.append(f"the {name} isn't on the floor")
                if tipped and tool.get("opening") is not None:
                    bad.append(f"the {name} fell over")
            elif root in self.carried:  # the chore put it where it belongs first (control.finish_first)
                if Held(ctx, root, ()).points()[:, 2].min() < 0.03:
                    bad.append(f"the {name} is on the floor")
            elif self._in_something(p, root):  # a print in the bin, food in its cup: wherever that has gone
                continue
            elif root in self.riding and (root in self._riding() or self._on_a_top(root)):  # a print that is still on its sheet, or slid off it onto the table
                slid += [] if root in self._riding() else [f"the {name}"]
            elif p[2] < p0[2] - 0.05 or (tipped and p0[2] > 0.3):
                bad.append(f"knocked down the {name}, now at {np.round(p, 2).tolist()}")
        new = [k for k, v in ctx.robot.self_contact.items() if k not in self.touched or v["last_s"] > self.t and v != self.touched[k]]
        new = [k for k in new if ctx.robot.self_contact[k]["last_s"] > self.t]
        if new:
            bad.append(f"touched itself: {new}")
        if self._spilled() > self.wet + 1e-6:
            bad.append("spilled")
        row = {"at": round(self.t, 1), "step": self.step, "held": self.held, "said": said(told), "told": told, "took_s": round(t_end - self.t, 1), "bad": bad, "slid_off": slid}
        (self.out / f"abort_{self.t:07.2f}.json").write_text(json.dumps(row, indent=1))
        os._exit(0)


def aborts(a):
    from .. import control, put_down, tasks
    from ..scenes import SCENES

    link = control.use(control.Link(real_time=False, chore=a.task))
    p = Aborter(link, a.aborts, a.seed, a.out, span=a.span)
    scene = SCENES[tasks.load_task(a.task)["scene"]]
    setup, end = scene.setup, put_down.end_early

    def and_abort(*k):
        p.ctx, p.env, rec = setup(*k)
        p.env.hooks.append(p)
        return p.ctx, p.env, rec

    def judged(ctx, *k, **kw):
        try:
            p.judge(end(ctx, *k, **kw))
        except BaseException as e:  # noqa: BLE001  (a copy that fails has to say so, and must not run on)
            import traceback

            (p.out / f"abort_{p.t:07.2f}.json").write_text(json.dumps({"at": p.t, "step": p.step, "held": p.held, "bad": [f"{type(e).__name__}: {e}"], "trace": traceback.format_exc()}, indent=1))
            os._exit(1)

    scene.setup, put_down.end_early = and_abort, judged
    try:
        tasks.run_task(a.task, seed=a.seed, run_dir=a.out, record=False)
    finally:
        if p.child:
            import traceback

            (p.out / f"abort_{p.t:07.2f}.json").write_text(json.dumps({"at": p.t, "step": p.step, "held": p.held, "bad": ["the chore didn't end"], "trace": traceback.format_exc()}, indent=1))
            os._exit(1)
        while p.children:
            p.children.discard(os.wait()[0])


def tally(folder):
    rows = [json.loads(f.read_text()) for f in sorted(Path(folder).glob("abort_*.json"))]
    good = [r for r in rows if not r["bad"]]
    print(f"{len(good)} of {len(rows)} aborts went well; {sum(bool(r['held']) for r in rows)} with something in the hand")
    for r in rows:
        print(f"  {r['at']:7.1f} s  {str(r['step'])[:44]:44}  {', '.join(r['held'].values())[:20]:20}  {r.get('took_s', '-'):>6} s  {r.get('said', '')[:60]:60}  {'; '.join(r['bad'])}{' slid off: ' + ', '.join(r['slid_off']) if r.get('slid_off') else ''}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pauses", type=int, default=20)
    ap.add_argument("--nudge", type=int, default=0, help="a number for a different tiny push at the start")
    ap.add_argument("--span", type=float, default=400.0, help="s (simulated) over which the pauses are spread")
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--aborts", type=int, default=0)
    ap.add_argument("--tally", action="store_true", help="only print what the --aborts in --out came to")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.tally:
        return tally(a.out)
    os.environ["HOMEBOT_ROBOT"] = a.robot
    os.environ.setdefault("HOMEBOT_VIDEO", "0")
    from .. import control, skills, tasks
    from ..scenes import SCENES

    if a.candidates:
        skills.load_candidates()
    if a.aborts:
        pid = os.fork()  # the run ends with its last copy
        if not pid:
            aborts(a)
            os._exit(0)
        os.waitpid(pid, 0)
        return tally(a.out)
    link = control.use(control.Link(real_time=False, chore=a.task)) if a.pauses else None
    p = Pauser(link, a.pauses, a.seed, span=a.span) if link else None
    scene = SCENES[tasks.load_task(a.task)["scene"]]
    setup = scene.setup

    def and_pauses(*k):
        ctx, env, rec = setup(*k)
        if p:
            m = env.model
            p.wheels = [int(m.joint(j).dofadr[0]) for j in ("base_x", "base_y", "base_yaw")]
            p.arms = np.r_[ctx.robot.ctrl.dadr["r"], ctx.robot.ctrl.dadr["l"]]
            env.hooks.append(p)
        if a.nudge:
            env.data.qvel[:] += np.random.default_rng(a.nudge).normal(0, 1e-5, env.model.nv)
        return ctx, env, rec

    scene.setup = and_pauses
    t0 = time.time()
    r = tasks.run_task(a.task, seed=a.seed, run_dir=a.out)
    row = {"task": a.task, "seed": a.seed, "success": r["success"], "checks": {c["name"]: c["passed"] for c in r["final_checks"]}, "sim_s": r["sim_time_s"],
           "wall_s": round(time.time() - t0), "pauses": p.out if p else []}
    done = [q for q in row["pauses"] if "held_after" in q]
    row["slowest_stop_s"] = max((q["stopped_s"] if q["stopped_s"] is not None else 9.9 for q in done), default=None)
    row["dropped"] = [q for q in done if q["held"] and q["held_after"] != q["held"]]
    Path(r["run_dir"], "pauses.json").write_text(json.dumps(row, indent=1))
    print(json.dumps({k: v for k, v in row.items() if k != "pauses"}))


if __name__ == "__main__":
    main()
