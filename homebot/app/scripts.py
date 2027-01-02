"""The chores that are programs of their own (sim/CHORE), started from the phone like the others: pause, abort, the map, the cameras and the way home.

    python -m homebot.app.scripts dishwasher --seed 0              # as the hub starts it
    python -m homebot.app.scripts dishwasher --aborts 12 --out D   # aborts at random moments, as in trial.py

A script drives its own Controller, and every step of it passes the Link (homebot/control.py). Once it moves, what is around it is put into the words that the
rest of the app knows: a robot, a world of loose things and a list of them. Nothing in the scripts is changed for that, and without this file they run as before.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .. import control, put_down
from ..core import Context
from ..safe_state import StopChore

REPO = Path(__file__).resolve().parents[2]


# While the hand holds something, an Abort lets the chore go on until it doesn't: a folded garment that is laid anywhere else slides off or comes undone
FIRST = {"clothes": "laying it into the drawer"}

# What the scenes call their things, and what a person would
WORDS = {"clothes": {"garment": "piece of clothing", "top": "dresser", "c": "stored clothes"}, "detergent": {"cup": "detergent cup"}}


class Loose:
    """The loose things of a scene, as the simulator has them. Names come from the scene's own."""

    def __init__(self, m, d, far=3.5):
        import mujoco

        self.m, self.d = m, d
        base = d.body("base_link").xpos
        self.names = {m.body(b).name: " ".join(w for w in m.body(b).name.rstrip("0123456789").split("_") if w and not w.isdigit()) for b in range(1, m.nbody)
                      if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE and np.hypot(*(d.xpos[b] - base)[:2]) < far
                      and not m.body(b).name.startswith("ball")}
        self._points = {}

    def loose_objects(self):
        return list(self.names)

    def bodies(self, i):
        return [i] if i in self.names else []

    def body(self, i):
        return i

    def pose(self, i):
        b = self.d.body(i)
        return b.xpos.copy(), b.xmat.reshape(3, 3).copy()

    def surface_points(self, i):
        from ..simple_env import _geom_points

        if i not in self._points:
            root, rng = self.m.body(i).id, np.random.default_rng(0)
            self._points[i] = [(k, _geom_points(self.m, k, 60, rng)) for k in range(self.m.ngeom) if self.m.body_rootid[self.m.geom_bodyid[k]] == root and self.m.geom_type[k]]
        return np.vstack([q @ self.d.geom_xmat[k].reshape(3, 3).T + self.d.geom_xpos[k] for k, q in self._points[i] if len(q)])


def context(ctrl, chore) -> tuple:
    """(ctx, env) for a script that is under way."""
    from .. import skills
    from ..robot import AhaRobotSim

    skills.load_candidates()
    m, d = ctrl.m, ctrl.d
    was = d.ctrl.copy()
    r = AhaRobotSim(m, d)
    d.ctrl[:] = was  # a new Controller holds still where it is, and the script is in the middle of something
    w, words = Loose(m, d), WORDS.get(chore, {})
    items = {i: {"id": i, "name": words.get(i) or words.get(n, n), "sim_body": i} for i, n in w.names.items()}
    ctx = Context(r, w, SimpleNamespace(items=items, get=items.__getitem__), truth=w)
    ctx.memory["top_names"] = words
    return ctx, SimpleNamespace(model=m, data=d, hooks=[], props={})


# ---------------------------------------------------------------------------------------------- the chores
def says(holder, name, words):
    """While holder.name runs, the phone shows these words."""
    f = getattr(holder, name)

    @functools.wraps(f)
    def g(*a, **k):
        control.say(words(*a) if callable(words) else words)
        return f(*a, **k)

    setattr(holder, name, g)


def dishwasher(seed):
    sys.path.insert(0, str(REPO / "sim" / "dishwasher_cycle"))
    import cycle
    import run_cycle

    says(cycle.Cycle, "step", lambda self, name, *a: name.capitalize())
    r = run_cycle.run("tall_onepost", seed, on_step=lambda m, d: None, say=lambda s: print(s, flush=True))
    return bool(r["ok"]), r


def load_dishes(seed):
    sys.path.insert(0, str(REPO / "sim" / "dishwasher_loading" / "scripts"))
    import full_load as fl

    fl.scene.use_dishwasher("real")
    says(fl.al, "load_item", lambda ctrl, env, it, *a: f"Loading the {it.type.replace('_', ' ')}")
    r, _ = fl.run("tall_onepost", "flat_pads", seed, True, on_step=lambda m, d: None, log=lambda s: print(s, flush=True), stand="bowl_white")
    return r["loaded"][0] == r["loaded"][1] and not r["racks_not_in"], r


def detergent(seed):
    sys.path.insert(0, str(REPO / "sim" / "detergent"))
    import dose

    for name, words in (("press", "Filling the cup"), ("take_from_tap", "Taking the cup"), ("pour", "Pouring it into the washer"), ("put_back", "Putting the cup back")):
        says(dose.Run, name, words)
    r = dose.Run(dict(robot="tall_onepost_tray", washer=("front", "top")[seed % 2], tap_h=1.0, holder=False, eyes=False, seed=seed), lambda m, d, n: None)
    take = r.take_from_tap
    full = contextlib.ExitStack()

    def take_from_tap(*a):
        r.take_from_tap = take  # it may call itself again
        full.enter_context(control.finish_first("pouring the detergent into the washer"))  # from here on the cup has one good place to go
        return take(*a)

    r.take_from_tap = take_from_tap
    try:
        r.go()
    except dose.Fail as why:
        return False, {**r.res, "why": str(why)}
    finally:
        full.close()
    return True, r.res


def clothes(seed):
    sys.path.insert(0, str(REPO / "sim" / "clothes_storage"))
    import put_away as pa

    kind = ("tshirt", "sweater", "trousers")[seed % 3]
    for name, words in (("open_drawer", "Opening the drawer"), ("pick", f"Picking up the {kind}"), ("place", f"Laying the {kind} into the drawer"), ("close_drawer", "Shutting the drawer")):
        says(pa, name, words)
    tr = pa.run("tall_onepost", 128 + seed, kind, on_step=lambda m, d: None, arranged=True)
    return bool(tr.success), {"stage": tr.stage, "notes": tr.notes, **tr.result}


CHORES = {"dishwasher": dishwasher, "load_dishes": load_dishes, "detergent": detergent, "clothes": clothes}


# ---------------------------------------------------------------------------------------------- one run
class Run:
    def __init__(self, link, chore):
        self.link, self.chore = link, chore
        self.ctx = self.env = self.feed = self.ctrl = None
        self.held_at = -9.0
        self.ready = []  # called once it has begun
        step = link.step

        def real_only(ctrl, last=True):
            """A script also tries moves out in its head, on a copy of the scene. Those are none of the phone's business."""
            return ctrl._step(last) if ctrl.on_step is None else step(ctrl, last)

        link.step = real_only

    def watch(self, link, ctrl):
        """From the Link, a few times a second: the script's robot moves."""
        if self.chore in FIRST and link.phase is None and self.env is not None and ctrl.d is self.env.data:
            if link.held(ctrl):
                self.held_at = float(ctrl.d.time)
            link.finish = FIRST[self.chore] if ctrl.d.time - self.held_at < 2.0 else None  # fingers that slide out from under it touch it now and then
        if self.env is not None and ctrl.d is self.env.data:
            return
        self.ctx, self.env = context(ctrl, self.chore)
        self.ctrl = ctrl
        if link.home:
            from .feed import Feed

            self.feed = Feed(link, self.ctx, self.env, self.chore)
        if link.only_stand_by:  # no chore: to be driven by hand
            raise StopChore("stand by")
        for f in self.ready:
            f()

    def end(self, why):
        self.link.phase = "putting down"
        control.say("Putting down what it holds")
        r = self.ctx.robot
        r.ctrl.planner = None
        told = put_down.end_early(self.ctx, None, why, tell=lambda text: self.link.alert("alarm", text, "put down"))
        self.link.alert("needs you" if why == "battery" else "note", ("The battery is low. " if why == "battery" else "") + "Ended early. " + put_down.said(told), "put down")
        return told


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chore", choices=CHORES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--aborts", type=int, default=0)
    ap.add_argument("--span", type=float, default=300.0)
    a = ap.parse_args()
    if a.aborts:
        return aborts(a)
    link = control.from_environment(a.chore, seed=a.seed) or control.use(control.Link(real_time=False, chore=a.chore))
    run = Run(link, a.chore)
    link.watchers.append(run.watch)
    ended, ok, out = None, False, {}
    try:
        ok, out = CHORES[a.chore](a.seed)
        if not ok and (link.ending or run.ctx is not None and link.held(run.ctrl)):  # it gave up, perhaps with something in its hand. If it is all done, an Abort came too late
            raise StopChore(link.ending or "blocked")
    except StopChore as why:
        ended, link.phase = str(why), link.phase or "putting down"
        if ended != "stand by":
            out = {**out, "ended_early": run.end(ended)}
    print(json.dumps({"ok": ok, **out}, default=str)[:4000], flush=True)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "report.json").write_text(json.dumps({"chore": a.chore, "seed": a.seed, "success": ok, "ended": ended, **out}, default=str, indent=1))
    control.done(success=ok, ended=ended)
    if run.feed:
        run.feed.rest(ended is None)
    control.hang_up()


def aborts(a):
    """As trial.py does for the others: a copy of the run is ended at each moment, and judged."""
    import os
    import traceback

    from .trial import Aborter, tally

    link = control.use(control.Link(real_time=False, chore=a.chore))
    p, run = Aborter(link, a.aborts, a.seed, a.out, span=a.span), Run(link, a.chore)

    def watch(link, ctrl):
        if p.ctx is not None and ctrl.d is p.env.data:
            p(ctrl.m, ctrl.d)

    run.ready.append(lambda: (setattr(p, "ctx", run.ctx), setattr(p, "env", run.env)))
    link.watchers += [run.watch, watch]

    def failed(bad, trace=""):
        (p.out / f"abort_{p.t:07.2f}.json").write_text(json.dumps({"at": p.t, "step": p.step, "held": p.held, "bad": [bad], "trace": trace}, indent=1))
        os._exit(1)

    try:
        ok, out = CHORES[a.chore](a.seed)
    except BaseException as e:  # noqa: BLE001  (a copy must never run on as if it were the run itself)
        if not p.child:
            raise
        try:
            if not isinstance(e, StopChore):
                raise
            p.judge(run.end(str(e)))
        except BaseException as e:  # noqa: BLE001
            failed(f"{type(e).__name__}: {e}", traceback.format_exc())
    if p.child:
        try:
            p.judge([] if ok else run.end(link.ending or "asked"))  # it was all done, or it gave up
        except BaseException as e:  # noqa: BLE001
            failed(f"{type(e).__name__}: {e}", traceback.format_exc())
    while p.children:
        p.children.discard(os.wait()[0])
    print("the run itself:", ok, json.dumps(out, default=str)[:1500], flush=True)
    tally(a.out)


if __name__ == "__main__":
    main()
