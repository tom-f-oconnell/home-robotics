"""Do our folding routines fit garments they weren't written for? A check without cloth.

    python sim/laundry_folding/paper_fold.py --robot tall_stock_gripper,pitch --n 10
    python sim/laundry_folding/paper_fold.py --source lehome        # LeHome's garments
    python sim/laundry_folding/paper_fold.py --picture paper.png    # and draw the results

It runs the routines of fold_garment.py unchanged, arm motion included, but the garment is
"paper": when a hand has carried a point from A to B, the flap beyond the line half-way
between them is mirrored over that line, perfectly flat, and nothing slips or bunches.

What it can say: whether the plan (where to grab, where to lay down, in what order) folds
this shape within LeHome's rule when every grasp works, and whether both arms can follow it
without missing a point, touching each other or jumping. What it can't say: whether real
or simulated cloth would do it. A garment that fails here can't be expected to work in
the cloth simulation; one that passes still has to be tried there. A few seconds each.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fold_garment as fg  # noqa: E402
import foldnet  # noqa: E402
import garments as G  # noqa: E402

LAYER = 0.004  # m added per paper layer, so that hands stop above the stack as they would on cloth


class PaperSim:
    """Stands in for fold_newton.FoldSim: the cloth is an array nobody simulates."""

    fps = 60

    class _Any:
        def __contains__(self, name):
            return True

    joint_index = _Any()

    def __init__(self, v, tris):
        self.v = np.asarray(v, float).copy()
        self.v[:, 2] = fg.TT + 0.008
        self.state_0 = SimpleNamespace(particle_q=SimpleNamespace(numpy=lambda: self.v * fg.CM))
        self.model = SimpleNamespace(tri_indices=SimpleNamespace(numpy=lambda: tris))

    def squeeze(self, h):
        return 0.0

    press = squeeze

    def set_robot_target(self, p):
        pass

    set_robot_pose = set_robot_target

    def step(self):
        pass


def flap(v, edges, beyond, start):
    """The vertices of `beyond` joined to `start` through vertices of `beyond` (so that a
    fold across one trouser leg leaves the other leg alone)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = edges[beyond[edges].all(1)]
    _, lab = connected_components(coo_matrix((np.ones(len(e)), e.T), shape=(len(v),) * 2), directed=False)
    out = np.zeros(len(v), bool)
    for i in start:
        out |= beyond & (lab == lab[i])
    return out


def with_what_lies_on_it(v, move, beyond, all_layers=False, cell=0.015):
    """`move` and the vertices of `beyond` above its lowest layer: folded in between, they go over with it (the sides of a T-shirt
    that lie on the half of the strip that is turned over). `all_layers`: the finger went in on the table itself, so what lies below goes too."""
    cell *= 2 if all_layers else 1
    for _ in range(3):
        at = np.floor(v[:, :2] / cell).astype(int)
        at -= at.min(0)
        i = at[:, 0] * (at[:, 1].max() + 1) + at[:, 1]
        low = np.full(i.max() + 1, np.inf)
        np.minimum.at(low, i[move], v[move, 2] - (1.0 if all_layers else 0.0))
        more = beyond & ~move & (v[:, 2] > low[i])
        if not more.any():
            break
        move = move | more
    if all_layers and (beyond & ~move).sum() < 0.02 * beyond.sum():
        return beyond  # single points beside the cells above
    return move


class PaperEpisode(fg.Episode):
    def __init__(self, garment: G.Garment, seed: int):
        self._given = garment
        load, G.load = G.load, lambda *a, **k: garment
        try:
            super().__init__(garment.kind, seed, None, None, 1)
        finally:
            G.load = load
        t = garment.triangles
        self._edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        self.states = [self.cloth().copy()]

    highest = 0.12  # m. Every turn doubles a pile's height, but the lower layers give way: on cloth a T-shirt turned over twice was 13 cm high where
    # it was worst (hal, adult56b_top_tall), and this check had trousers 88 cm high, which the camera took for twice as long as they were

    def _make_sim(self, v, device, substeps, bend):
        return PaperSim(v, self._given.triangles)

    def _plan_hands(self, way, odir, leans=None, opened=None):
        self._way = {s: np.array(self.grabs[s], float) for s in way}  # where each hand grabs
        return super()._plan_hands(way, odir, leans, opened)

    def even_out(self, drop, odir):
        return drop  # paper folds when it is let go, so there is no crease to look at yet

    def release(self, at, floor, **kw):
        v = self.sim.v
        grab = {s: self._way[s][:2] for s in at}
        drop = {s: np.array(at[s][0][:2], float) for s in at}
        mids = [0.5 * (grab[s] + drop[s]) for s in grab]
        n = sum(drop[s] - grab[s] for s in grab)
        n = n / np.linalg.norm(n)
        if len(mids) == 2:  # two hands on one flap: the line through both half-way points
            u = mids[1] - mids[0]
            m = np.array([-u[1], u[0]]) / np.linalg.norm(u)
            n = m if m @ n > 0 else -m
        far = (v[:, :2] - mids[0]) @ n
        start = []  # every layer between the fingers (some meshes' front and back aren't joined)
        for g in grab.values():
            away = np.linalg.norm(v[:, :2] - g, axis=1)
            start += [int(away.argmin()), *np.flatnonzero(away < 0.012)]
        move = flap(v, self._edges, far < 0, start)
        move = with_what_lies_on_it(v, move, far < 0, all_layers=self.from_side and max(self.slid_on.values()) < fg.TT + 0.002)
        top = v[:, 2].max()
        v[move, :2] -= 2 * far[move, None] * n
        v[move, 2] = 2 * (top + LAYER / 2) - v[move, 2]
        high = v[:, 2].max() - fg.TT
        if high > self.highest:
            v[:, 2] = fg.TT + (v[:, 2] - fg.TT) * self.highest / high
        self.states.append(v.copy())
        super().release(at, floor, **kw)


# How far in from its end a sleeve is grabbed (m). It was 3 cm, as in the long-top routine. On
# simulated cloth (hal, 2026-12-29) the 3 cm of sleeve beyond the fingers then hung back
# under the hand instead of turning over, and the sleeve ends finished 26 cm apart where the
# plan says 10. The bench agrees: 2.5 cm in was good 0 of 4 times, 1.2 cm 7 of 8.
SLEEVE_INSET = 0.012
# How much further over than its own length puts it a sleeve is laid (m). Once let go of,
# folded sleeves creep back 2 to 5 cm while the other folds are made (same runs, 1.2 cm in).
SLEEVE_PAST = 0.015
SLEEVE_DRAG = 0.0  # m, Episode.drag_back for the sleeves


def fold_top_foldnet(ep):
    """One routine for tops of any sleeve length, after FoldNet's T-shirt policy (written
    here from its description; no code taken). Each sleeve is grabbed at its end and turned
    over about the body's side (the line from shoulder to hem corner), so it lands where its
    own length puts it, instead of always near the middle; it stops short of the far side.
    Then both hem corners go up to the shoulders. FoldNet folds both sleeves at once; here
    it is one after the other, to keep the wrists apart."""
    for sleeve, shoulder, hem, hand in ((3, 1, 5, "r"), (2, 0, 4, "l")):
        p = ep.plan_keys()
        u = (p[hem] - p[shoulder])[:2] / np.linalg.norm((p[hem] - p[shoulder])[:2])
        n = np.array([-u[1], u[0]])
        if n @ (p[sleeve] - p[shoulder])[:2] < 0:
            n = -n  # outward
        end = p[sleeve][:2]
        out = float((end - p[shoulder][:2]) @ n)
        width = np.linalg.norm((p[0] - p[1])[:2])
        into = min(out + SLEEVE_PAST, 0.5 * width + 0.02)  # at most 2 cm past the middle, as the long-top routine
        ep.drag_back = SLEEVE_DRAG
        ep.pick_place({hand: p[sleeve]}, {hand: np.r_[end - (out + into) * n, fg.TT]},
                      inset=min(SLEEVE_INSET, 0.4 * out), short=min(SLEEVE_INSET, 0.4 * out))
        ep.drag_back = 0.0
        ep.park(hand)
    p = ep.plan_keys()
    ep.pick_place({"l": p[4], "r": p[5]}, {"l": p[0], "r": p[1]}, short=fg.TOP_HEM_SHORT)
    ep.park()


def try_layout(robot, kind, asset, seed, layout):
    """For fold_garment --layout auto: (worst reach miss in m, least arm gap in m, all folds
    done as wanted and no arm jumped) with the garment lying at `layout`."""
    fg.au.use_robot(robot)
    old = fg.CENTRE[kind], fg.BASE_YAW[kind]
    fg.CENTRE[kind], fg.BASE_YAW[kind] = layout[:2], np.radians(layout[2])
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ep = PaperEpisode(G.load(kind, rel=G.ASSETS[kind][asset]) if asset else G.load(kind), seed)
            ep.wait(0.1)
            ep.fold()
        ok = ep.max_joint_speed <= fg.JUMP_SPEED and not any(e["event"] == "not tried" and "planned_arm_gap_mm" in e for e in ep.events)
        return ep.worst_ik, ep.min_arm_gap, ok
    except fg.Refused:
        return 1.0, -1.0, False
    except Exception as e:
        print(f"layout {layout}: {type(e).__name__}: {e}")
        return 1.0, -1.0, False
    finally:
        fg.CENTRE[kind], fg.BASE_YAW[kind] = old


def one(job):
    robot, source, kind, ref, seed, tops, eyes = job
    fg.au.use_robot(robot)
    foldnet_way = tops == "foldnet" and kind.startswith("top")
    if foldnet_way:  # laid out like the long top, collar away from the robot
        fg.CENTRE[kind], fg.BASE_YAW[kind] = fg.CENTRE["top_long"], fg.BASE_YAW["top_long"]
    g = foldnet.load(*ref) if source == "foldnet" else G.load(kind, rel=ref)
    err = ""
    with contextlib.redirect_stdout(io.StringIO()):
        ep = PaperEpisode(g, seed)
        try:
            if eyes:
                import fold_eyes

                ep.eyes = fold_eyes.Eyes(ep, seed)
            ep.wait(0.1)
            fold_top_foldnet(ep) if foldnet_way else ep.fold()
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
    ok, det = G.check(kind, ep.keys(), g.thresholds_cm)
    misses = " ".join(f"{e['stage']} {e['side']} {e['mm']}mm at {e['wanted'][:2]}" for e in ep.events if e["event"] == "reach miss")
    reach, gap = ep.worst_ik * 1000, ep.min_arm_gap * 1000
    row = dict(robot=robot, garment=g.name if source == "foldnet" else ref.split("/")[1], kind=kind, seed=seed,
               shape_ok=bool(ok and not err), reach_ok=bool(reach <= fg.REACH_MISS * 1000),
               arms_clear=bool(gap >= -fg.ARM_OVERLAP_TOL * 1000), no_jump=bool(ep.max_joint_speed <= fg.JUMP_SPEED),
               worst_ik_mm=round(reach, 1), misses=misses, size_cm="%.0f x %.0f" % tuple(np.ptp(g.vertices, axis=0)[:2] * 100), arm_gap_mm=round(gap), max_joint_speed=round(ep.max_joint_speed, 1),
               looked_off_mm=" | ".join(" ".join(str(int(x)) for x in e["off_mm"]) for e in ep.events if e["event"] == "looked"),
               broken_rules=" ".join(f"{n}={d['cm']}({d['rule']})" for n, d in det.items() if not d["passed"]), error=err)
    return row, (ep.states, g.triangles, ep.g.check_points)


def draw(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = max(len(s[0]) for _, s in results)
    fig, ax = plt.subplots(len(results), n, figsize=(2.6 * n, 2.4 * len(results)), squeeze=False)
    for a, (row, (states, tris, keys)) in zip(ax, results):
        for i, b in enumerate(a):
            b.axis("off")
            if i < len(states):
                v = states[i]
                b.tripcolor(-v[:, 1], v[:, 0], tris, facecolors=v[tris][:, :, 2].mean(1), cmap="Blues", vmin=0.745, vmax=0.79)
                b.plot(-v[keys, 1], v[keys, 0], "r.", ms=4)
                b.set_xlim(-0.42, 0.42), b.set_ylim(0.1, 0.8), b.set_aspect("equal")
        a[0].set_title(f"{row['garment']} ({row['kind']}) {'ok' if row['shape_ok'] else 'FAIL'}", fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("foldnet", "lehome"), default="foldnet")
    ap.add_argument("--robot", default="tall_stock_gripper,pitch", help="names from robot/aharobot/variants.py")
    ap.add_argument("--kinds", default=",".join(G.GARMENTS))
    ap.add_argument("--tops", choices=("ours", "foldnet"), default="ours", help="routine for tops (fold_top_foldnet)")
    ap.add_argument("--n", type=int, default=5, help="garments of each type")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--sleeve-drag", type=float, default=0.0, help="m, with --tops foldnet")
    ap.add_argument("--out", type=Path, default=Path("fold_runs/paper.csv"))
    ap.add_argument("--eyes", action="store_true", help="plan from the head camera's pictures (fold_eyes.py)")
    ap.add_argument("--picture", type=Path, default=None, help="draw each garment after each fold (first robot only)")
    a = ap.parse_args()
    global SLEEVE_DRAG
    SLEEVE_DRAG = a.sleeve_drag  # the workers are forked, so they get it
    robots = a.robot.split(",")
    jobs = []
    for kind in a.kinds.split(","):
        if a.source == "foldnet":
            refs = foldnet.pick(kind, a.n)
        else:
            refs = list(G.ASSETS[kind].values())[: a.n]  # distinct meshes only
        jobs += [(r, a.source, kind, ref, a.seed, a.tops, a.eyes) for r in robots for ref in refs]
    with Pool(a.jobs, maxtasksperchild=1) as p:  # a fresh process each: use_robot() is global
        res = p.map(one, jobs, chunksize=1)
    rows = [r for r, _ in res]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tests = ("shape_ok", "reach_ok", "arms_clear", "no_jump")
    print(f"{'robot':20s} {'type':11s} " + " ".join(f"{t:>10s}" for t in (*tests, "all")))
    for r in robots:
        for k in a.kinds.split(","):
            s = [x for x in rows if x["robot"] == r and x["kind"] == k]
            if s:
                n = [sum(x[t] for x in s) for t in tests] + [sum(all(x[t] for t in tests) for x in s)]
                print(f"{r:20s} {k:11s} " + " ".join(f"{f'{i}/{len(s)}':>10s}" for i in n))
    if a.picture:
        draw([x for x in res if x[0]["robot"] == robots[0]], a.picture)


if __name__ == "__main__":
    main()
