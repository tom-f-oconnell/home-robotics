#!/usr/bin/env python3
"""One floating hand takes the edge of a garment as it really lay in a recording, and folds it over.

    python sim/laundry_folding/edge_bench.py CUT.npz --garment pant_long --asset Seen_8 --y 0.276 --lean 30 --force 3 --device cuda:0

grasp_bench.py uses two flat layers. A settled garment's edge is loose and up to a centimetre high, and a grab that worked there
failed on it (docs/runs, adult13). This cuts a piece of 16 x 12 cm out of the first frame of a cut recording (cloth_mm), beside its edge
facing the robot at `--y`, and does the same motion with it: fingers open across the edge, close, 10 cm over in an arc, open, up.
The fingers stop closing when the cloth pushes back with `--force` N (FoldSim.squeeze).

Prints: gap (mm between the fingers: closed, and before opening), squeeze (N), held (share of the edge within 4 cm of the hand half-way),
off (cm between the edge's middle and its place: before opening / after leaving), deep (cloth faces inside the fingers: closed, half-way,
opened, left), stretch (longest cloth edge against its own length), up (points that came up with the open hand)."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fold_garment as fg  # noqa: E402
import fold_newton as fn  # noqa: E402
import garments as G  # noqa: E402
import grasp_bench as gb  # noqa: E402
import tangle_check  # noqa: E402

CM, TT = fn.CM, fn.TABLE_TOP
LINE = 0.05


def piece(path, kind, asset, y, depth=0.16, width=0.12, fold=None, end=None):
    """(rest shape, where it lay with its edge at x = gb.X_EDGE, triangles)"""
    z = np.load(path, allow_pickle=False)
    g = G.load(kind, rel=G.ASSETS[kind][asset], size="adult")
    i = 0 if fold is None else np.flatnonzero((z["fold"] == fold) & (z["event"] == "plan"))[0]
    c, v = z["cloth_mm"][i] / 1000.0, np.asarray(g.vertices, float)
    assert len(c) == len(v), "another mesh"
    if end:  # the end on the robot's left or right, turned to face it; `y` is then where along the edge, as x in the recording
        c = np.c_[-c[:, 1], c[:, 0], c[:, 2]] if end == "left" else np.c_[c[:, 1], -c[:, 0], c[:, 2]]
        y = y if end == "left" else -y
    x0 = np.quantile(c[np.abs(c[:, 1] - y) < 0.02, 0], 0.01)
    keep = (c[:, 0] < x0 + depth) & (np.abs(c[:, 1] - y) < width / 2)
    tri = np.asarray(g.triangles).reshape(-1, 3)
    tri = tri[keep[tri].all(1)]
    ids, tri = np.unique(tri, return_inverse=True)
    c = c[ids] - [x0 - gb.X_EDGE, y, 0]
    return v[ids], c, tri.reshape(-1, 3)


def bench(a):
    t0 = time.perf_counter()
    urdf, fingers = gb.make_hand(a.robot, longer=a.longer)
    fn.au.ROBOT_URDF = urdf
    v, c0, tri = piece(a.cloth, a.garment, a.asset, a.y, *a.size, a.fold, a.end)

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(), rot=wp.quat_identity(),
                               pos=wp.vec3(0.0, 0.0, 0.0), vel=wp.vec3(0.0, 0.0, 0.0), density=0.02, scale=1.0, **{**prm, "edge_ke": fg.BEND_KE})

    sim = fn.FoldSim("bench", a.device, substeps=a.substeps, add_cloth=add)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z"}
    for st in (sim.state_0, sim.state_1):
        st.particle_q.assign((c0 * CM).astype(np.float32))
    b, yaw = np.radians(-a.lean), np.radians(a.yaw)

    def axes(b):
        return gb.rot("y", b) @ gb.rot("z", yaw) @ gb.FLIP

    def low(g, b):
        return -min(((vf + g * ax) @ axes(b).T)[:, 2].min() for vf, ax in fingers.values())

    st = dict(p=None, g=a.opening / 2, b=b, press=False)
    frames, hands, marks = [], [], {}

    def pose():
        return dict(bench_x=st["p"][0], bench_y=st["p"][1], bench_z=st["p"][2], bench_yaw=yaw, bench_lean=st["b"], joint_r7r=st["g"], joint_r7l=-st["g"])

    def frame():
        sim.set_robot_target(pose())
        sim.step()
        frames.append(sim.state_0.particle_q.numpy() / CM)
        hands.append([*st["p"], yaw, st["b"], st["g"]])
        if len(frames) % 60 == 0:
            print(f"  {len(frames) / 60:.0f} s simulated in {time.perf_counter() - t0:.0f} s", flush=True)
        if st["press"]:
            st["g"] = fg.press_on(st["g"], sim.squeeze("r"))

    def go(seconds, to, g=None, lean=None):
        k, p0, g0 = round(seconds * sim.fps), st["p"].copy(), st["g"]
        for i in range(1, k + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / k)
            st["p"] = to(f) if callable(to) else p0 + f * (np.asarray(to) - p0)
            st["g"] = st["g"] if g is None else g0 + f * (g - g0)
            st["b"] = st["b"] if lean is None else lean(f)
            frame()

    x = gb.X_EDGE + a.inset
    if a.shove:  # closed fingers first push the edge in along the table, so that all its layers stand up in a ridge; then that is gripped
        g = a.closed / 2
        st["g"] = g
        st["p"] = np.array([gb.X_EDGE - 0.035, 0, TT + low(g, 0) + 0.06])
        sim.set_robot_pose(pose())
        go(0.3, st["p"] - [0, 0, 0.059])
        go(0.8, st["p"] + [0.035 + a.shove, 0, 0])
        c = frames[-1]
        c = c[(np.abs(c[:, 1]) < 0.01) & (c[:, 0] < st["p"][0] + 0.08)]
        ridge = c[c[:, 2] > c[:, 2].max() - 0.004, 0].mean()
        print(f"ridge {1000 * (c[:, 2].max() - TT):.0f} mm high, {1000 * (ridge - st['p'][0]):.0f} mm past the hand; edge now {1000 * (c[:, 0].min() - gb.X_EDGE):.0f} mm in")
        marks["shoved"] = len(frames) - 1
        x = ridge + a.inset
        go(0.4, st["p"] + [0, 0, 0.06])
        go(0.4, [x, 0, st["p"][2]], g=a.opening / 2)
    at = np.array([x, 0, TT + low(st["g"], b) + 0.001])
    start = at - [0.05, 0, 0] if a.lean else at
    if not a.shove:
        st["p"] = start + [0, 0, 0.05]
        sim.set_robot_pose(pose())
    if a.lean:
        go(0.5, start)
    else:  # straight down, one finger on each side of the edge, until the cloth presses back
        while st["p"][2] > start[2]:
            st["p"] = st["p"] - [0, 0, min(0.002 if st["p"][2] - start[2] > 0.012 else 0.0003, st["p"][2] - start[2])]
            frame()
            down = sim.press("r")
            if a.verbose:
                print(f"  {1000 * (st['p'][2] - start[2]):.0f} mm above the lowest  {down:.2f} N")
            if down > a.press:
                break
    above = st["p"][2] - start[2]
    if a.lean:
        go(0.8, at)
    push, was = 0.0, [st["g"]]
    fg.GRIP_FORCE, fg.GRIP_CLOSED = a.force, a.closed / 2
    while len(was) < 180 and st["g"] > a.closed / 2 and (len(was) < fg.STEADY or np.ptp(was[-fg.STEADY:]) >= 0.6 * fg.CLOSE_STEP):
        st["g"] = fg.press_on(st["g"], push)
        st["p"] = np.array([x, 0, TT + low(st["g"], b) + 0.001 + above])
        frame()
        push = sim.squeeze("r")
        was.append(st["g"])
        if a.verbose:
            print(f"  gap {st['g'] * 2000:.1f} mm  {push:.2f} N")
    def near_tips():
        return int((np.linalg.norm(frames[-1] - st["p"] + [0, 0, 0.0], axis=1) < 0.03).sum())

    gap = [round(st["g"] * 2000, 1)]
    st["press"] = not a.freeze
    marks["closed"] = len(frames) - 1
    edge = np.flatnonzero((c0[:, 0] < gb.X_EDGE + 0.02) & (np.abs(c0[:, 1]) < 0.02))
    x1 = gb.X_EDGE + 2 * a.line - a.inset - a.short
    c = frames[-1]
    under = np.hypot(c[:, 0] - x1, c[:, 1]) < 0.03
    drop = np.array([x1, 0, c[under, 2].max() + low(fg.GRIP_RELEASE, b if a.bent else 0) + 0.004])
    s0, arc = st["p"].copy(), a.line

    def over(f):
        if a.peak:  # as fold_garment.carry(peak=True): up over the crease, then down
            far = drop[0] - s0[0]
            way = np.array([s0, s0 + [far / 2 - 0.01, 0, a.peak * far], s0 + [0.75 * far, 0, 0.32 * a.peak * far], drop])
            return np.array([np.interp(f, [0, 0.5, 0.75, 1], way[:, i]) for i in range(3)])
        return s0 + f * (drop - s0) + [0, 0, arc * np.sin(np.pi * f)]

    near = {"closed": near_tips()}
    go(a.seconds / 2, lambda f: over(f / 2), lean=lambda f: b if a.bent else b * (1 - f / 2))
    marks["half"] = len(frames) - 1
    held = float((np.linalg.norm(frames[-1][edge] - st["p"], axis=1) < 0.04).mean())
    near["half"] = near_tips()
    go(a.seconds / 2, lambda f: over((1 + f) / 2), lean=lambda f: b if a.bent else b * (1 - f) / 2)

    def off():
        want = 2 * (gb.X_EDGE + a.line) - c0[edge, 0].mean()
        return round(float(frames[-1][edge, 0].mean() - want) * 100, 1)

    before = off()
    near["drop"] = near_tips()
    gap.append(round(st["g"] * 2000, 1))
    st["press"] = False
    go(0.8, drop, g=fg.GRIP_RELEASE)
    marks["opened"] = len(frames) - 1
    go(0.7, drop + [0, 0, 0.08])
    marks["left"] = len(frames) - 1
    up = int((frames[-1][:, 2] > TT + 0.05).sum())
    shapes = gb.solids(a.robot, a.longer)
    e = tangle_check.edges_of(tri)
    rest = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    worst = {k: float((np.linalg.norm(frames[i][e[:, 0]] - frames[i][e[:, 1]], axis=1) / rest).max()) for k, i in marks.items()}
    r = dict(lean=a.lean, yaw=a.yaw, inset_mm=round(a.inset * 1000), shove_mm=round(a.shove * 1000), longer_mm=round(a.longer * 1000), bent=a.bent, opening_mm=round(a.opening * 1000), force=a.force, friction=fn.MU, garment=a.garment, y=a.y, hard=a.hard, press=a.press, points=len(v), above_mm=round(above * 1000), gap_mm=gap, squeeze=round(push, 2),
             near_tips=near, line=a.line, peak=a.peak, short=a.short, held=round(held, 2), off_cm=[before, off()], deep=[gb.through(shapes, frames[i], tri, hands[i]) for i in marks.values()],
             stretch=[round(x, 1) for x in worst.values()], up=up, seconds=round(time.perf_counter() - t0))
    print(json.dumps(r), flush=True)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out / f"l{a.lean:g}_i{a.inset * 1000:g}_f{a.force:g}_y{a.y:g}.npz", cloth=np.array(frames, np.float32), hands=np.array(hands), tris=tri, marks=list(marks.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cloth")
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--garment", default="pant_long")
    ap.add_argument("--asset", default="Seen_8")
    ap.add_argument("--y", type=float, default=0.276)
    ap.add_argument("--fold", type=int, default=None, help="the cloth as it lay when this fold was planned (default: the recording's first frame)")
    ap.add_argument("--end", choices=("left", "right"), default=None, help="this end of the strip instead of the edge facing the robot; --y is then the x along it")
    ap.add_argument("--shove", type=float, default=0.0, help="m: first push the edge in by this much with closed fingers, then grip the ridge (--inset past it)")
    ap.add_argument("--longer", type=float, default=0.0, help="m: the finger outside the edge reaches this much further down (grasp_bench.add_blade)")
    ap.add_argument("--bent", action="store_true", help="the fingers keep their --lean to the end: an upright hand whose fingers are bent that much")
    ap.add_argument("--line", type=float, default=LINE, help="m, how far from the edge the crease is to be")
    ap.add_argument("--peak", type=float, default=0.0, help="go over as the robot does, this share of the way high, instead of in an arc")
    ap.add_argument("--short", type=float, default=0.0, help="m, lay it down this much nearer")
    ap.add_argument("--seconds", type=float, default=2.0, help="for the way over")
    ap.add_argument("--yaw", type=float, default=90.0)
    ap.add_argument("--lean", type=float, default=30.0)
    ap.add_argument("--inset", type=float, default=0.025)
    ap.add_argument("--opening", type=float, default=0.04)
    ap.add_argument("--closed", type=float, default=0.0025, help="m between the fingers if nothing stops them")
    ap.add_argument("--force", type=float, default=fg.GRIP_FORCE)
    ap.add_argument("--freeze", action="store_true", help="don't press on while carrying")
    ap.add_argument("--press", type=float, default=1.0, help="N on the cloth at which a hand coming straight down stops")
    ap.add_argument("--size", type=float, nargs=2, default=(0.16, 0.12), help="m, depth and width of the piece")
    ap.add_argument("--friction", type=float, nargs="+", default=(0.5, 0.4, 1.0, 0.4))
    ap.add_argument("--substeps", type=int, default=10)
    ap.add_argument("--gap", type=float, default=fn.FACE_GAP, help="cm, fold_newton.FACE_GAP")
    ap.add_argument("--hard", type=float, default=fn.SHAPE_PRESS, help="fold_newton.SHAPE_PRESS")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    fn.FACES, fn.CLOTH_RADIUS, fn.MU = True, 0.1, tuple(a.friction)
    fn.FACE_GAP, fn.SHAPE_PRESS = a.gap, a.hard
    bench(a)


if __name__ == "__main__":
    main()
