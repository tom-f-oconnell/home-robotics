"""Tipping a bowl up in the rack by its rim, so that a hand can then pinch the rim (the user's ideas, 2026-12-31).

One hand reaches under the rim of a bowl that lies upside down and lifts that side:
  finger   with a bare closed fingertip, the hand sloping so that the tip comes in under the rim between the wires;
  back     with a small lip on the back of one finger (HOOK: 14 x 12 x 3 mm), the hand steeper;
  side     with the same lip on the side of the finger that faces away from the palm;
  tool     with that lip on a thin 12 cm shaft held in the closed fingers.
Then either
  lean     it tips the bowl until it stands on edge against the tines, leaves, and pinches the rim itself;
  other    it holds the bowl tipped while the other hand pinches the rim.

Hands only, no arms: the tipping hand is a solid copy of the real one, moved exactly. For each bowl every way round is tried in turn
until one ends with the bowl held.

    python sim/bowl_placement/hook.py --rack real_lower --bowl bowl_white --with side --n 12
"""

from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np
import placements as P

g, hb, scene, items = P.g, P.hb, P.scene, P.items
X, Y, Z = np.eye(3)
HOOK = (0.014, 0.012, 0.003)  # m: how far it sticks out from the finger's back, width, thickness
FINGER = [((-0.016, -0.018, -0.031), (0.004, 0.018, 0.015)),  # both fingertips, closed (TCP frame: z out of the hand, y across)
          ((-0.016, -0.029, -0.163), (0.012, 0.029, -0.031)), ((0.005, -0.10, -0.171), (0.09, 0.10, -0.072))]


def boxes(kind):
    out, w, t = HOOK
    if kind == "finger":
        return FINGER
    if kind == "back":
        return FINGER + [((-0.012, 0.018, 0.015 - t), (-0.012 + w, 0.018 + out, 0.015))]
    if kind == "side":  # as wide as both closed fingertips allow
        return FINGER + [((-0.016 - out, 0.002, 0.015 - t), (-0.016, 0.002 + w, 0.015))]
    s = 0.12  # the tool: a flat 12 x 4 mm shaft, pinched 3 cm deep, with the lip at its end
    return FINGER + [((-0.012, -0.002, 0.0), (0.0, 0.002, s)), ((-0.012 - out, -w / 2, s - t), (-0.012, w / 2, s))]


def hold(kind, under):
    """The side of the hand that faces the bowl, and the point that lifts the rim when it is `under` in (TCP frame)."""
    t = HOOK[2]
    return {"finger": (-X, np.array([-0.016, 0.0, 0.015 - under])),
            "back": (Y, np.array([-0.006, 0.018 + under, 0.015 - t])),
            "side": (-X, np.array([-0.016 - under, 0.008, 0.015 - t])),
            "tool": (-X, np.array([-0.012 - under, 0.0, 0.12 - t]))}[kind]


def build(rack, hand, kind, n=1):
    make = mujoco.MjSpec.from_string

    def with_prop(xml):
        b = '<body name="prop" mocap="true" pos="4 -4 1">'
        for lo, hi in boxes(kind):
            lo, hi = np.array(lo), np.array(hi)
            c, s = (lo + hi) / 2, (hi - lo) / 2
            b += (f'<geom class="fixture" type="box" pos="{c[0]} {c[1]} {c[2]}" size="{s[0]} {s[1]} {s[2]}" friction="1 0.01 0.001" '
                  'rgba="0.9 0.5 0.1 1"/>')
        return make(xml.replace("</worldbody>", b + "</body></worldbody>"))

    P.mujoco.MjSpec.from_string = with_prop
    try:
        return P.build(rack, n, hand)
    finally:
        P.mujoco.MjSpec.from_string = make


def place_prop(m, d, pos, R):
    k = m.body_mocapid[m.body("prop").id]
    d.mocap_pos[k] = pos
    mujoco.mju_mat2Quat(d.mocap_quat[k], np.asarray(R, float).ravel())


def prop_hits(m, d, others=True, tol=0.0005) -> bool:
    """Does the tipping hand touch rack or counter (or with others=True also the bowl)?"""
    p, b = m.body("prop").id, [i for i in range(m.nbody) if m.body(i).name.startswith("bowl_")]
    pair = m.geom_bodyid[d.contact.geom]
    on = (pair == p).any(1) & (d.contact.dist < -tol)
    if not others:
        on &= ~np.isin(pair, b).any(1)
    return bool(on.any())


def rim_point(p, R, shape, a):
    """Outer edge of the rim at angle a (world, from the bowl's middle), and the direction from there inwards, level."""
    e = np.array([np.cos(a), np.sin(a), 0.0])
    r = R @ g.rot_about(Z, np.arctan2(*(R.T @ e)[[1, 0]])) @ np.array([shape.ro[-1], 0, shape.h])
    return p + r, -e


def ways(kind):
    """(slope of the hand from straight down in degrees, how far the finger goes under the rim)"""
    return {"finger": [(35, 0.018), (50, 0.022)], "back": [(0, 0.010), (15, 0.010), (30, 0.010)],
            "side": [(0, 0.010), (15, 0.010), (30, 0.010)], "tool": [(0, 0.010), (20, 0.010), (40, 0.010)]}[kind]


def tip(m, d, shape, kind, a, slope, under, up_to, watch=None, k=0):
    """Under the rim at angle a, then lift that side round the opposite rim point until the bowl has turned `up_to` degrees.
    Returns why not, or None with the hand still there.
    tip.path has the TCP poses it went through: above, beside and under the rim, then up."""
    p, R = P.pose(m, d, k)
    if R[2, 2] > -0.75:
        return "not lying upside down"
    q, inw = rim_point(p, R, shape, a)
    ang = np.radians(slope)
    ap = -np.cos(ang) * Z + np.sin(ang) * inw  # sloping in under the bowl
    face, touch = hold(kind, under)
    Q = g.tcp_frame(ap, inw if face[1] else np.cross(ap, -inw))
    at = lambda c: c - Q @ touch  # noqa: E731  TCP pose that has the touching point at c
    start = at(q - 0.002 * Z)  # just below the rim
    d2 = mujoco.MjData(m)
    mujoco.mj_copyData(d2, m, d)
    back = -(under + 0.006) * inw if kind != "finger" else -0.03 * ap
    path = [start + back + 0.10 * (Z if kind != "finger" else -ap), start + back, start]
    for u in np.linspace(0, 1, 8):  # room for it on the way in?
        c = path[0] + (path[1] - path[0]) * u
        place_prop(m, d2, c, Q)
        mujoco.mj_fwdPosition(m, d2)
        if prop_hits(m, d2):
            return "no room beside the bowl" if not prop_hits(m, d2, others=False) else "a wire is in the way beside the bowl"
    for u in np.linspace(0, 1, 5):
        place_prop(m, d2, path[1] + (path[2] - path[1]) * u, Q)
        mujoco.mj_fwdPosition(m, d2)
        if prop_hits(m, d2, others=False):
            return "a wire is in the way under the rim"

    def go(c0, c1, secs):
        n = int(secs / m.opt.timestep)
        for i in range(n):
            place_prop(m, d, c0 + (c1 - c0) * (i + 1) / n, Q)
            mujoco.mj_step(m, d)
            if watch:
                watch(m, d)

    go(path[1], path[2], 0.5)
    pivot = rim_point(p, R, shape, a + np.pi)[0]
    rel, turn = q - pivot, np.cross(inw, Z)
    now, step = path[2], 3
    tip.path = [(c, Q) for c in path]
    for deg in range(step, int(up_to) + 1, step):  # round the far rim point
        c = at(pivot + g.rot_about(-turn, np.radians(deg)) @ rel * 1.0 - 0.002 * Z)
        go(now, c, 0.1)
        now = c
        tip.path.append((c, Q))
        if P.touches(m, d, m.body("prop").id) and prop_hits(m, d, others=False, tol=0.002):
            return "the hand hits the rack while lifting"
    P.run(m, d, 0.3)
    got = 180 - P.tilt_of(P.pose(m, d, k)[1])
    if got < up_to - 25:  # `got` counts from lying flat
        return "the bowl slid off or turned another way"
    tip.leave = (now, Q, inw)
    return None


def way_out():
    now, Q, inw = tip.leave
    return [(now - 0.01 * Z - 0.03 * inw, Q), (now + 0.03 * Z - 0.20 * inw, Q)]


def leave(m, d):
    now, Q, inw = tip.leave
    for c, _ in way_out():
        for i in range(200):
            place_prop(m, d, now + (c - now) * (i + 1) / 200, Q)
            mujoco.mj_step(m, d)
        now = c
    place_prop(m, d, np.array([4.0, -4, 1]), np.eye(3))
    P.run(m, d, 0.6)


def hands_apart(m, q, Q, d):
    """The second hand's palm and the tipping hand's: at least 13 cm between their middles."""
    k = m.body_mocapid[m.body("prop").id]
    Rp = np.zeros(9)
    mujoco.mju_quat2Mat(Rp, d.mocap_quat[k])
    mid = np.array([0.045, 0, -0.12])
    return np.linalg.norm(q + Q @ mid - d.mocap_pos[k] - Rp.reshape(3, 3) @ mid) > 0.13


def try_bowl(m, d, hand, shape, kind, then, watch=None):
    """All ways round until the bowl is held. Returns a dict."""
    state = mujoco.MjData(m)
    mujoco.mj_copyData(state, m, d)
    why = {}
    for slope, under in ways(kind):
        for a in np.arange(36) * np.pi / 18:
            for up_to in (70, 60) if then == "lean" else (45, 60):
                mujoco.mj_copyData(d, m, state)
                w = tip(m, d, shape, kind, a, slope, under, up_to, watch)
                if w is None:
                    if then == "lean":
                        leave(m, d)
                    t = P.tilt_of(P.pose(m, d, 0)[1])
                    mid = mujoco.MjData(m)
                    mujoco.mj_copyData(mid, m, d)
                    grips = [q for q in P.clear_grips(m, d, hand, 0, shape) if not isinstance(q[3], str)]
                    if then == "other":
                        grips = [q for q in grips if hands_apart(m, q[0], q[1], d)]
                    w = f"fell back to {'lying' if t > 150 else 'something else'}" if then == "lean" and not 85 < t < 135 else "no rim grip free"
                    for q in grips[:: max(1, len(grips) // 3)][:3]:
                        mujoco.mj_copyData(d, m, mid)
                        w = "pinched but lost"
                        if P.try_grip(m, d, hand, 0, q, leave if then == "other" else None)["held"]:
                            return dict(ok=True, slope=slope, a=round(float(np.degrees(a))), up_to=up_to, tilt=round(t), why=why)
                why[w] = why.get(w, 0) + 1
                if w.startswith(("no room", "a wire", "not lying")):
                    break  # the same for the other angle
    return dict(ok=False, why=why)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rack", default="real_lower", choices=P.RACKS)
    ap.add_argument("--bowl", default="bowl_white", choices=P.BOWLS)
    ap.add_argument("--hand", default="stock", choices=("stock", "wide_flat_pads"))
    ap.add_argument("--with", dest="kind", default="side", choices=("finger", "back", "side", "tool"))
    ap.add_argument("--then", default="lean", choices=("lean", "other"))
    ap.add_argument("--n", type=int, default=8, help="bowls, at random places, upside down")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    P.use_bowl(a.bowl)
    m, d, hand, rk = build(a.rack, a.hand, a.kind)
    shape = P.Shape(a.bowl)
    fresh = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    mujoco.mj_copyData(fresh, m, d)
    rng = np.random.default_rng(a.seed)
    for k in range(a.n):
        for _ in range(20):  # places where it stays lying roughly upside down
            mujoco.mj_copyData(d, m, fresh)
            o = d.xpos[rk]
            xy = rng.uniform([-0.10, -0.13], [0.14, 0.13])
            R = P.attitude(180, 0)
            p = P.lower(m, d, 0, o[:2] + xy, R, shape.h, o[2] + 0.3)
            P.put(m, d, 0, p, R)
            P.run(m, d, 1.2)
            if P.pose(m, d, 0)[1][2, 2] < -0.75:
                break
        row = dict(rack=a.rack, bowl=a.bowl, kind=a.kind, then=a.then, k=k, at=xy.round(3).tolist(), tilt=round(P.tilt_of(P.pose(m, d, 0)[1])))
        print(json.dumps(row | try_bowl(m, d, hand, shape, a.kind, a.then)), flush=True)


if __name__ == "__main__":
    main()
