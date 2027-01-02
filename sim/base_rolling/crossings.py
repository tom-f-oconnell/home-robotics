"""Drive the wheeled robots over thresholds and rug edges, and report what gets across.

    python crossings.py thresholds     # real threshold shapes
    python crossings.py square         # tallest square edge each base climbs
    python crossings.py rugs           # rug edges, drag and turning
    python crossings.py uneven         # one wheel on a bump: grip, lean, hand movement
    python crossings.py tipping        # how far each base can lean before it falls
    python crossings.py sensitivity    # the same with other grip, torque and weight guesses
    python crossings.py own            # our own base (robot/cad/mast) with weaker and stronger wheel motors, 1 min
"""

from __future__ import annotations

import sys
from itertools import product
from multiprocessing import Pool

import mujoco
import numpy as np

import wheeled as w

ROBOTS = ("tall_onepost", "pitch_onepost")
MM = 1e-3
IN = 25.4 * MM


def saddle(h, width, run):
    """Flat top with sloped sides; `run` is how far each side slopes, at floor level."""
    return [(0, 0), (run, h), (width - run, h), (width, 0)], width


def ada(h, width):
    """1/4 in upright, then a 1:2 bevel: the steepest shape accessibility rules allow."""
    v = min(h, IN / 4)
    r = 2 * (h - v)
    return [(0, 0), (0, v), (r, h), (width - r, h), (width, v), (width, 0)], width


def square(h, width):
    return [(0, 0), (0, h), (width, h), (width, 0)], width


# Heights and widths are of products on sale (see README). Side slopes are my reading of the
# photos and descriptions, except the ADA shapes, which are the rule itself.
THRESHOLDS = {
    "transition strip, 1/4 in": saddle(IN / 4, 1.75 * IN, 0.4 * IN),
    "oak saddle, 3/8 in": saddle(3 / 8 * IN, 2.5 * IN, 0.25 * IN),
    "oak saddle, 1/2 in": saddle(IN / 2, 5 * IN, 0.35 * IN),
    "ADA bevelled, 1/2 in": ada(IN / 2, 5 * IN),
    "marble, square edge, 5/8 in": square(5 / 8 * IN, 5 * IN),
    "ADA bevelled, 3/4 in (older homes)": ada(3 / 4 * IN, 5 * IN),
    "marble, square edge, 3/4 in": square(3 / 4 * IN, 5 * IN),
    "exterior oak, 1-1/16 in": saddle(17 / 16 * IN, 3.5 * IN, 1.0 * IN),
}


def shifted(profile, x):
    return [(a + x, z) for a, z in profile]


def hand(m, d):
    """Right hand relative to the base's heading, in the world (m)."""
    return d.site("r_tcp").xpos - d.body("base_link").xpos


def cross(robot, base, shape, speed=0.3, reverse=False, yaw=0.0, side=None, **kw):
    """Drive across `shape` = (profile, width). side="left" puts it under the left wheels only."""
    prof, width = shape
    gap = 0.12
    rear = -w.BASES[base].x + w.BASES[base].trail
    if reverse:  # casters lead, so the bump is behind the robot and we back over it
        prof = [(-x, z) for x, z in prof][::-1]
        prof = shifted(prof, -(rear + 0.09 + gap))
    else:
        prof = shifted(prof, 0.09 + gap + 0.25 * np.tan(abs(yaw)))
    ys = (0.02, 3.0) if side == "left" else (-3.0, 3.0)
    m, d = w.build(robot, base, [(prof, ys)], reverse=reverse, yaw=yaw, **kw)
    need = (gap + 0.2 + rear + 0.2 + min(width, 0.6) + 0.5 * np.tan(abs(yaw))) / np.cos(yaw)
    sgn = -1 if reverse else 1
    want = sgn * speed / w.BASES[base].front_r
    motors = [m.actuator(n).id for n in ("fr_motor", "fl_motor")]
    p0, up0, hand0 = d.qpos[:2].copy(), d.body("base_link").xmat[[6, 7, 8]].copy(), hand(m, d)
    lean = sway = torque = 0.0
    T = int(1.6 * need / speed / m.opt.timestep) + 3000
    out, mark = "stuck", 0.0
    for i in range(T):
        d.ctrl[motors] = want * min(1, i / 300)
        mujoco.mj_step(m, d)
        if i % 5 == 0:
            up = d.body("base_link").xmat[[6, 7, 8]]
            lean = max(lean, np.degrees(np.arccos(np.clip(up @ up0, -1, 1))))
            sway = max(sway, np.linalg.norm(hand(m, d) - hand0) if abs(yaw) < 1e-6 else 0)
            torque = max(torque, abs(d.actuator_force[motors]).max())
        if lean > 45:
            out = "fell"
            break
        if i % 2500 == 2499:  # no progress in 2.5 s: it isn't going to
            here = np.linalg.norm(d.qpos[:2] - p0)
            if here - mark < 0.01:
                break
            mark = here
        if np.linalg.norm(d.qpos[:2] - p0) > need:
            out = "ok"
            break
    q = d.qpos[3:7]
    turned = np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))) - np.degrees(yaw)
    return dict(result=out, lean=lean, sway_mm=sway * 1000, torque=torque, turned=turned,
                time=i * m.opt.timestep, travelled=np.linalg.norm(d.qpos[:2] - p0))


def tallest_square(robot, base, **kw):
    """Tallest square-edged bump (mm) it crosses, trying each mm up from 4 until two fail in a row."""
    best = 0
    for h in range(8, 61):
        if cross(robot, base, square(h * MM, 5 * IN), **kw)["result"] == "ok":
            best = h
        elif h - best >= 2:
            break
    return best


def rug(robot, base, sink, edge, turn=False):
    """Onto a rug (a step of `edge`, wheels sinking `sink`), or turning on the spot on it."""
    if not turn:
        r = cross(robot, base, square(edge, 3.0), sink=sink)
        return r["result"], r["torque"]
    m, d = w.build(robot, base, sink=sink)
    motors = [m.actuator(n).id for n in ("fr_motor", "fl_motor")]
    v = 0.5 * w.BASES[base].front_y / w.BASES[base].front_r  # half a radian a second
    d.ctrl[motors] = [v, -v]
    mujoco.mj_step(m, d, 3000)
    t = []
    for _ in range(300):
        mujoco.mj_step(m, d, 10)
        t.append(np.abs(d.actuator_force[motors]).mean())
    return d.qvel[5] / 0.5, np.mean(t)


def cruise(robot, base, sink):
    """Steady torque per front wheel at 0.2 m/s, N·m."""
    m, d = w.build(robot, base, sink=sink)
    motors = [m.actuator(n).id for n in ("fr_motor", "fl_motor")]
    d.ctrl[motors] = 0.2 / w.BASES[base].front_r
    mujoco.mj_step(m, d, 2000)
    t = []
    for _ in range(100):
        mujoco.mj_step(m, d, 10)
        t.append(d.actuator_force[motors].mean())
    return np.mean(t)


def parked(robot, base, h, wheel):
    """Stand with one wheel on a bump `h` high: (least front wheel load N, lean, hand shift mm)."""
    m0, d0 = w.build(robot, base)
    x = d0.geom(wheel).xpos[:2]
    m, d = w.build(robot, base, [([(x[0] - .06, 0), (x[0] - .06, h), (x[0] + .06, h), (x[0] + .06, 0)],
                                  (x[1] - .04, x[1] + .04))])
    mujoco.mj_step(m, d, 2000)
    f, up = w.wheel_loads(m, d), d.body("base_link").xmat[8]
    return min(f["fr"], f["fl"]), np.degrees(np.arccos(min(1, up))), \
        1000 * np.linalg.norm(hand(m, d) - hand(m0, d0))


def tip_angle(robot, base, direction, lift):
    """Slope (degrees) at which a wheel first leaves the ground; with the pivoting axle that is
    after it has leaned onto its stop. direction: 0 downhill in front, 90 left, 180 behind.
    The casters are locked straight, so this is about balance, not rolling away."""
    m, d = w.build(robot, base, mu=5.0, lift=lift, lock_swivel=True)
    a = np.radians(direction)
    for i in range(25000):  # 2 degrees a second
        s = np.radians(i * m.opt.timestep * 2)
        m.opt.gravity[:] = 9.81 * np.array([np.sin(s) * np.cos(a), np.sin(s) * np.sin(a), -np.cos(s)])
        mujoco.mj_step(m, d)
        if i % 20 == 0 and i > 200 and min(w.wheel_loads(m, d).values()) < 2:
            return np.degrees(s)
    return 50.0


def _run(job):
    f, a, kw = job
    return globals()[f](*a, **kw)


def pool(jobs):
    with Pool() as p:
        return p.map(_run, jobs, chunksize=1)


def table(head, rows):
    print("| " + " | ".join(head) + " |\n| " + " | ".join("---" for _ in head) + " |")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()


def own():
    """What our own base crosses, by what its motors give. 3 cm/s slower or faster changes little; the motor does."""
    ways = {"forwards at 0.3 m/s": {}, "at 0.1 m/s": dict(speed=0.1), "backwards": dict(reverse=True)}
    motors = (5.0, 7.5, 10.0)
    kw = dict(cargo="own")
    jobs = [("cross", ("tall_onepost", "own", t), {**kw, **way, "torque": q}) for t in THRESHOLDS.values() for q in motors for way in ways.values()]
    edges = [("tallest_square", ("tall_onepost", "own"), {**kw, **way, "torque": q}) for q in motors for way in ways.values()]
    res = pool(edges + jobs)
    print("our own base: tallest square edge crossed, mm")
    table(["Motors give, each"] + list(ways), [[f"{q:g} N·m"] + res[3 * i:3 * i + 3] for i, q in enumerate(motors)])
    res = iter(res[len(edges):])
    rows = [[t] + [(lambda bad: "yes" if not bad else "stuck " + ", ".join(bad))([n for n, r in zip(ways, [next(res) for _ in ways]) if r["result"] != "ok"]) for _ in motors] for t in THRESHOLDS]
    print("our own base: crossed every way?")
    table(["Threshold"] + [f"{q:g} N·m" for q in motors], rows)


def thresholds():
    ways = {"forwards": {}, "slowly (0.1 m/s)": dict(speed=0.1), "at 30 degrees": dict(yaw=np.radians(30)),
            "backwards": dict(reverse=True)}
    bases = ("stock", "casters", "axle", "both")
    for r in ROBOTS:
        jobs = [("cross", (r, b, s), k) for s, b, k in product(THRESHOLDS.values(), bases, ways.values())]
        res = iter(pool(jobs))
        rows = []
        for name in THRESHOLDS:
            row = [name]
            for b in bases:
                got = {k: next(res) for k in ways}
                bad = [f"{k}: {v['result']}" for k, v in got.items() if v["result"] != "ok"]
                row.append(("yes" if not bad else "; ".join(bad)) + f" (lean {max(v['lean'] for v in got.values()):.1f}°)")
            rows.append(row)
        print(f"\n{r}: crossed forwards, slowly, at 30 degrees and backwards?")
        table(["Threshold", *bases], rows)


def square_edges():
    ways = {"0.1 m/s": dict(speed=0.1), "0.3 m/s": {}, "0.5 m/s": dict(speed=0.5), "backwards 0.1": dict(reverse=True, speed=0.1),
            "backwards 0.3": dict(reverse=True)}
    for r in ROBOTS:
        res = iter(pool([("tallest_square", (r, b), k) for b in w.BASES for k in ways.values()]))
        print(f"\n{r}: tallest square edge crossed, mm")
        table(["Base", *ways], [[b, *(next(res) for _ in ways)] for b in w.BASES])


# (sink, height of the edge) of a rug under the wheels, m. The totals are published pile and pad
# heights (README); how much of it the wheels press flat is a guess.
RUGS = {
    "low pile, no pad (1/4 in)": (2 * MM, 4 * MM),
    "medium pile and pad (3/4 in)": (8 * MM, 11 * MM),
    "high pile and pad (1 in)": (14 * MM, 11 * MM),
    "shag and pad (1-3/4 in)": (30 * MM, 14 * MM),
}
FOUR = ("stock", "casters", "axle", "both")


def rugs():
    for r in ROBOTS:
        keys = list(product(RUGS, FOUR))
        on = pool([("rug", (r, b, *RUGS[n]), {}) for n, b in keys])
        turn = pool([("rug", (r, b, *RUGS[n]), dict(turn=True)) for n, b in keys])
        go = pool([("cruise", (r, b, RUGS[n][0]), {}) for n, b in keys])
        cell = {k: f"{o[0]}; {g:.1f} N·m; turns at {100 * t[0]:.0f}%" for k, o, t, g in zip(keys, on, turn, go)}
        print(f"\n{r}: gets onto it at 0.3 m/s?; steady torque per front wheel; share of the turning speed asked for")
        table(["Rug", *FOUR], [[n, *(cell[n, b] for b in FOUR)] for n in RUGS])


def uneven():
    for r in ROBOTS:
        jobs = [(h, wh, b) for h in (6, 10, 15) for wh in ("fl", "rl") for b in FOUR]
        res = dict(zip(jobs, pool([("parked", (r, b, h * MM, wh), {}) for h, wh, b in jobs])))
        print(f"\n{r}: parked with one wheel on a bump: least load on a front wheel (N); lean; hand moves")
        table(["Bump", *FOUR], [[f"{h} mm under a {'front wheel' if wh == 'fl' else 'caster'}",
              *(f"{res[h, wh, b][0]:.0f} N; {res[h, wh, b][1]:.1f}°; {res[h, wh, b][2]:.0f} mm" for b in FOUR)]
              for h in (6, 10, 15) for wh in ("fl", "rl")])
        shapes = {"3/8 in saddle, left wheels only": THRESHOLDS["oak saddle, 3/8 in"], "11 mm rug edge, left wheels only": square(11 * MM, 3.0)}
        jobs = list(product(shapes, FOUR))
        res = dict(zip(jobs, pool([("cross", (r, b, shapes[n]), dict(side="left")) for n, b in jobs])))
        table(["Driving over", *FOUR], [[n, *("{result}; lean {lean:.1f}°; turned {turned:.0f}°; hand {sway_mm:.0f} mm".format(**res[n, b]) for b in FOUR)] for n in shapes])


def tipping():
    rows = []
    jobs = [(r, b, a, l) for r in ("tall", "tall_onepost", "pitch", "pitch_onepost") for l in (0.0, 1.0) for b in ("stock", "both") for a in (0, 90, 180)]
    res = dict(zip(jobs, pool([("tip_angle", j, {}) for j in jobs])))
    for r in ("tall", "tall_onepost", "pitch", "pitch_onepost"):
        for l in (0.0, 1.0):
            rows.append([r, f"{l:.1f} m", *(f"{res[r, b, a, l]:.0f}°" for b in ("stock", "both") for a in (0, 90, 180))])
    print("\nSlope at which a wheel first lifts")
    table(["Robot", "Lifts at", "stock, forwards", "stock, sideways", "stock, backwards", "both, forwards", "both, sideways", "both, backwards"], rows)
    jobs = [(r, b, l) for r in ROBOTS for b in FOUR for l in (0.0, 1.0)]
    res = pool([("cross", (r, b, THRESHOLDS["ADA bevelled, 1/2 in"]), dict(lift=l, speed=0.5)) for r, b, l in jobs])
    table(["Robot", "Base", "Lifts at", "1/2 in threshold at 0.5 m/s", "Lean"],
          [[*j[:2], f"{j[2]:.1f} m", x["result"], f"{x['lean']:.1f}°"] for j, x in zip(jobs, res)])


def sensitivity():
    cases = {"as assumed": {}, "slippery (grip 0.5)": dict(mu=0.5), "grippy (grip 0.9)": dict(mu=0.9), "motors 4 N·m": dict(torque=4.0),
             "motors 12 N·m": dict(torque=12.0), "light cargo": dict(cargo="light"), "cargo 10 cm further back": dict(cargo_x=-0.35)}
    bases = ("stock", "both", "front_170")
    for r in ROBOTS:
        res = iter(pool([("tallest_square", (r, b), dict(speed=0.2) | k) for k in cases.values() for b in bases]))
        print(f"\n{r}: tallest square edge crossed forwards at 0.2 m/s, mm")
        table(["Case", *bases], [[n, *(next(res) for _ in bases)] for n in cases])


if __name__ == "__main__":
    np.set_printoptions(precision=2)
    {"thresholds": thresholds, "square": square_edges, "rugs": rugs, "uneven": uneven, "tipping": tipping,
     "sensitivity": sensitivity, "own": own}[sys.argv[1]]()
