"""Could two stock hands squeeze a bowl between them, like one wide gripper?

python sim/bowl_placement/both_arms.py             # two pads on their own: lift, shake at 0.2 g, turn over (Y or -), a few minutes
python sim/bowl_placement/both_arms.py --reach tall_onepost --seconds 240   # can both arms get there, and how hard can they press
"""

import argparse
import collections
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placements as P  # noqa: E402

g, items = P.g, P.items
X, Y, Z = np.eye(3)
PADS = {}  # half sizes, metres


def build(bowl, pad, mu, palm=None):
    P.use_bowl(bowl)
    spec = mujoco.MjSpec.from_string(f"""<mujoco><compiler angle="radian" autolimits="true"/>
      <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/><size memory="100M"/>
      <visual><headlight ambient="0.45 0.45 0.45"/></visual><default><default class="item"><geom friction="0.9 0.01 0.001" condim="4" solref="0.004 1" solimp="0.95 0.99 0.001"/></default></default>
      <asset><texture type="skybox" builtin="gradient" rgb1="0.75 0.78 0.82" rgb2="0.55 0.58 0.62" width="64" height="64"/>{items.asset_xml()}</asset><worldbody>
      <geom name="counter" type="box" pos="0 0 -0.02" size="0.1 0.1 0.02" friction="0.8 0.01 0.001"/>
      {items.item_xml("bowl_0","bowl",[0,0,0.001],[1,0,0,0])}
      </worldbody></mujoco>""")
    for s, sgn in (("a", 1), ("b", -1)):  # a hand that only presses: a pad on a plate, driven by a force along x
        b = spec.worldbody.add_body(name=s, pos=[0, 0, 0], mocap=True)
        c = spec.worldbody.add_body(name="p" + s, pos=[0, 0, 0])
        c.gravcomp = 1
        c.add_freejoint()
        G = c.add_geom()
        G.name = "pad" + s
        G.type = mujoco.mjtGeom.mjGEOM_BOX
        G.size = pad
        G.mass = 0.3
        G.friction = [mu, 0.0133 * mu, 0.0007 * mu]
        G.condim = 4
        G.priority = 1
        G.solref = [0.004, 1]
        G.solimp = [0.95, 0.99, 0.001, 0.5, 2]
        e = spec.add_equality()
        e.type, e.objtype = mujoco.mjtEq.mjEQ_WELD, mujoco.mjtObj.mjOBJ_BODY
        e.name1, e.name2 = s, "p" + s
        e.data[:11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        e.solref = [0.01, 1]
    m = spec.compile()
    m.opt.noslip_iterations = 10
    return m, mujoco.MjData(m)


def trial(bowl, pad, mu, F, z_frac, acc=0.2, see=None):
    """Welded in all but x, where a force F presses: emulate by setting the goals so far in that the weld... use force control on x."""
    m, d = build(bowl, pad, mu)
    s = P.Shape(bowl)
    b = m.body("bowl_0").id
    mujoco.mj_forward(m, d)
    zc = z_frac * s.h
    r = float(np.interp(zc, s.z, s.ro))
    off = pad[0]
    fx = [0.0, 0.0]
    gap = [r + 0.03, r + 0.03]
    ids = [m.body("pa").id, m.body("pb").id]
    cont = m.geom("pada").id, m.geom("padb").id
    q = [m.jnt_qposadr[m.body_jntadr[i]] for i in ids]
    base = np.zeros(3)
    R = np.eye(3)

    def goals():
        for i, sgn in ((0, 1), (1, -1)):
            p = base + R @ np.array([sgn * (gap[i] + off), 0, zc])
            d.mocap_pos[i] = p
            qq = np.zeros(4)
            mujoco.mju_mat2Quat(qq, R.ravel())
            d.mocap_quat[i] = qq

    goals()
    for i in (0, 1):
        d.qpos[q[i] : q[i] + 7] = np.r_[d.mocap_pos[i], d.mocap_quat[i]]

    def force():
        out = [0.0, 0.0]
        f = np.zeros(6)
        for k in range(d.ncon):
            c = d.contact[k]
            for i in (0, 1):
                if cont[i] in (c.geom1, c.geom2):
                    mujoco.mj_contactForce(m, d, k, f)
                    out[i] += f[0]
        return out

    fl = np.zeros(2)

    def step(n, move=None):
        nonlocal base, R
        for k in range(n):
            if move:
                base, R = move((k + 1) / n)
            f = np.array(force())
            fl[:] = 0.98 * fl + 0.02 * f
            # slow integral control of the total squeeze; both sides move in alike
            e = F - fl.mean()
            v = np.clip(e * 0.004, -0.05, 0.05)
            for i in (0, 1):
                gap[i] = min(gap[i] - v * m.opt.timestep, r + 0.03)
            goals()
            mujoco.mj_step(m, d)
            if see:
                see(m, d)

    step(1500)
    sm = lambda u: u * u * (3 - 2 * u)
    res = {}

    def rel():
        Rb = d.xmat[b].reshape(3, 3)
        return float(np.degrees(np.arccos(np.clip((R[:, 2] @ Rb[:, 2]), -1, 1)))), float(np.linalg.norm(d.xpos[b] - base) * 1000)

    step(600, lambda u: (np.array([0, 0, 0.3 * sm(u)]), np.eye(3)))
    step(200)
    res["lift"] = rel()
    m.geom("counter").contype = 0
    keep = m.opt.gravity.copy()
    w = 0
    for v in (Y, -Y, X, -X):
        m.opt.gravity[:] = keep + acc * 9.81 * v
        step(200)
        w = max(w, rel()[1], rel()[0])
        m.opt.gravity[:] = keep
        step(150)
    res["shake"] = rel()
    step(1500, lambda u: (np.array([0, 0, 0.3]), g.rot_about(X, np.pi * sm(u))))
    step(300)
    res["over"] = rel()
    res["ok"] = {k: bool(v[0] < 25 and v[1] < 30) for k, v in res.items()}
    return res


def job(j):
    try:
        return j, trial(j[0], PADS[j[1]], *j[2:])
    except Exception as e:  # one unstable run shouldn't end the table
        return j, repr(e)


def squeeze():
    PADS.update({"finger sides 16x50 mm": [0.004, 0.008, 0.025], "pad 50x50": [0.004, 0.025, 0.025], "pad 80x50": [0.004, 0.04, 0.025]})
    jobs = [(b, p, mu, F, zf) for p in PADS for b in P.BOWLS for mu in (1.5, 0.8, 0.4) for F in (5, 10, 20) for zf in (0.75,)]
    with Pool(2) as po:
        out = po.map(job, jobs)
    T = collections.defaultdict(list)
    for j, r in out:
        T[j[1], j[2], j[3]].append("".join("Y" if r["ok"][k] else "-" for k in ("lift", "shake", "over")) if isinstance(r, dict) else r)
    for k, v in T.items():
        print(k, v)


def clip(path, bowl="bowl_white", mu=0.8, F=10, every=40):
    import clips

    frames, n, r = [], 0, None

    def see(m, d):
        nonlocal n, r
        if r is None:
            r = mujoco.Renderer(m, 315, 420)
            m.geom_rgba[m.geom("pada").id] = m.geom_rgba[m.geom("padb").id] = (0.95, 0.5, 0.1, 1)
        if n % every == 0:
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0, 0, 0.2), 0.62, 60, -14
            r.update_scene(d, cam)
            frames.append(r.render().copy())
        n += 1

    print(trial(bowl, [0.004, 0.025, 0.025], mu, F, 0.75, see=see))
    clips.save(frames, path, 12.5)


def reach(robot, LIM):
    import robot_bowls as rb

    fs, al, scene = rb.fs, rb.al, rb.scene
    env, sh = rb.build(robot, "bowl_white", 0, [(180, 0, 0.0, 0.0)], "stock", False)
    m, d = env.model, env.data
    ctrl = al.Controller(m, d)

    # rack choice
    def rack(side):
        for s in ("upper", "lower"):
            d.qpos[m.joint(f"{s}_rack_slide").qposadr[0]] = scene.RACK_OUT_Q if s == side else 0.0
        mujoco.mj_forward(m, d)
        return d.xpos[m.body(f"{side}_rack").id].copy()

    ru = rack("upper")
    rl = rack("lower")
    spots = {
        "counter upright": np.array([al.STAGE[0], 0.12, scene.COUNTER_Z + 0.055]),
        "upper rack": ru + [0, 0, 0.05],
        "lower rack": rl + [0, 0, 0.07],
        "shelf 1.55": np.array([al.STAGE[0], 0.22, 1.60]),
    }
    r = 0.086
    d2 = mujoco.MjData(m)
    c2 = al.Controller(m, d2)
    touch = g.FINGERS["r"] + g.FINGERS["l"]
    rng = np.random.default_rng(0)

    def hand(n, a, face):
        """TCP frame: approach a, pressing normal n (towards the bowl) on a side of the closed fingers."""
        if face == "side":
            x = n
            R = np.c_[x, np.cross(a, x), a]
            off = 0.014
        else:
            y = n
            R = np.c_[np.cross(y, a), y, a]
            off = 0.018
        return R, off

    res = collections.defaultdict(lambda: [0, 0, 0, []])
    for name, c in spots.items():
        if "rack" in name:
            rack(name.split()[0])
        t1 = time.time()
        while time.time() - t1 < LIM / len(spots):
            h = rng.uniform(-np.pi, np.pi)
            n = np.array([np.cos(h), np.sin(h), 0])
            t = np.cross(Z, n)
            # each hand leans anywhere in the plane across n, from level to straight down; and may also splay outwards
            R = {}
            pos = {}
            low = rng.uniform(0.2, 1.0) if "rack" in name else rng.uniform(-0.1, 1.0)
            for s, sg in (("r", 1), ("l", -1)):
                e = np.arcsin(np.clip(rng.uniform(low - 0.3, low + 0.3), -0.2, 1))
                a = -np.sin(e) * Z + np.cos(e) * t * (1 if rng.random() < 0.5 else -1)
                face = rng.choice(["side", "back"])
                nn = -sg * n
                if face == "side" and rng.random() < 0.5:
                    RR, off = hand(-nn, a, face)
                elif face == "back" and rng.random() < 0.5:
                    RR, off = hand(-nn, a, face)
                else:
                    RR, off = hand(nn, a, face)
                R[s] = RR
                pos[s] = c + sg * n * (r + off)
            k = res[name]
            k[0] += 1
            d2.qpos[:] = d.qpos
            fs.S = "r"
            b, err, good = fs.base_arm_ik(c2, d2, pos["r"], R["r"], rng, iters=60, anywhere="rack" in name)
            if err > 0.01 or al.chassis_blocked(*b[:3]):
                continue
            k[1] += 1
            q, err = c2.ik_pose("l", pos["l"], R["l"], iters=100)
            if err > 0.01:
                continue
            d2.qpos[c2.qadr["l"]] = q
            mujoco.mj_forward(m, d2)
            if g.robot_collisions(m, d2, [], touch_ok=touch, self_collide=True):
                k[3].append("clash")
                continue
            k[2] += 1
            # force each arm can press with, after holding itself up
            F = []
            for s, sg in (("r", 1), ("l", -1)):
                J = np.zeros((3, m.nv))
                mujoco.mj_jacSite(m, d2, J, None, m.site(f"{s}_tcp").id)
                dof = ctrl.dadr[s]
                lim = np.array([m.jnt_actfrcrange[j][1] for j in ctrl.jids[s]])
                tau = J[:, dof].T @ (-sg * n)
                bias = d2.qfrc_bias[dof] - 0 * tau
                F.append(float(np.min(np.where(abs(tau) > 1e-3, (lim - abs(d2.qfrc_bias[dof] - m.dof_armature[dof] * 0)) / np.maximum(abs(tau), 1e-3), 1e3))))
            k[3].append(("F", round(min(F), 1)))
        v = res[name]
        Fs = sorted(x[1] for x in v[3] if x != "clash")
        print(
            robot,
            name,
            c.round(2),
            "tries",
            v[0],
            "right ok",
            v[1],
            "both ok",
            v[2],
            "clash",
            v[3].count("clash"),
            "press N",
            Fs[:3],
            Fs[len(Fs) // 2] if Fs else None,
            Fs[-3:],
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reach", metavar="ROBOT")
    ap.add_argument("--clip", metavar="OUT.webp", help="draw one squeeze: lift, shake, turn over")
    ap.add_argument("--seconds", type=float, default=240)
    a = ap.parse_args()
    clip(a.clip) if a.clip else reach(a.reach, a.seconds) if a.reach else squeeze()
