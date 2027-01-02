"""The robot picks a loose thing up off the floor of a house and sets it down where it is out of the way, with physics.

    python sim/houses/set_aside.py JOB.pkl           # called by SimBase.set_aside; writes JOB.json

The houses are far too heavy to run with physics, so the floor round the thing is built again for this: walls and furniture as
boxes from the house's own heights (5 cm cells), and the thing itself from its model as a body that can move. The skills are those
that clear a floor for the vacuum (homebot/skills/tidy.py), by camera (homebot/loose.py): the robot finds the thing in its own
pictures and works the grasp out from what they show. It hasn't got the thing on any list.

Not real: the head has the floor-clearing chore's camera pair here instead of the OAK-D, cloth has the model's real shape but is stiff, a thing's weight is a guess from its size, the floor is plain, and the
robot knows the furniture round it exactly.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
if __name__ == "__main__":
    os.environ.pop("HOMEBOT_HEAD", None)  # robot/vision/floor.py is made for the pictures of the default camera pair, not for the OAK-D's
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (REPO, REPO / "robot", REPO / "robot/mapping") if str(p) not in sys.path]
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from clear_way import places  # noqa: E402

CELL = 0.05
AROUND = 2.6  # m of house on each side of the thing
ROOM = 1.9  # m of it that the robot may use


def hulls(m, d, body):
    """Convex pieces [(n, 3)] of what is drawn of a body, in the house, their volumes and colours."""
    from scipy.spatial import ConvexHull

    ids = {body}
    for b in range(body + 1, m.nbody):
        if m.body_parentid[b] in ids:
            ids.add(b)
    out = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in ids or m.geom_rgba[g][3] == 0:
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i]: m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * m.geom_size[g]
        else:
            continue
        v = np.asarray(v, float) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        parts = [v]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            a, n = m.mesh_faceadr[i], m.mesh_facenum[i]
            parts = split(v, m.mesh_face[a: a + n])
        mat, c = m.geom_matid[g], m.geom_rgba[g][:3]
        if mat >= 0:
            c = m.mat_rgba[mat][:3]
            t = next((int(x) for x in m.mat_texid[mat] if x >= 0), -1)
            if t >= 0 and m.tex_nchannel[t] >= 3:
                n = m.tex_height[t] * m.tex_width[t] * m.tex_nchannel[t]
                c = c * m.tex_data[m.tex_adr[t]: m.tex_adr[t] + n].reshape(-1, m.tex_nchannel[t])[:, :3].mean(0) / 255
        for v in parts:
            try:
                h = ConvexHull(v)
            except Exception:  # flat: nothing to hold
                continue
            # points all over it, not only its corners: that is how the skills' bookkeeping knows a thing by where it lies
            k = 600 if len(parts) == 1 else 60
            rng, tri = np.random.default_rng(0), v[h.simplices]
            area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            j = rng.choice(len(tri), k, p=area / area.sum())
            w = rng.dirichlet((1, 1, 1), k)
            out.append((np.vstack([v[h.vertices], (tri[j] * w[..., None]).sum(1)]), h.volume, np.asarray(c, float)))
    return out


def split(v, faces, cell=0.03, thick=0.002):
    """A mesh cut into columns of `cell` on the floor plan, each to be one convex piece: as a single one, a loop of cord would be a plate and
    a crumpled garment a smooth mound, with nothing to hold. Left whole if that makes little difference."""
    from scipy.spatial import ConvexHull

    tri = v[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    lo, hi = v.min(0), v.max(0)
    try:
        whole = ConvexHull(v).volume
    except Exception:
        return [v]
    cell = max(cell, float((hi - lo)[:2].max()) / 16)  # a hundred pieces or so: each costs time
    n, rng = 20000, np.random.default_rng(0)
    w = rng.dirichlet((1, 1, 1), n)
    p = (tri[rng.choice(len(tri), n, p=area / area.sum())] * w[..., None]).sum(1)
    ij = np.floor((p[:, :2] - lo[:2]) / cell).astype(int)
    out, total = [], 0.0
    for k in np.unique(ij, axis=0):
        q = p[(ij == k).all(1)]
        if len(q) < 8:
            continue
        q = np.vstack([q, q + [0, 0, thick]])
        h = ConvexHull(q)
        out.append(q[h.vertices])
        total += h.volume
    return out if total < 0.7 * whole else [v]


def blocks(height, x0, y0, mid, clear):
    """Boxes (centre, half) for what stands within AROUND of mid. clear: (lo, hi) of the thing's own outline, left out."""
    ny, nx = height.shape
    gx, gy = x0 + (np.arange(nx) + 0.5) * CELL, y0 + (np.arange(ny) + 0.5) * CELL
    ix, iy = np.flatnonzero(np.abs(gx - mid[0]) < AROUND), np.flatnonzero(np.abs(gy - mid[1]) < AROUND)
    H = np.ceil(np.minimum(height[np.ix_(iy, ix)], 1.6) / 0.02) * 0.02
    H[height[np.ix_(iy, ix)] < 0.004] = 0
    X, Y = np.meshgrid(gx[ix], gy[iy])
    own = (X > clear[0][0] - 0.05) & (X < clear[1][0] + 0.05) & (Y > clear[0][1] - 0.05) & (Y < clear[1][1] + 0.05)
    H[own & (H < clear[1][2] + 0.05)] = 0
    out, left = [], H > 0
    while left.any():
        j, i = np.unravel_index(np.argmax(left), left.shape)
        z = H[j, i]
        same = left & (H == z)
        a = i
        while a + 1 < same.shape[1] and same[j, a + 1]:
            a += 1
        b = j
        while b + 1 < same.shape[0] and same[b + 1, i: a + 1].all():
            b += 1
        left[j: b + 1, i: a + 1] = False
        half = np.array([(a - i + 1) * CELL / 2, (b - j + 1) * CELL / 2, z / 2])
        out.append((np.array([gx[ix[i]] - CELL / 2 + half[0], gy[iy[j]] - CELL / 2 + half[1], z / 2]), half))
    return out


def scene(boxes, pieces, mid):
    """The XML, with the thing's middle at the origin."""
    from homebot.simple_env import OPTION

    v = lambda a: " ".join(f"{x:.4f}" for x in np.ravel(a))  # noqa: E731
    o = np.array([mid[0], mid[1], 0.0])
    low = min(p[:, 2].min() for p, *_ in pieces)
    vol = sum(q for _, q, _ in pieces)
    kg = float(np.clip(150 * vol, 0.03, 0.8))
    mesh = "".join(f'<mesh name="t{i}" vertex="{v(p - o - [0, 0, low])}"/>' for i, (p, *_) in enumerate(pieces))
    thing = "".join(f'<geom name="thing_{i}" type="mesh" mesh="t{i}" mass="{kg * q / vol:.5f}" rgba="{v(c)} 1" condim="4" friction="0.8 0.01 0.001"/>'
                    for i, (_, q, c) in enumerate(pieces))
    walls = "".join(f'<body name="b{i}" pos="{v(c - o)}"><geom type="box" size="{v(h)}" rgba="{"0.93 0.92 0.88" if h[2] > 0.6 else "0.5 0.42 0.36"} 1"/></body>'
                    for i, (c, h) in enumerate(boxes))
    return f"""<mujoco model="aside">{OPTION}
<visual><global offwidth="1920" offheight="1080"/><quality shadowsize="2048"/><headlight ambient="0.4 0.4 0.4" diffuse="0.35 0.35 0.35" specular="0 0 0"/></visual>
<asset>{mesh}</asset><worldbody><light pos="0 0 3.5" dir="0 0 -1" diffuse="0.5 0.5 0.5" castshadow="false"/>
<geom name="floor" type="plane" size="6 6 0.1" rgba="0.72 0.62 0.5 1" friction="0.8 0.005 0.0001"/>
<camera name="overview" pos="-1.6 -1.9 2.6" xyaxes="0.76 -0.65 0 0.45 0.53 0.72" fovy="60"/>
{walls}<body name="thing" pos="0 0 0.002"><freejoint name="thing_free"/>{thing}</body></worldbody></mujoco>""", kg


def quick(Navigator, boxes, o):
    """A Navigator that asks for the full shapes only where the robot's outermost reach comes near something: on open floor it needn't."""
    lo, hi = np.array([c - h for c, h in boxes])[:, :2] - o[:2], np.array([c + h for c, h in boxes])[:, :2] - o[:2]

    class Quick(Navigator):
        def _search(self):
            r = self._r
            m, d = r.m, r.d
            own = np.array([m.body_rootid[b] == m.body("base_link").id for b in m.geom_bodyid]) | np.isin(m.geom_bodyid, [m.body(b).id for b in self._carried])
            solid = own & ((m.geom_contype > 0) | (m.geom_conaffinity > 0))
            self._reach = float((np.hypot(*(d.geom_xpos[solid][:, :2] - self._s[:2]).T) + m.geom_rbound[solid]).max())
            thing = [] if "thing" in self._carried else [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "thing"]
            self._round = np.array([[*d.geom_xpos[g][:2], m.geom_rbound[g]] for g in thing]).reshape(-1, 3)
            super()._search()

        def _ok(self, p):
            k = self._key(p)
            if k not in self._seen and self._reach:
                q = np.array(p[:2])
                near = np.hypot(*np.maximum(np.maximum(lo - q, q - hi), 0).T).min()
                if len(self._round):
                    near = min(near, (np.hypot(*(self._round[:, :2] - q).T) - self._round[:, 2]).min())
                if near > self._reach + 0.1:
                    self._near[k], self._seen[k] = self.room or 0.1, True
            return super()._ok(p)

        _reach = None

    return Quick


def run(job, run_dir=None):
    """job: robot, start (x, y, yaw), boxes, pieces, mid, floor (n, 2) the cells it may be set down on, seen_at (x, y), seed."""
    from homebot.core import SkillResult
    from homebot.loose import eyes_for
    from homebot.nav import Navigator
    from homebot.simple_env import SimpleEnv, make_context
    from homebot.skills import tidy

    import self_check  # the one that Controller notes in, not a second copy

    t0 = time.time()
    xml, kg = scene(job["boxes"], job["pieces"], job["mid"])
    o = np.array([*job["mid"][:2], 0.0])
    env = SimpleEnv(xml, start=tuple(np.asarray(job["start"]) - o), robot=job["robot"], seed=job.get("seed", 0), eyes=True)
    env.robot.navigator = quick(Navigator, job["boxes"], o)(bounds=(-ROOM, ROOM, -ROOM, ROOM))
    entry = {"id": "thing", "name": "something on the floor", "kind": "loose", "home": None, "sim_body": "thing", "uses": ["unknown"],
             "location": {"frame": "world", "known": False}}
    ctx = make_context(env, [entry], run_dir, cameras=("overview",), video_cams=("overview",), tracked=["thing"], loose=["thing"],
                       contact_bodies={"left": ["thing"], "right": ["thing"]})
    ctx.memory["catalogue"] = {}
    env.robot.wait(1.0)
    was = ctx.truth.pose("thing")
    E = eyes_for(ctx)
    place = E._place

    def not_flat(i, t):
        """Too far off for depth to show how high it is: a few cm, rather than nothing to hold. The fingers go down to the floor for either."""
        if not t.deep:
            t.top = np.c_[t.top[:, :2], np.maximum(t.top[:, 2], t.base + 0.03)]
        place(i, t)

    E._place = not_flat
    at = [*(np.asarray(job["seen_at"]) - o[:2]), 0.02]  # where the map has it: no need to look for it all over the floor
    if not E.note(E.take(at)):
        E.note(E.view(np.array(at))[0])
    print(f"seen: {ctx.world.known('thing')}, {time.time() - t0:.0f} s", flush=True)
    res = tidy.pick_up(ctx, "thing")
    print(f"pick-up: {res.failure or 'done'}, {time.time() - t0:.0f} s", flush=True)
    out = {"picked": bool(res.ok), "why": res.failure, "grasps": res.outputs.get("grasps"), "kg": round(kg, 3)}
    if res.ok:
        P = ctx.world.surface_points("thing")[:, :2]
        goals = [(x, y, 0.0, t) for x, y, t in places(np.asarray(job["floor"]) - o[:2], P - P.mean(0), at[:2], good=job.get("good", np.zeros((0, 2))) - o[:2])]
        out["places"] = len(goals)
        fail = tidy._put(ctx, "thing", goals, 0.15, 0.004, "out of the way") if goals else SkillResult(False, failure="nowhere big enough to put it")
        out |= {"put": fail is None, "why": fail and fail.failure}
        if fail and tidy._held(ctx, "thing"):
            fail = tidy.put_down_nearby(ctx, "thing")
            out["dropped_nearby"] = bool(fail.ok)
        env.robot.wait(1.0)
    p, R = ctx.truth.pose("thing")
    low = min(q[:, 2].min() for q, *_ in job["pieces"])
    # the move that the thing has made, for putting it there in the house: x -> turn @ (x - from) + to
    out |= {"turn": R.tolist(), "from": [*o[:2].tolist(), float(low)], "to": (p + o).tolist(), "moved_m": round(float(np.hypot(*(p - was[0])[:2])), 2),
            "base": [round(float(env.data.qpos[env.model.joint(j).qposadr[0]] + q), 4) for j, q in zip(("base_x", "base_y", "base_yaw"), o)],
            "simulated_s": round(float(env.data.time)), "took_s": round(time.time() - t0)}
    out["touched_itself"] = self_check.judge({"ok": True}, step="setting a thing aside").get("touched_itself")
    if ctx.rec:
        ctx.rec.finish()
    return out


def job_for(h, body, start, floor, seen_at=None, seed=0, good=()):
    p = hulls(h.m, h.d, body)
    a = np.vstack([q for q, *_ in p])
    lo, hi = a.min(0), a.max(0)
    mid = (lo + hi) / 2
    return dict(robot=h.robot, start=list(map(float, start)), mid=mid, seen_at=mid[:2] if seen_at is None else seen_at, pieces=p, seed=seed, floor=np.asarray(floor, float), good=np.asarray(good, float).reshape(-1, 2),
                boxes=blocks(h.truth.height, h.truth.x0, h.truth.y0, mid, (lo, hi)))


if __name__ == "__main__":
    f = Path(sys.argv[1])
    got = run(pickle.loads(f.read_bytes()), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    f.with_suffix(".json").write_text(json.dumps(got, indent=1, default=str))
    print(json.dumps(got, default=str))
