"""Run a homebot task in any MuJoCo scene XML, with either robot.

A scene is: some XML, a list of floor outlines the base must stay off, and the things in
it added to the house tool list (`extra_items`, same fields as data/house_tools.yaml).

    env = SimpleEnv(xml, start=(0, -1, 1.57), footprints=[Rect((x, y), (hx, hy), yaw)])
    ctx = make_context(env, items, run_dir, cameras=("overview",), tracked=("pitcher",))
    # in the scene's file: setup(seed, run_dir) -> (ctx, env, ctx.rec), CHECKS (common_checks() and
    # your own) and PROXIES; then add the file to SCENE_FILES in homebot/scenes.py

The scene XML should hold OPTION (below) and should not put anything at the robot's start.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import mujoco
import numpy as np

from .core import Check, Context
from .robot import AhaRobotSim, attach_aharobot, set_home
from .tooldb import ToolDB

# implicitfast: or the base drifts. noslip 10: or held things creep out of closed fingers.
OPTION = '<option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="10"/>'
CHASSIS = ((-0.583, 0.069), (-0.276, 0.276))  # base outline in its own frame (aharobot.xml base_chassis)


@dataclass
class Rect:
    """A rectangle on the floor: centre, half sizes, turn about the vertical (rad)."""

    xy: tuple
    half: tuple
    yaw: float = 0.0


def rects_overlap(a: Rect, b: Rect, margin: float = 0.0) -> bool:
    dx, dy = b.xy[0] - a.xy[0], b.xy[1] - a.xy[1]
    ua, va, ub, vb = math.cos(a.yaw), math.sin(a.yaw), math.cos(b.yaw), math.sin(b.yaw)
    c, s = abs(ua * ub + va * vb), abs(ua * vb - va * ub)
    (ax, ay), (bx, by) = a.half, (b.half[0] + margin, b.half[1] + margin)
    return not (abs(dx * ua + dy * va) > ax + bx * c + by * s or abs(-dx * va + dy * ua) > ay + bx * s + by * c
                or abs(dx * ub + dy * vb) > bx + ax * c + ay * s or abs(-dx * vb + dy * ub) > by + ax * s + ay * c)


def chassis_rect(x, y, yaw) -> Rect:
    (x0, x1), (y0, y1) = CHASSIS
    cx, cy, c, s = (x0 + x1) / 2, (y0 + y1) / 2, math.cos(yaw), math.sin(yaw)
    return Rect((x + c * cx - s * cy, y + s * cx + c * cy), ((x1 - x0) / 2, (y1 - y0) / 2), yaw)


class SimpleEnv:
    """The scene with the robot in it. `hooks` run after every physics step; `props` is a
    place for things that simulate themselves (water, a cat) so checks can find them."""

    def __init__(self, scene_xml: str, start=(0.0, 0.0, 0.0), footprints=(), robot: str | None = None, seed=0,
                 margin: float = 0.03, keep_out=None, robot_parts=(), eyes: bool | None = None):
        self.robot_name = robot = robot or os.environ.get("HOMEBOT_ROBOT") or "stock"
        self.seed, self.footprints = seed, list(footprints)
        self.model = attach_aharobot(scene_xml, robot=robot, robot_parts=robot_parts)
        self.data = mujoco.MjData(self.model)
        set_home(self.model, self.data, start, robot)
        self.hooks, self.props = [], {}

        def blocked(x, y, yaw):
            me = chassis_rect(x, y, yaw)
            return any(rects_overlap(me, f() if callable(f) else f, margin) for f in self.footprints) or bool(keep_out and keep_out(x, y, yaw))

        # eyes: the robot runs on what it believes, see eyes.py. model and data stay the real scene
        from . import eyes as _eyes

        self.belief = None
        m, d = self.model, self.data
        if _eyes.wanted() if eyes is None else eyes:
            mujoco.mj_forward(m, d)
            self.belief = _eyes.HomeBelief(m, d, seed=seed or 0)
            m, d = self.belief.bm, self.belief.bd
        self.robot = AhaRobotSim(m, d, on_step=self._on_step, keep_out=blocked)

    def _on_step(self, m, d):
        for h in self.hooks:  # always on the real scene: with eyes, m and d are what the robot believes
            h(self.model, self.data)

    def body_pose(self, name):
        b = self.model.body(name).id
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()


def _geom_points(m, i, n, rng) -> np.ndarray:
    """n points on the surface of geom i, in its own frame (meshes: their vertices)."""
    T, t, s = mujoco.mjtGeom, m.geom_type[i], m.geom_size[i]
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    if t == T.mjGEOM_SPHERE:
        return u * s[0]
    if t == T.mjGEOM_ELLIPSOID:
        return u * s
    if t == T.mjGEOM_CAPSULE:
        return u * s[0] + np.c_[np.zeros((n, 2)), rng.uniform(-s[1], s[1], n)]
    if t == T.mjGEOM_CYLINDER:
        a, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(-1, 1, n)
        r = np.where(np.arange(n) % 3 == 0, np.sqrt(rng.uniform(0, 1, n)), 1.0)
        z = np.where(r < 1, np.sign(z), z)
        return np.c_[s[0] * r * np.cos(a), s[0] * r * np.sin(a), s[1] * z]
    if t == T.mjGEOM_BOX:
        n *= 4  # flat faces, whose edges matter for where to grip
        p = rng.uniform(-1, 1, (n, 3))
        area = np.sqrt([s[1] * s[2], s[0] * s[2], s[0] * s[1]])  # more than their share on narrow faces
        k = rng.choice(3, n, p=area / area.sum())
        p[np.arange(n), k] = np.sign(p[np.arange(n), k])
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        return np.r_[p, corners] * s
    if t == T.mjGEOM_MESH:
        k = m.geom_dataid[i]
        return m.mesh_vert[m.mesh_vertadr[k]: m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
    return np.zeros((0, 3))


class SimpleWorld:
    """Where things are, by house tool id (its `sim_body`) or by body name. Simulator truth;
    on the real robot these answers come from cameras."""

    def __init__(self, env: SimpleEnv, tools: ToolDB, loose=()):
        self.env, self.m, self.d, self.tools, self._loose = env, env.model, env.data, tools, tuple(loose)

    def body(self, item: str) -> str:
        it = self.tools.items.get(item)
        return it.get("sim_body", item) if it else item

    def bodies(self, item: str) -> list[str]:
        """The item's body and everything attached below it (nothing if this scene hasn't got it)."""
        root = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, self.body(item))
        if root < 0:
            return []
        out = []
        for b in range(self.m.nbody):
            p = b
            while p not in (0, root):
                p = self.m.body_parentid[p]
            if p == root:
                out.append(self.m.body(b).name)
        return [n for n in out if n]

    def loose_objects(self) -> list[str]:
        return list(self._loose)

    def pose(self, item: str):
        return self.env.body_pose(self.body(item))

    def surface_points(self, item: str, per_geom: int = 160) -> np.ndarray:
        """Points (n, 3) all over the item's surface, in the world, as it lies now. Stands in
        for a depth camera's view of it (which would only see the near side)."""
        if not hasattr(self, "_shape"):
            self._shape = {}
        rng = np.random.default_rng(0)
        out = []
        for name in self.bodies(item):
            b = self.m.body(name)
            for i in range(b.geomadr[0], b.geomadr[0] + b.geomnum[0]) if b.geomnum[0] else ():
                if i not in self._shape:
                    self._shape[i] = _geom_points(self.m, i, per_geom, rng)
                out.append(self._shape[i] @ self.d.geom_xmat[i].reshape(3, 3).T + self.d.geom_xpos[i])
        return np.concatenate(out)

    def container_opening(self, item: str):
        p, R = self.pose(item)
        o = self.tools.get(item)["opening"]
        return p + R @ np.array(o["center"], float), np.array(o["half_size"], float), R

    def over_opening(self, point, container: str):
        c, hs, R = self.container_opening(container)
        loc = (R.T @ (np.asarray(point, float) - c))[:2]
        return bool(np.all(np.abs(loc) < hs)), loc

    def inside(self, body: str, container: str) -> bool:
        """In the space between the container's floor and its opening (2 cm of heap allowed)."""
        p = self.d.xpos[self.m.body(self.body(body)).id]
        c, hs, R = self.container_opening(container)
        loc = R.T @ (p - c)
        depth = float((R.T @ (c - self.pose(container)[0]))[2])
        if self.tools.get(container)["opening"].get("round"):
            loc[:2] = [np.hypot(*loc[:2]), 0.0]
        return bool(np.all(np.abs(loc[:2]) < hs) and -depth - 0.005 < loc[2] < 0.02)

    def _ids(self, item):
        return {self.m.body(n).id for n in self.bodies(item)}

    def touching(self, a: str, b: str) -> bool:
        A, B = self._ids(a), self._ids(b)
        for c in self.d.contact[: self.d.ncon]:
            x, y = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if c.dist < 0.001 and ((x in A and y in B) or (y in A and x in B)):
                return True
        return False

    def resting_on(self, item: str) -> list[str]:
        """Loose objects in or on an item."""
        if not self._loose:
            return []
        if self.tools.items.get(item, {}).get("opening"):
            return [n for n in self._loose if self.inside(n, item)]
        return [n for n in self._loose if self.touching(n, item)]


def make_context(env: SimpleEnv, items=(), run_dir=None, cameras=("overview",), video_cams=("overview",), tracked=(),
                 contact_bodies=None, loose=(), layout=None, devices=None) -> Context:
    """Context for a run. `items` are house tool entries for this scene (they replace
    entries with the same id for this run only). ctx.rec is None without a run_dir."""
    from .recorder import Recorder

    tools = ToolDB()
    for it in items:
        tools.items[it["id"]] = it
    world = truth = SimpleWorld(env, tools, loose)
    if env.belief is not None:
        from .eyes import SeenWorld

        world = SeenWorld(env, tools, loose, seed=env.seed or 0)
        for i in list(tools.items):  # things aren't quite where they were last seen; unknown ones are nowhere yet
            k = world._nth(i)
            if k is not None and k not in env.belief.child:
                (world.mislay if tools.items[i].get("location", {}).get("known") and i not in loose else world.forget)(i)
    rec = None
    if run_dir is not None:
        rec = Recorder(run_dir, env, cameras=cameras, video_cams=video_cams, tracked=tracked, contact_bodies=contact_bodies)
    ctx = Context(env.robot, world, tools, rec, devices=devices or {}, truth=truth)
    ctx.memory["env"], ctx.memory["layout"] = env, layout
    return ctx


def at_home_check(name: str, item: str, limit: float = 0.05):
    """A final check that an item is standing within `limit` of its place in the tool list."""

    def fn(ctx):
        p, R = ctx.world.pose(item)
        e = float(np.linalg.norm(p - np.array(ctx.tools.get(item)["location"]["pos"], float)))
        return Check(name, e < limit and R[2, 2] > 0.98, {"distance_m": round(e, 3), "upright": round(float(R[2, 2]), 3)},
                     limit, "sim_state", f"{item} standing upright in its place", real_robot="head camera finds it there")

    return fn


def common_checks() -> dict:
    """The final checks about the robot itself, for any scene."""
    from .scenes import _no_self_contact, _no_stray_contact

    return {"no_self_contact": _no_self_contact, "no_stray_contact": _no_stray_contact}
