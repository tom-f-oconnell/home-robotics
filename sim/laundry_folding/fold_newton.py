"""AhaRobot folding cloth in Newton (VBD cloth solver), driven by a scripted trajectory.

The robot is moved kinematically along joint trajectories planned with MuJoCo IK
(robot/aharobot/aharobot_utils.py); the cloth is simulated by Newton's VBD solver with
self-contact, the same coupling Newton's own `cloth_franka` example uses. Like that
example it runs in centimetres, which VBD handles better.

    # towel fold, a few seconds of sim, CPU is fine for a smoke test
    python sim/laundry_folding/fold_newton.py --garment towel --device cpu --out towel.npz
    # T-shirt (Newton's unisex_shirt asset), needs a GPU to be practical
    python sim/laundry_folding/fold_newton.py --garment shirt --device cuda:0 --out shirt.npz
    # render either to PNG frames / MP4 with MuJoCo
    python sim/laundry_folding/render_npz.py towel.npz

The output .npz holds per-frame robot joint positions (MuJoCo order, metres/radians) and
cloth vertex positions (metres), plus the cloth triangles, so it can be replayed or used as
a demonstration.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse.csgraph
import warp as wp

import newton
import newton.examples
import newton.usd
from newton.solvers import SolverFeatherstone, SolverVBD

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "robot" / "aharobot"))
import aharobot_utils as au  # noqa: E402
import grasping as gr  # noqa: E402

# Fingers point down and open along world y (parallel to the towel's edges) for the whole
# fold. With only "pointing down" asked of IK, the wrist yaw drifted between keyframes,
# twisting the held cloth and opening the fingers into the fold at release.
HAND_R = gr.tcp_frame([0, 0, -1.0], [0, 1.0, 0])


def ik_hand(ctrl, side, pos, iters):
    return ctrl.ik_pose(side, np.asarray(pos, float), HAND_R, iters=iters)[0]

CM = 100.0  # metres -> centimetres

TABLE_TOP = 0.75  # m
TABLE = dict(x=(0.22, 0.82), y=(-0.40, 0.40))
FRICTION_EPSILON = 1.0  # cm/s below which friction gives way a little. Newton's default is 0.01, meant in m/s; with lengths in cm that is
# 0.1 mm/s, too fine for the solver's few iterations, and held cloth crept out of the fingers 15 times faster (grip_bench.py)
MU = None  # or (friction of cloth on cloth, of cloth on the table, of cloth on the fingers); default 0.25, 0.61, 0.61
# A fourth number: the fingers are grippy on their inner faces only (silicone pads), and everywhere else this. The
# simulation has one friction per finger, so it stands for the pads while the hand closes and is shut, and for the rest of
# the finger from the moment it opens: by then the cloth lies against the fingers' outsides and tips.


@wp.kernel
def compute_joint_qd(target_q: wp.array[float], current_q: wp.array[float], inv_dt: float, out_qd: wp.array[float]):
    i = wp.tid()
    out_qd[i] = (target_q[i] - current_q[i]) * inv_dt


# ---------------------------------------------------------------------------------------
# Choreography (planned in MuJoCo, metres)
# ---------------------------------------------------------------------------------------
GRIP_OPEN = 0.05
# "Closed" leaves an ~8 mm gap between the fingertips. VBD cloth particles have a 0.8 cm
# contact radius; squeezing to zero gap pushes the cloth out of the pinch instead of
# holding it (Newton's Franka example closes to a similar gap).
GRIP_CLOSED = 0.004
PULL_RING = 0.03  # m
FINGER_FORCE = 40.0  # N per finger, an estimate (robot/aharobot/README.md); only hold() uses it
GRIP_RELEASE = GRIP_OPEN  # open fully, then lift straight up (see towel_keyframes)


# The fingers reach this far beyond the TCP (the grasp point between the pads). With the
# hand pointing straight down, a TCP lower than this above the table puts the fingertips
# inside the table top, which nothing in the cloth simulation prevents: the robot is moved
# kinematically and collides only with the cloth.
FINGER_REACH = 0.015
# TCP height above the table at the pinch. 0.004 was used for every run up to 2026-12-29
# (fingertips 1.1 cm inside the table); the default now has them 1 mm above it.
GRASP_HEIGHT = FINGER_REACH + 0.001


def towel_keyframes(towel):
    """Fold a towel in half, near edge onto far edge, with both arms.

    Each keyframe: (duration s, right tcp xyz, left tcp xyz, gripper opening 0..0.06).
    """
    (x0, x1), (y0, y1) = towel
    z = TABLE_TOP + GRASP_HEIGHT
    gx = x0 + 0.015  # grab 1.5 cm in from the near edge
    ry, ly = y0 + 0.03, y1 - 0.03  # and 3 cm in from the sides
    hover = TABLE_TOP + 0.08
    fx = x1 - 0.015  # release just short of the far edge; the edge settles back ~2 cm as it drops
    lift_mid = TABLE_TOP + 0.14
    mid = 0.5 * (gx + fx)
    # let go just above the two folded layers (~2.4 cm): lower, the fingertips sink into
    # the cloth, it gets trapped around them and the lift pulls the fold back up
    rz = TABLE_TOP + 0.035
    return [
        (2.0, (gx, ry, hover), (gx, ly, hover), GRIP_OPEN),
        (1.5, (gx, ry, z), (gx, ly, z), GRIP_OPEN),
        (1.0, (gx, ry, z), (gx, ly, z), GRIP_CLOSED),  # pinch
        (1.5, (gx, ry, TABLE_TOP + 0.10), (gx, ly, TABLE_TOP + 0.10), GRIP_CLOSED),
        (2.0, (mid, ry, lift_mid), (mid, ly, lift_mid), GRIP_CLOSED),
        (2.0, (fx, ry, TABLE_TOP + 0.04), (fx, ly, TABLE_TOP + 0.04), GRIP_CLOSED),
        # release: lay the edge down, open (fingers open along the edge, so they don't
        # push into the fold), lift straight up clear of the cloth, only then move away.
        # Sliding back or lifting at an angle dragged the fold with the fingers.
        (1.0, (fx, ry, rz), (fx, ly, rz), GRIP_CLOSED),
        (0.8, (fx, ry, rz), (fx, ly, rz), GRIP_RELEASE),
        (2.0, (fx, ry, hover), (fx, ly, hover), GRIP_RELEASE),
        (1.5, (fx - 0.05, ry, hover), (fx - 0.05, ly, hover), GRIP_OPEN),
    ]


def plan_joint_trajectory(keyframes, fps):
    """IK each keyframe in MuJoCo, then interpolate in joint space at `fps`."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(au.SCENE_XML))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    ctrl = au.Controller(m, d)
    names = au.ARM_JOINTS["r"] + au.ARM_JOINTS["l"]
    qadr = [m.joint(n).qposadr[0] for n in names]
    # Start already at the first keyframe: the home pose has the grippers below table
    # height, and sweeping up from there through the table drags the cloth.
    d.qpos[m.joint("joint_r1").qposadr[0]] = d.qpos[m.joint("joint_l1").qposadr[0]] = 0.9
    for side, pos in (("r", keyframes[0][1]), ("l", keyframes[0][2])):
        d.qpos[ctrl.qadr[side]] = ik_hand(ctrl, side, pos, 400)
    q_prev = d.qpos[qadr].copy()
    g_prev = keyframes[0][3]
    p_prev = {"r": np.asarray(keyframes[0][1], float), "l": np.asarray(keyframes[0][2], float)}
    arm_traj, grip_traj = [], []
    worst = 0.0
    for dur, rpos, lpos, grip in keyframes:
        # Straight-line TCP paths: IK on waypoints every few frames (warm-started from the
        # previous one), joint interpolation in between. Plain joint interpolation between
        # keyframes swings these SCARA-style arms along arcs that sweep through the cloth.
        goal = {"r": np.asarray(rpos, float), "l": np.asarray(lpos, float)}
        n = max(1, int(round(dur * fps)))
        step = 3
        knots = sorted(set(list(range(step, n, step)) + [n]))
        f_prev, qk_prev = 0, q_prev
        for k in knots:
            a = 0.5 - 0.5 * np.cos(np.pi * k / n)
            q_k = []
            for side in "rl":
                pos = p_prev[side] + a * (goal[side] - p_prev[side])
                q = ik_hand(ctrl, side, pos, 60 if k < n else 400)
                d.qpos[ctrl.qadr[side]] = q
                q_k.append(q)
            mujoco.mj_kinematics(m, d)
            if k == n:
                for side in "rl":
                    worst = max(worst, float(np.linalg.norm(d.site(f"{side}_tcp").xpos - goal[side])))
            q_k = np.concatenate(q_k)
            for f in range(f_prev + 1, k + 1):
                b = (f - f_prev) / (k - f_prev)
                arm_traj.append(qk_prev + b * (q_k - qk_prev))
                ag = 0.5 - 0.5 * np.cos(np.pi * f / n)
                grip_traj.append(g_prev + ag * (grip - g_prev))
            f_prev, qk_prev = k, q_k
        q_prev, g_prev, p_prev = qk_prev, grip, goal
    print(f"planned {len(arm_traj)} frames; worst IK position error {worst * 1000:.1f} mm")
    return names, np.array(arm_traj), np.array(grip_traj), m


# ---------------------------------------------------------------------------------------
# Newton scene
# ---------------------------------------------------------------------------------------
@wp.kernel
def follow_hand(ids: wp.array[wp.int32], local: wp.array[wp.vec3], body: int, body_q: wp.array[wp.transform],
                target: wp.array[wp.vec3]):
    i = wp.tid()
    target[ids[i]] = wp.transform_point(body_q[body], local[i])


TABLE_SKIN = 0.001  # m
# The cloth solver's settings, chosen 2026-12-31 on pull_bench.py and layer_bench.py. Every run before that had 5, 1, 1 and 0.5:
# stretchy cloth, a grip that lost a stack at 0.1 to 1 N, and layers that passed through each other.
STRETCH = 1.0  # times the cloth's usual stretch stiffness (27 N/m for a sheet)
ITERATIONS = 20  # per substep; with too few, loaded cloth stretches further than its stiffness says and slips out of a grip
PRESS = 10.0  # times 1e4 (cloth) and 5e4 (fingers, table) of contact stiffness
# Keep the cloth's faces and edges out of the fingers too, not only its points. Without it the fingertips go through the cloth as they
# come down and close, and cloth stays threaded on them (2026-12-31). adult_fold.py turns it on; the doll-size routine
# still pinches from above, which doesn't work with it.
FACES = False
FACE_GAP = 0.2  # cm, with FACES: how far beyond CLOTH_RADIUS contacts are looked for. At 0.8, cloth that got 3 mm into a finger met all of its
# surface within 9 mm, pushing every way at once with hundreds of N, and stayed inside (edge_bench.py, 2026-12-31)
SHAPE_PRESS = 1.0  # times PRESS, for fingers and table only
CLOTH_RADIUS = 0.8  # cm: cloth is kept this far from fingers and table
IGNORE_RINGS = 2  # no contact between cloth this many mesh neighbours apart
IGNORE_NEAR = 0.2  # cm: nor between cloth closer than this in the starting shape, which is the distance at which layers push each other apart. At 0, where a
# garment's mesh has points closer than that, they pushed for ever and the cloth crept: a 7 cm patch at one hem of the trousers (36 such pairs of
# points) 2 mm every 0.6 s, and not at 0.2. Not more: at 0.5 it includes the other layer of a flat garment, which then goes through the first.


@wp.kernel
def out_of_table(lo: wp.vec3, hi: wp.vec3, skin: float, before: wp.array[wp.vec3], q: wp.array[wp.vec3],
                 qd: wp.array[wp.vec3], count: wp.array[int]):
    """Put a cloth point that got into the table back on the face it came in by (`before`: a substep ago), at rest."""
    i = wp.tid()
    p = q[i]
    if p[2] >= hi[2] or p[2] <= lo[2] or p[0] <= lo[0] or p[0] >= hi[0] or p[1] <= lo[1] or p[1] >= hi[1]:
        return
    b = before[i]
    top = hi[2] - p[2]
    side = wp.min(wp.min(p[0] - lo[0], hi[0] - p[0]), wp.min(p[1] - lo[1], hi[1] - p[1]))
    if b[2] >= hi[2] or (b[0] > lo[0] and b[0] < hi[0] and b[1] > lo[1] and b[1] < hi[1] and top <= side):
        p = wp.vec3(p[0], p[1], hi[2] + skin)
    elif p[0] - lo[0] <= side:
        p = wp.vec3(lo[0] - skin, p[1], p[2])
    elif hi[0] - p[0] <= side:
        p = wp.vec3(hi[0] + skin, p[1], p[2])
    elif p[1] - lo[1] <= side:
        p = wp.vec3(p[0], lo[1] - skin, p[2])
    else:
        p = wp.vec3(p[0], hi[1] + skin, p[2])
    q[i] = p
    qd[i] = wp.vec3(0.0, 0.0, 0.0)
    wp.atomic_add(count, 0, 1)


def in_table(cloth, table_x, table_y, deeper=0.002):
    """Cloth points (m) more than `deeper` inside the table, from any side: the table holds on to those."""
    (x0, x1), (y0, y1), e = table_x, table_y, deeper
    return np.flatnonzero((cloth[:, 2] < TABLE_TOP - e) & (cloth[:, 2] > 0) & (cloth[:, 0] > x0 + e) & (cloth[:, 0] < x1 - e)
                          & (cloth[:, 1] > y0 + e) & (cloth[:, 1] < y1 - e))


class FoldSim:
    def __init__(self, garment: str, device: str, substeps: int = 10, iterations: int | None = None, add_cloth=None):
        """garment: "towel", "shirt", or anything else with add_cloth(builder, cloth_params)
        adding the cloth itself (see fold_garment.py)."""
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.substeps = substeps
        self.sim_dt = self.frame_dt / substeps

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81 * CM))
        robot = newton.ModelBuilder()
        robot.add_urdf(
            str(au.ROBOT_URDF),
            xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
            floating=False,
            scale=CM,
            enable_self_collisions=False,
            hide_visuals=False,
            joint_damping_mode="passive",
        )
        builder.add_world(robot)
        self.joint_index = {}
        for j, label in enumerate(robot.joint_label):
            self.joint_index[label.split("/")[-1]] = robot.joint_q_start[j]
        self.prismatic = {n for n in self.joint_index if n[-1] in "1" and n.startswith("joint_") and n[-2] in "rl"}
        self.prismatic |= {n for n in self.joint_index if n.endswith(("7r", "7l"))}

        # table
        tx, ty = TABLE["x"], TABLE["y"]
        self.table_shape = builder.add_shape_box(
            -1,
            xform=wp.transform(
                (CM * 0.5 * (tx[0] + tx[1]), CM * 0.5 * (ty[0] + ty[1]), CM * TABLE_TOP / 2), wp.quat_identity()
            ),
            hx=CM * 0.5 * (tx[1] - tx[0]),
            hy=CM * 0.5 * (ty[1] - ty[0]),
            hz=CM * TABLE_TOP / 2,
            color=(0.55, 0.42, 0.3),
        )

        tri_ke, tri_ka, tri_kd = 1e4 * STRETCH, 1e4 * STRETCH, 1.5e-2
        bend_ke, bend_kd = 5.0, 0.5
        radius = CLOTH_RADIUS
        if garment == "towel":
            # 40 cm wide x 26 cm deep towel, 2 cm cells
            w, h, cell = 0.40, 0.26, 0.02
            nx, ny = int(round(h / cell)), int(round(w / cell))
            x0 = 0.27
            self.towel = ((x0, x0 + h), (-w / 2, w / 2))
            builder.add_cloth_grid(
                pos=wp.vec3(CM * x0, -CM * w / 2, CM * (TABLE_TOP + 0.01)),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0, 0.0, 0.0),
                dim_x=nx, dim_y=ny, cell_x=CM * cell, cell_y=CM * cell,
                mass=0.02 * (CM * cell) ** 2,
                tri_ke=tri_ke, tri_ka=tri_ka, tri_kd=tri_kd,
                edge_ke=bend_ke, edge_kd=bend_kd, particle_radius=radius,
            )
            self.keyframes = towel_keyframes(self.towel)
        elif garment == "shirt":
            from pxr import Usd

            stage = Usd.Stage.Open(newton.examples.get_asset("unisex_shirt.usd"))
            mesh = newton.usd.get_mesh(stage.GetPrimAtPath("/root/shirt"))
            pts = np.asarray(mesh.vertices, dtype=np.float32)
            # lay it flat-ish on the table in front of the robot; asset is in cm
            pts = pts - pts.mean(0)
            builder.add_cloth_mesh(
                vertices=[wp.vec3(p) for p in pts],
                indices=mesh.indices,
                rot=wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi / 2),
                pos=wp.vec3(CM * 0.45, 0.0, CM * (TABLE_TOP + 0.05)),
                vel=wp.vec3(0.0, 0.0, 0.0),
                density=0.02, scale=1.0,
                tri_ke=tri_ke, tri_ka=tri_ka, tri_kd=tri_kd,
                edge_ke=bend_ke, edge_kd=bend_kd, particle_radius=radius,
            )
            self.towel = None
            self.keyframes = None  # shirt choreography: settle only for now
        elif add_cloth is not None:
            add_cloth(builder, dict(tri_ke=tri_ke, tri_ka=tri_ka, tri_kd=tri_kd, edge_ke=bend_ke,
                                    edge_kd=bend_kd, particle_radius=radius))
            self.towel = None
            self.keyframes = None
        else:
            raise ValueError(garment)
        builder.color()
        builder.add_ground_plane()

        self.model = builder.finalize(device=device, requires_grad=False)
        self.model.soft_contact_ke = 1e4 * PRESS
        self.model.soft_contact_kd = 1e1
        self.model.soft_contact_mu = 0.25
        n_shapes = self.model.shape_count
        dev = self.model.device
        self.model.shape_material_ke = wp.array(np.full(n_shapes, 5e4 * PRESS * SHAPE_PRESS, np.float32), dtype=float, device=dev)
        self.model.shape_material_kd = wp.array(np.full(n_shapes, 5e1, np.float32), dtype=float, device=dev)
        self.model.shape_material_mu = wp.array(np.full(n_shapes, 1.5, np.float32), dtype=float, device=dev)

        if MU is not None:
            cloth, table, finger = (*MU, 0.375**0.5)[:3]
            self.model.soft_contact_mu = cloth  # against a shape: sqrt(this * the shape's)
            mu = np.full(n_shapes, finger**2 / cloth, np.float32)
            mu[self.table_shape] = table**2 / cloth
            self.model.shape_material_mu = wp.array(mu, dtype=float, device=dev)
        self.finger_shapes = {}  # hand ("r", "l") -> its fingers' shapes, if their friction changes with the opening
        if MU is not None and len(MU) > 3:
            for i, b in enumerate(self.model.shape_body.numpy()):
                link = self.model.body_label[b].split("/")[-1] if b >= 0 else ""
                if link.startswith("link_") and link.endswith(("7r", "7l")):
                    self.finger_shapes.setdefault(link[5], []).append(i)
            assert self.finger_shapes, "no fingers found"
            self.pads, self.gap = {}, {}  # per hand: do the pads count now; how far a finger was from the middle

        self.table_box = (wp.vec3(CM * tx[0], CM * ty[0], 0.0), wp.vec3(CM * tx[1], CM * ty[1], CM * TABLE_TOP))
        self.table_saves = wp.zeros(1, dtype=int, device=dev)  # how often a point had to be put back out of the table
        self.axes = {}  # see _opening()
        self.holds, self.flags0 = {}, None  # hand -> cloth points glued to it, see hold()
        self.tri, self.grips = None, {}  # what pull() needs
        self.pulled, self.torn_loose = {}, []  # hand -> hardest pull in this grip, N; hands that lost theirs
        self.hold_limit = (MU[0] if MU else 0.25) * FINGER_FORCE / 2
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.target_q = wp.zeros(self.model.joint_coord_count, dtype=float, device=dev)
        self.target_qd = wp.zeros_like(self.state_0.joint_qd)
        self.pipeline = self._pipeline()
        self.contacts = self.pipeline.contacts()
        self.robot_solver = SolverFeatherstone(self.model, update_mass_matrix_interval=substeps)
        self.model.edge_rest_angle.zero_()
        self.cloth_solver = SolverVBD(
            self.model,
            iterations=iterations or ITERATIONS,
            integrate_with_external_rigid_solver=True,
            friction_epsilon=FRICTION_EPSILON,
            particle_self_contact_margin=0.2,
            particle_self_contact_gap=0.0,
            particle_topological_contact_filter_threshold=IGNORE_RINGS,
            particle_rest_shape_contact_exclusion_radius=IGNORE_NEAR,
            particle_enable_self_contact=True,
            particle_vertex_contact_buffer_size=16,
            particle_edge_contact_buffer_size=20,
        )
        self.gravity_zero = wp.zeros(self.model.gravity.shape[0], dtype=wp.vec3, device=dev)
        self.gravity_earth = wp.full(self.model.gravity.shape[0], wp.vec3(0.0, 0.0, -9.81 * CM), dtype=wp.vec3, device=dev)

    def turn_table(self):
        """Put the table where TABLE says now."""
        (x0, x1), (y0, y1), m, i = TABLE["x"], TABLE["y"], self.model, self.table_shape
        half = CM * 0.5 * np.array([x1 - x0, y1 - y0, TABLE_TOP])
        for a, v in ((m.shape_scale, half), (m.shape_transform, [CM * (x0 + x1) / 2, CM * (y0 + y1) / 2, half[2], 0, 0, 0, 1]),
                     (m.shape_collision_radius, float(np.linalg.norm(half))), (m.shape_collision_aabb_lower, -half), (m.shape_collision_aabb_upper, half)):
            n = a.numpy().copy()
            n[i] = v
            a.assign(n)
        self.table_box = (wp.vec3(CM * x0, CM * y0, 0.0), wp.vec3(CM * x1, CM * y1, CM * TABLE_TOP))

    def set_robot_target(self, joint_values: dict[str, float]):
        q = self.state_0.joint_q.numpy().copy()
        for name, v in joint_values.items():
            q[self.joint_index[name]] = v * (CM if name in self.prismatic else 1.0)
        self.target_q.assign(q)
        for h in list(self.holds):  # a hand that opens lets go
            if abs(joint_values[f"joint_{h}7r"]) > self.holds[h][3] + 1e-6:
                self.let_go(h)
        for h, shapes in self.finger_shapes.items():
            if f"joint_{h}7r" not in joint_values:
                continue
            gap = abs(joint_values[f"joint_{h}7r"])
            was = self.gap.get(h, gap)
            self.gap[h] = gap
            pads = True if gap < was - 1e-6 else False if gap > was + 1e-6 else self.pads.get(h, False)
            if pads != self.pads.get(h):
                self.pads[h] = pads
                mu = self.model.shape_material_mu.numpy()
                mu[shapes] = MU[2 if pads else 3] ** 2 / MU[0]
                self.model.shape_material_mu.assign(mu)

    def _pipeline(self):
        """Contact of the cloth with everything else. With FACES, the fingers also meet the cloth's faces and edges. The table and
        the rest of the arms keep to its points, because faces cost several times as much."""
        if not FACES:
            return newton.CollisionPipeline(self.model, soft_contact_gap=0.8, soft_contact_max=self._contact_room())
        m = self.model
        link = [m.body_label[b].split("/")[-1] if b >= 0 else "" for b in m.shape_body.numpy()]
        finger = np.array([x.startswith("link_") and x.endswith(("7r", "7l")) for x in link])
        assert finger.any(), "no fingers found"
        flags = m.shape_flags.numpy().copy()  # on a CPU numpy() is a view
        some = flags.copy()
        some[~finger] &= ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
        m.shape_flags.assign(some)  # Newton prepares face contact for the meshes that collide with cloth at this moment
        p = newton.CollisionPipeline(m, soft_contact_gap=FACE_GAP, soft_contact_max=self._contact_room(), enable_rigid_soft_full_surface_contact=True)
        m.shape_flags.assign(flags)
        for name in ("soft_edge_rigid_pairs", "soft_face_rigid_pairs"):
            pairs = getattr(p, name)
            if len(pairs):
                q = pairs.numpy()
                setattr(p, name, wp.array(q[finger[q[:, 1]]], dtype=wp.vec2i, device=m.device))
        return p

    def _contact_room(self):
        """How many contacts of cloth with table and robot to keep memory for. Newton's own choice is every point with every shape,
        gigabytes for a garment in adult size, though each point touches one or two."""
        return 4 * self.model.particle_count + 100000

    def finger_forces(self, h):
        """{finger: N, a vector}: how the cloth pushes each finger of hand `h`. From the contacts as the solver sees them: stiffness
        times how deep the cloth is in the layer CLOTH_RADIUS round the finger. Without friction."""
        c, m = self.contacts, self.model
        n = min(int(c.soft_contact_count.numpy()[0]), c.soft_contact_max)
        body = m.shape_body.numpy()[c.soft_contact_shape.numpy()[:n]]
        x, bq = self.state_0.particle_q.numpy(), self.state_0.body_q.numpy()
        ke = 0.5 * (m.soft_contact_ke + float(m.shape_material_ke.numpy()[0]))
        out = {}
        for f in "rl":
            b = self._finger(h, f)
            i = np.flatnonzero(body == b)
            ids, w = c.soft_contact_indices.numpy()[i], c.soft_contact_barycentric.numpy()[i]
            at = (x[ids] * (w * (ids >= 0))[:, :, None]).sum(1)
            t, u, r = bq[b][:3], bq[b][3:6], bq[b][6]
            p = c.soft_contact_body_pos.numpy()[i]
            p = p + 2 * np.cross(u, np.cross(u, p) + r * p) + t
            nrm = c.soft_contact_normal.numpy()[i]  # from the finger to the cloth
            deep = np.maximum(CLOTH_RADIUS - ((at - p) * nrm).sum(1), 0.0)
            out[f] = -(ke * deep[:, None] * nrm).sum(0) * 1e-5
        return out

    def squeeze(self, h):
        """N with which the cloth pushes the fingers of hand `h` apart: the mean of the two, but at most twice what the lesser feels, and
        at least a third of the greater. By the greater alone, one finger pushing a bunch of cloth along the table stopped the other
        4 cm away (hal, adult16_top_pitch)."""
        a, b = sorted(float(v @ self._opening(h, f)) for f, v in self.finger_forces(h).items())
        return max(min(0.5 * (a + b), 2 * a), b / 3)

    def press(self, h):
        """N with which cloth pushes the fingers of hand `h` up, both together."""
        return float(sum(v[2] for v in self.finger_forces(h).values()))

    def _finger(self, h, f):
        return next(i for i, name in enumerate(self.model.body_label) if name.split("/")[-1] == f"link_{h}7{f}")

    def _opening(self, h, f):
        """World direction in which finger `f` of hand `h` moves when it opens."""
        b = self._finger(h, f)
        u, r = self.state_0.body_q.numpy()[b][3:6], self.state_0.body_q.numpy()[b][6]
        if (h, f) not in self.axes:  # in the finger's own frame, which slides without turning
            qd = np.zeros(self.model.joint_coord_count, np.float32)
            qd[self.joint_index[f"joint_{h}7{f}"]] = 1.0 if f == "r" else -1.0  # joint r opens with growing values, l with falling ones
            q, at = self.state_0.joint_q.numpy(), []
            for k in (0, 1):
                st = self.model.state()
                newton.eval_fk(self.model, wp.array(q + k * qd, dtype=float, device=self.model.device), self.state_0.joint_qd, st)
                at.append(st.body_q.numpy()[b][:3].copy())
            d = (at[1] - at[0]) / np.linalg.norm(at[1] - at[0])
            self.axes[h, f] = d + 2 * np.cross(-u, np.cross(-u, d) + r * d)
        d = self.axes[h, f]
        return d + 2 * np.cross(u, np.cross(u, d) + r * d)

    def hold(self, h, ids, gap):
        """From now until hand `h` opens wider than `gap` (m, one finger from the middle), these cloth
        points move with its right finger as if glued, unless the rest of the cloth pulls on them with more
        than `hold_limit` N for 3 frames running: then the hand loses them all. Why: a stack of layers slips
        out of the simulated fingers at 0.3 to 1 N (pull_bench.py). Fingers that press with FINGER_FORCE
        should hold the inner layers up to 2 * friction between layers * FINGER_FORCE; the limit is a quarter of that, because pull()
        reads too low on hard pulls."""
        self.let_go(h)
        if not len(ids):
            return
        if self.tri is None:
            m = self.model
            self.tri = (m.tri_indices.numpy().reshape(-1, 3), m.tri_poses.numpy(), m.tri_areas.numpy(), m.tri_materials.numpy())
            t, x0 = self.tri[0], m.particle_q.numpy()
            i, j = np.unique(np.sort(np.r_[t[:, :2], t[:, 1:], t[:, ::2]], 1), axis=0).T
            self.net = scipy.sparse.coo_matrix((np.linalg.norm(x0[i] - x0[j], axis=1), (i, j)), shape=(len(x0),) * 2).tocsr()
        near = scipy.sparse.csgraph.dijkstra(self.net, directed=False, indices=ids, min_only=True, limit=PULL_RING * CM)
        on = np.isfinite(near)[self.tri[0]]
        some = on.any(1) & ~on.all(1)  # the cloth the pull comes through
        self.grips[h] = [some, on[some], 0]
        self.pulled[h] = 0.0
        body = next(i for i, b in enumerate(self.model.body_label) if b.split("/")[-1] == f"link_{h}7r")
        x = self.state_0.body_q.numpy()[body]
        t, u, w = x[:3], x[3:6], x[6]
        v = self.state_0.particle_q.numpy()[ids] - t
        v = v + 2 * np.cross(-u, np.cross(-u, v) + w * v)  # into the finger's own frame
        dev = self.model.device
        self.holds[h] = (wp.array(np.asarray(ids, np.int32), dtype=wp.int32, device=dev),
                         wp.array(v.astype(np.float32), dtype=wp.vec3, device=dev), body, gap)
        self._fix()

    def pull(self, h):
        """N: how hard the rest of the cloth pulls on what hand `h` holds: the stretch forces, as the solver has them,
        across a line PULL_RING away along the cloth. Nearer, the fingers crush the cloth beside the pads, and that
        counted as 11 N on a trouser end that weighs 0.35 N. The cloth inside the line (a few grams) isn't counted."""
        some, on, _ = self.grips[h]
        tri, pose, area, mat = (x[some] for x in self.tri)
        x = self.state_0.particle_q.numpy()[tri].astype(float)
        f = np.einsum("nki,nkj->nij", x[:, 1:] - x[:, :1], pose)  # n x 3 x 2
        n = np.cross(f[:, :, 0], f[:, :, 1])
        J = np.maximum(np.linalg.norm(n, axis=1), 1e-10)[:, None]
        n = n / J
        mu, lam = mat[:, :1], mat[:, :1] + mat[:, 1:2]
        g = np.stack([np.cross(f[:, :, 1], n), np.cross(n, f[:, :, 0])], 2)
        P = mu[..., None] * f + (lam * (J - 1 - mu / lam))[..., None] * g
        d = np.stack([-pose.sum(1), pose[:, 0], pose[:, 1]], 1)  # n x vertex x 2
        force = -np.einsum("nij,nvj,n->nvi", P, d, area)
        return float(np.linalg.norm(force[on].sum(0))) * 1e-5  # dyn (g, cm, s) to N

    def _check_pull(self):
        for h in list(self.holds):
            p = self.pull(h)
            self.pulled[h] = max(self.pulled[h], p)
            self.grips[h][2] = self.grips[h][2] + 1 if p > self.hold_limit else 0
            if self.grips[h][2] >= 3:
                print(f"  hand {h} loses its cloth: pulled with {p:.1f} N, holds {self.hold_limit:g} N", flush=True)
                self.torn_loose.append(h)
                self.let_go(h)

    def let_go(self, h):
        if self.holds.pop(h, None) is not None:
            self._fix()

    def _fix(self):
        if self.flags0 is None:
            self.flags0 = self.model.particle_flags.numpy().copy()
        f = self.flags0.copy()
        for ids, *_ in self.holds.values():
            f[ids.numpy()] |= int(newton.ParticleFlags.KINEMATIC)
        self.model.particle_flags.assign(f)
        if self.control.particle_target_q is None:
            self.control.particle_target_q = wp.clone(self.state_0.particle_q)

    def set_robot_pose(self, joint_values: dict[str, float]):
        self.set_robot_target(joint_values)
        self.state_0.joint_q.assign(self.target_q)
        self.state_1.joint_q.assign(self.target_q)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        newton.eval_fk(self.model, self.state_1.joint_q, self.state_1.joint_qd, self.state_1)

    def step(self):
        wp.launch(
            compute_joint_qd, dim=self.model.joint_coord_count,
            inputs=[self.target_q, self.state_0.joint_q, 1.0 / self.frame_dt], outputs=[self.target_qd],
        )
        self.cloth_solver.rebuild_bvh(self.state_0)
        for _ in range(self.substeps):
            self.state_0.clear_forces()
            self.state_1.clear_forces()
            # robot: kinematic, follows the target (no gravity, no cloth in this solve)
            n_particles = self.model.particle_count
            self.model.particle_count = 0
            self.model.gravity.assign(self.gravity_zero)
            self.state_0.joint_qd.assign(self.target_qd)
            self.robot_solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
            self.model.particle_count = n_particles
            self.model.gravity.assign(self.gravity_earth)
            # cloth
            for ids, local, body, _ in self.holds.values():
                wp.launch(follow_hand, dim=len(ids), inputs=[ids, local, body, self.state_1.body_q],
                          outputs=[self.control.particle_target_q], device=self.model.device)
            self.pipeline.collide(self.state_0, self.contacts)
            self.cloth_solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            # The contact alone lets a few points of a pressed or tangled stack through the table top, where they stick
            # and tie the garment down (found 2026-12-31)
            wp.launch(out_of_table, dim=n_particles, device=self.model.device,
                      inputs=[*self.table_box, CM * TABLE_SKIN, self.state_0.particle_q],
                      outputs=[self.state_1.particle_q, self.state_1.particle_qd, self.table_saves])
            self.state_0, self.state_1 = self.state_1, self.state_0
        self._check_pull()
        if int(self.contacts.soft_contact_count.numpy()[0]) > self.contacts.soft_contact_max:
            raise RuntimeError("more contacts of cloth with the robot and table than there is memory for: raise _contact_room()")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--garment", choices=["towel", "shirt"], default="towel")
    ap.add_argument("--device", default=None, help="cpu or cuda:0 (default: Warp's default)")
    ap.add_argument("--frames", type=int, default=None, help="stop early after this many frames")
    ap.add_argument("--settle", type=float, default=0.5, help="seconds to let the cloth settle first")
    ap.add_argument("--substeps", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("fold.npz"))
    ap.add_argument("--grasp-height", type=float, default=None,
                    help="TCP height above the table at the pinch, m (see GRASP_HEIGHT)")
    ap.add_argument("--robot", default="stock", help="a robot from robot/aharobot/variants.py")
    args = ap.parse_args()
    au.use_robot(args.robot)
    if args.grasp_height is not None:
        global GRASP_HEIGHT
        GRASP_HEIGHT = args.grasp_height

    wp.init()
    sim = FoldSim(args.garment, args.device, substeps=args.substeps)
    if sim.keyframes is not None:
        names, arm_traj, grip_traj, _ = plan_joint_trajectory(sim.keyframes, sim.fps)
    else:
        names, arm_traj, grip_traj = au.ARM_JOINTS["r"] + au.ARM_JOINTS["l"], None, None
    # start in the first planned pose, holding still while the cloth settles
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(au.SCENE_XML))
    home = m.key("home").qpos
    mj_names = [m.joint(i).name for i in range(m.njnt)]
    mj_adr = [m.jnt_qposadr[i] for i in range(m.njnt)]
    pose = {n: float(home[a]) for n, a in zip(mj_names, mj_adr) if n in sim.joint_index}

    def pose_at(i):
        p = dict(pose)
        if arm_traj is not None:
            k = min(i, len(arm_traj) - 1)
            p.update(dict(zip(names, arm_traj[k])))
            for s in "rl":
                p[f"joint_{s}7r"] = grip_traj[k]
                p[f"joint_{s}7l"] = -grip_traj[k]
        return p

    sim.set_robot_pose(pose_at(0))
    n_settle = int(args.settle * sim.fps)
    n_plan = len(arm_traj) if arm_traj is not None else int(3 * sim.fps)
    total = n_settle + n_plan
    if args.frames:
        total = min(total, args.frames)

    qpos_frames, cloth_frames = [], []
    t0 = time.perf_counter()
    for f in range(total):
        i = max(0, f - n_settle)
        p = pose_at(i)
        sim.set_robot_target(p)
        sim.step()
        qpos_frames.append([p.get(n, 0.0) for n in mj_names])
        cloth_frames.append(sim.state_0.particle_q.numpy() / CM)
        if f % 30 == 0 or f == total - 1:
            el = time.perf_counter() - t0
            print(f"frame {f + 1}/{total}  {el / (f + 1):.2f} s/frame")
    tris = sim.model.tri_indices.numpy()
    np.savez_compressed(
        args.out, joint_names=np.array(mj_names), qpos=np.array(qpos_frames, np.float32),
        cloth=np.array(cloth_frames, np.float32), tris=tris, fps=sim.fps, garment=args.garment,
        towel=np.array(sim.towel if sim.towel else [[0, 0], [0, 0]]), table_top=TABLE_TOP,
        table_x=np.array(TABLE["x"]), table_y=np.array(TABLE["y"]),
    )
    cl = cloth_frames[-1]
    print(f"saved {args.out}; cloth x {cl[:, 0].min():.3f}..{cl[:, 0].max():.3f} "
          f"z {cl[:, 2].min():.3f}..{cl[:, 2].max():.3f}")
    if sim.towel:
        print(f"fold score: {fold_score(cloth_frames[0], cl, sim.towel):.2f} "
              "(fraction of the near-edge strip that ended on top, near the far edge)")
        ratio = footprint_area(cl, tris) / footprint_area(cloth_frames[0], tris)
        print(f"flatness: covers {ratio:.2f} of its flat area (a neat half-fold: 0.50); "
              f"95% of it lies within {layer_height(cl) * 100:.1f} cm of the table "
              "(two flat layers: about 2.4 cm)")
        print(f"neatness: fills {rect_fill(cl, tris):.2f} of its bounding rectangle (neat: ~0.85 or more)")


def footprint_area(cloth, tris=None, cell=0.01):
    """Table area (m^2) the cloth covers, on a 1 cm grid. With `tris`, each triangle is
    sampled densely so a coarse mesh doesn't leave holes. A neat fold covers about the
    folded shape's area; a bunched one covers much less."""
    pts = cloth[:, :2]
    if tris is not None:
        t = cloth[np.asarray(tris).reshape(-1, 3)][:, :, :2]
        w = np.array([[a, b, 4 - a - b] for a in range(5) for b in range(5 - a)], float) / 4
        pts = np.concatenate([pts, np.einsum("kj,tjd->tkd", w, t).reshape(-1, 2)])
    ij = np.unique(np.floor(pts / cell).astype(int), axis=0)
    return len(ij) * cell * cell


def rect_fill(cloth, tris=None, cell=0.01):
    """Neatness: how much of the smallest rectangle around the cloth's footprint (any
    rotation) the cloth fills. A neatly folded garment or towel is close to a filled
    rectangle (about 0.85-1.0); a crumpled bundle or a bow-tie shape fills much less."""
    pts = cloth[:, :2]
    if tris is not None:
        t = cloth[np.asarray(tris).reshape(-1, 3)][:, :, :2]
        w = np.array([[a, b, 4 - a - b] for a in range(5) for b in range(5 - a)], float) / 4
        pts = np.concatenate([pts, np.einsum("kj,tjd->tkd", w, t).reshape(-1, 2)])
    ij = np.unique(np.floor(pts / cell).astype(int), axis=0)
    c = (ij + 0.5) * cell
    best = np.inf
    for a in np.radians(np.arange(0, 90, 2)):
        r = c @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        ext = r.max(0) - r.min(0) + cell
        best = min(best, ext[0] * ext[1])
    return len(ij) * cell * cell / best


def flat_share(cloth, tris, max_tilt_deg=30.0):
    """Wrinkle measure: the share of the cloth's area that lies within `max_tilt_deg` of
    level. A garment lying flat or folded neatly is level everywhere except along its
    fold lines; a crumpled or bunched one has much of its area standing at an angle.
    Unlike rect_fill, it doesn't care what outline the folded garment has."""
    t = cloth[np.asarray(tris).reshape(-1, 3)]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(n, axis=1)
    level = np.abs(n[:, 2]) >= np.cos(np.radians(max_tilt_deg)) * np.maximum(area, 1e-12)
    return float(area[level].sum() / max(area.sum(), 1e-12))


def layer_height(cloth):
    """95th-percentile height of the cloth above the table (m): bunching piles it up."""
    return float(np.percentile(cloth[:, 2] - TABLE_TOP, 95))


def fold_score(start, end, towel):
    """Fraction of the near 4 cm strip that ends within 6 cm of the far edge, lifted off the table."""
    (x0, x1), _ = towel
    near = start[:, 0] < x0 + 0.04
    ok = (end[near, 0] > x1 - 0.06) & (end[near, 2] > TABLE_TOP + 0.012)
    return float(ok.mean())


if __name__ == "__main__":
    main()
