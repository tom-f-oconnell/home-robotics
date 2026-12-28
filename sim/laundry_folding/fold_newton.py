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
import warp as wp

import newton
import newton.examples
import newton.usd
from newton.solvers import SolverFeatherstone, SolverVBD

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "robot" / "aharobot"))
import aharobot_utils as au  # noqa: E402

CM = 100.0  # metres -> centimetres

TABLE_TOP = 0.75  # m
TABLE = dict(x=(0.22, 0.82), y=(-0.40, 0.40))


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


def towel_keyframes(towel):
    """Fold a towel in half, near edge onto far edge, with both arms.

    Each keyframe: (duration s, right tcp xyz, left tcp xyz, gripper opening 0..0.06).
    """
    (x0, x1), (y0, y1) = towel
    z = TABLE_TOP + 0.004  # tcp a few mm above the table: fingertips touch the cloth
    gx = x0 + 0.015  # grab 1.5 cm in from the near edge
    ry, ly = y0 + 0.03, y1 - 0.03  # and 3 cm in from the sides
    hover = TABLE_TOP + 0.08
    fx = x1 - 0.035  # release a little short of the far edge so the fold lands on cloth
    lift_mid = TABLE_TOP + 0.14
    mid = 0.5 * (gx + fx)
    return [
        (2.0, (gx, ry, hover), (gx, ly, hover), GRIP_OPEN),
        (1.5, (gx, ry, z), (gx, ly, z), GRIP_OPEN),
        (1.0, (gx, ry, z), (gx, ly, z), GRIP_CLOSED),  # pinch
        (1.5, (gx, ry, TABLE_TOP + 0.10), (gx, ly, TABLE_TOP + 0.10), GRIP_CLOSED),
        (2.0, (mid, ry, lift_mid), (mid, ly, lift_mid), GRIP_CLOSED),
        (2.0, (fx, ry, TABLE_TOP + 0.04), (fx, ly, TABLE_TOP + 0.04), GRIP_CLOSED),
        (1.0, (fx, ry, TABLE_TOP + 0.02), (fx, ly, TABLE_TOP + 0.02), GRIP_OPEN),  # release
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
        d.qpos[ctrl.qadr[side]] = ctrl.ik(side, pos, down=True, iters=400)
    q_prev = d.qpos[qadr].copy()
    g_prev = keyframes[0][3]
    arm_traj, grip_traj = [], []
    worst = 0.0
    for dur, rpos, lpos, grip in keyframes:
        q_target = []
        for side, pos in (("r", rpos), ("l", lpos)):
            q = ctrl.ik(side, pos, down=True, iters=400)
            d.qpos[ctrl.qadr[side]] = q
            q_target.append(q)
        mujoco.mj_kinematics(m, d)
        for side, pos in (("r", rpos), ("l", lpos)):
            worst = max(worst, float(np.linalg.norm(d.site(f"{side}_tcp").xpos - pos)))
        q_target = np.concatenate(q_target)
        n = max(1, int(round(dur * fps)))
        for i in range(n):
            a = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / n)
            arm_traj.append(q_prev + a * (q_target - q_prev))
            grip_traj.append(g_prev + a * (grip - g_prev))
        q_prev, g_prev = q_target, grip
    print(f"planned {len(arm_traj)} frames; worst IK position error {worst * 1000:.1f} mm")
    return names, np.array(arm_traj), np.array(grip_traj), m


# ---------------------------------------------------------------------------------------
# Newton scene
# ---------------------------------------------------------------------------------------
class FoldSim:
    def __init__(self, garment: str, device: str, substeps: int = 10, iterations: int = 5):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.substeps = substeps
        self.sim_dt = self.frame_dt / substeps

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81 * CM))
        robot = newton.ModelBuilder()
        robot.add_urdf(
            str(au.MODEL_DIR / "aharobot.urdf"),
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
        builder.add_shape_box(
            -1,
            xform=wp.transform(
                (CM * 0.5 * (tx[0] + tx[1]), CM * 0.5 * (ty[0] + ty[1]), CM * TABLE_TOP / 2), wp.quat_identity()
            ),
            hx=CM * 0.5 * (tx[1] - tx[0]),
            hy=CM * 0.5 * (ty[1] - ty[0]),
            hz=CM * TABLE_TOP / 2,
            color=(0.55, 0.42, 0.3),
        )

        tri_ke, tri_ka, tri_kd = 1e4, 1e4, 1.5e-2
        bend_ke, bend_kd = 5.0, 0.5
        radius = 0.8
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
        else:
            raise ValueError(garment)
        builder.color()
        builder.add_ground_plane()

        self.model = builder.finalize(device=device, requires_grad=False)
        self.model.soft_contact_ke = 1e4
        self.model.soft_contact_kd = 1e1
        self.model.soft_contact_mu = 0.25
        n_shapes = self.model.shape_count
        dev = self.model.device
        self.model.shape_material_ke = wp.array(np.full(n_shapes, 5e4, np.float32), dtype=float, device=dev)
        self.model.shape_material_kd = wp.array(np.full(n_shapes, 5e1, np.float32), dtype=float, device=dev)
        self.model.shape_material_mu = wp.array(np.full(n_shapes, 1.5, np.float32), dtype=float, device=dev)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.target_q = wp.zeros(self.model.joint_coord_count, dtype=float, device=dev)
        self.target_qd = wp.zeros_like(self.state_0.joint_qd)
        self.pipeline = newton.CollisionPipeline(self.model, soft_contact_gap=0.8)
        self.contacts = self.pipeline.contacts()
        self.robot_solver = SolverFeatherstone(self.model, update_mass_matrix_interval=substeps)
        self.model.edge_rest_angle.zero_()
        self.cloth_solver = SolverVBD(
            self.model,
            iterations=iterations,
            integrate_with_external_rigid_solver=True,
            particle_self_contact_margin=0.2,
            particle_self_contact_gap=0.0,
            particle_topological_contact_filter_threshold=1,
            particle_rest_shape_contact_exclusion_radius=0.5,
            particle_enable_self_contact=True,
            particle_vertex_contact_buffer_size=16,
            particle_edge_contact_buffer_size=20,
        )
        self.gravity_zero = wp.zeros(self.model.gravity.shape[0], dtype=wp.vec3, device=dev)
        self.gravity_earth = wp.full(self.model.gravity.shape[0], wp.vec3(0.0, 0.0, -9.81 * CM), dtype=wp.vec3, device=dev)

    def set_robot_target(self, joint_values: dict[str, float]):
        q = self.state_0.joint_q.numpy().copy()
        for name, v in joint_values.items():
            q[self.joint_index[name]] = v * (CM if name in self.prismatic else 1.0)
        self.target_q.assign(q)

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
            self.pipeline.collide(self.state_0, self.contacts)
            self.cloth_solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--garment", choices=["towel", "shirt"], default="towel")
    ap.add_argument("--device", default=None, help="cpu or cuda:0 (default: Warp's default)")
    ap.add_argument("--frames", type=int, default=None, help="stop early after this many frames")
    ap.add_argument("--settle", type=float, default=0.5, help="seconds to let the cloth settle first")
    ap.add_argument("--substeps", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("fold.npz"))
    args = ap.parse_args()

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


def fold_score(start, end, towel):
    """Fraction of the near 4 cm strip that ends within 6 cm of the far edge, lifted off the table."""
    (x0, x1), _ = towel
    near = start[:, 0] < x0 + 0.04
    ok = (end[near, 0] > x1 - 0.06) & (end[near, 2] > TABLE_TOP + 0.012)
    return float(ok.mean())


if __name__ == "__main__":
    main()
