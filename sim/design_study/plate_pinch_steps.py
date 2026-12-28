"""Dinner plate edge pinch, step by step, for the stock or HYPOTHETICAL pitch-arm AhaRobot
with the stock fingers or hypothetical flat pads: how far the plate moves before the grasp,
the TCP error, where the fingers sit on the plate, and contact force per finger.

    MUJOCO_GL=egl python sim/design_study/plate_pinch_steps.py pitch stock          # script's move
    MUJOCO_GL=egl python sim/design_study/plate_pinch_steps.py pitch stock 0.25     # reconfigure 25 cm above, then down
"""
import os
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys, numpy as np, mujoco
sys.path.insert(0, os.path.join(REPO, "sim/dishwasher_loading")); sys.path.insert(0, os.path.join(REPO, "sim/dish_unloading"))
import dishwasher_loading.aharobot_loading as al
from dish_unloading.robot import scene_with_aharobot
g = al.g; SIDE = al.SIDE; Z = np.array([0, 0, 1.0])
v, grp = sys.argv[1], sys.argv[2]
al.VARIANT = v
al.attach_robot = lambda xml, wide_wrist=False: scene_with_aharobot(xml, gripper=grp, variant=v)
env, it = al.build(0, "dinner_plate"); m, d = env.model, env.data
ctrl = al.Controller(m, d); ctrl.run(1.0)
pre, grasp, opening = al.grasp_poses(m, d, it.name, "dinner_plate")
plan = g.plan_base(m, d, SIDE, [pre, grasp], near=grasp[0], ignore=[it.name], keep_out=al.chassis_blocked)
b = m.body(it.name).id
P0 = d.xpos[b].copy()
def where(tag): print(v, grp, "plate moved (mm) after", tag, np.round(1000 * (d.xpos[b] - P0), 1), flush=True)
g.drive_base(ctrl, *plan.base, clear_y=-1.0, keep_out=al.chassis_blocked); where("drive")
g.set_gripper(ctrl, SIDE, opening); where("open")
q_now = np.array([d.qpos[a] for a in ctrl.qadr[SIDE]])
print(v, grp, "move to pre-grasp: joint change (deg)", np.round(np.rad2deg(np.asarray(plan.qs[0])[1:] - q_now[1:])), "lift", round(float(plan.qs[0][0] - q_now[0]), 2))
if len(sys.argv) > 3:  # reconfigure well above the pre-grasp pose, then come straight down to it
    q_hi, e = ctrl.ik_pose(SIDE, pre[0] + float(sys.argv[3]) * Z, pre[1])
    ctrl.move_joints(SIDE, q_hi, 1.5); where("move above pre-grasp")
    g.move_tcp_pose(ctrl, SIDE, *pre, seconds=1.0); where("down to pre-grasp")
else:
    ctrl.move_joints(SIDE, plan.qs[0], 1.5); where("move to pre-grasp")
g.move_tcp_pose(ctrl, SIDE, *grasp, seconds=1.2); where("approach")
def report(tag):
    p, R = g.tcp_pose(m, d, SIDE)
    fingers = {m.body(f"link_{SIDE}7r").id: "r", m.body(f"link_{SIDE}7l").id: "l"}
    per = {"r": [0, 0.0], "l": [0, 0.0]}; f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        for x, y in ((b1, b2), (b2, b1)):
            if x == b and y in fingers:
                mujoco.mj_contactForce(m, d, i, f6); per[fingers[y]][0] += 1; per[fingers[y]][1] += abs(f6[0])
    # how deep the fingers sit over the plate: TCP position in the plate frame
    rel = d.xmat[b].reshape(3, 3).T @ (p - d.xpos[b])
    jr, jl = m.joint(f"joint_{SIDE}7r").id, m.joint(f"joint_{SIDE}7l").id
    print(v, grp, tag, "tcp err to grasp (mm)", round(1000 * float(np.linalg.norm(p - grasp[0])), 1),
          "approach dot", round(float(R[:, 2] @ grasp[1][:, 2]), 3), "opening dot", round(float(R[:, 1] @ grasp[1][:, 1]), 3),
          "tcp in plate frame (mm)", np.round(1000 * rel, 1), "finger q (mm)", round(1000 * d.qpos[m.jnt_qposadr[jr]], 1), round(1000 * d.qpos[m.jnt_qposadr[jl]], 1),
          "contacts/normal N per finger", {k: (n, round(f, 1)) for k, (n, f) in per.items()},
          "grip actuator N", round(float(d.actuator_force[m.actuator(f'{SIDE}_gripper').id]), 1),
          "plate z.up", round(float(d.xmat[b].reshape(3, 3)[2, 2]), 3), flush=True)
report("at grasp pose")
g.close_gripper(ctrl, SIDE); report("closed")
g.move_tcp_pose(ctrl, SIDE, grasp[0] + 0.05 * Z, grasp[1], seconds=0.6); report("lifted 5 cm")
g.move_tcp_pose(ctrl, SIDE, grasp[0] + 0.15 * Z, grasp[1], seconds=0.8); ctrl.run(0.3); report("lifted 15 cm")
ctrl.run(2.0); report("held 2 s")
