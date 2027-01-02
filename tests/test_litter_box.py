"""The litter corner's own parts: the drawstring bag, the litter stand-in, the task file. The whole
chore takes about ten minutes: python -m homebot.run clean_litter_box --candidates --robot tall_onepost"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "sim" / "household")]

import litter_box as lb  # noqa: E402
import trash_can as tc  # noqa: E402

from homebot import skills  # noqa: E402
from homebot.scenes import SCENES  # noqa: E402
from homebot.simple_env import OPTION  # noqa: E402
from homebot.tasks import load_task, validate  # noqa: E402


def _can():
    body, extra = tc.mjcf()
    m = mujoco.MjModel.from_xml_string(f'<mujoco>{OPTION}<worldbody><geom name="floor" type="plane" size="3 3 .1"/>{body}</worldbody>{extra}</mujoco>')
    return m, mujoco.MjData(m)


def _pull(m, d, side, height):
    """Lift one loop up and in over the can's middle, as the hand does, and let go."""
    b = m.body(f"loop_{side}").id
    adr = [m.jnt_dofadr[m.joint(f"loop_{side}_{a}").id] for a in "xyz"]
    start = d.xpos[b].copy()
    for t in np.linspace(0, 1, 3000):  # 10 cm straight up, then up and in
        rise, reach = min(3 * t, 1) * 0.10, max(0.0, 1.5 * t - 0.5)
        goal = np.array([*(start[:2] * (1 - reach)), start[2] + rise + reach * (height - 0.10)])
        for i, a in enumerate(adr):
            d.qfrc_applied[a] = np.clip(300 * (goal[i] - d.xpos[b][i]) - 5 * d.qvel[a], -20, 20)
        mujoco.mj_step(m, d)
    d.qfrc_applied[:] = 0
    for _ in range(300):
        mujoco.mj_step(m, d)


def test_bag_stays_open_until_both_loops_are_pulled():
    m, d = _can()
    for _ in range(500):
        mujoco.mj_step(m, d)
    assert tc.mouth(m, d) > 0.25
    _pull(m, d, "left", 0.38)
    one = tc.mouth(m, d)
    _pull(m, d, "right", 0.38)
    assert tc.mouth(m, d) < 0.10 < one


def test_a_loop_that_is_let_go_falls():
    m, d = _can()
    limp = tc.LimpTape(m, d)
    limp(m, d)
    assert set(limp.left) == {"left", "right"}
    _pull(m, d, "left", 0.38)
    top = d.body("loop_left").xpos[2]
    limp(m, d)
    assert set(limp.left) == {"right"}
    for _ in range(3000):
        mujoco.mj_step(m, d)
    assert d.body("loop_left").xpos[2] < top - 0.15


def test_clumps_rest_in_the_bed_and_grains_fall_through_the_scoop():
    rng = np.random.default_rng(3)
    lay = lb.Layout(box=(0, 0, 0), lid_spot=(1.5, 0, 0), stand=(-1.5, 0, 1.57), clumps=lb.make_clumps(rng))
    m = mujoco.MjModel.from_xml_string(f'<mujoco>{OPTION}<worldbody><geom name="floor" type="plane" size="4 4 .1"/>{lb.mjcf(lay, rng, 60)}</worldbody></mujoco>')
    d = mujoco.MjData(m)
    bed = lb.LitterBed(m, d, len(lay.clumps))
    mujoco.mj_forward(m, d)
    z0 = [d.xpos[m.body(f"clump{i}").id][2] for i in range(len(lay.clumps))]
    for _ in range(1000):
        mujoco.mj_step(m, d)
        bed(m, d)
    z1 = [d.xpos[m.body(f"clump{i}").id][2] for i in range(len(lay.clumps))]
    assert np.abs(np.subtract(z0, z1)).max() < 0.01  # buried clumps neither sink nor pop up
    grain = 2 * float(m.geom_size[m.body_geomadr[m.body("grain0").id]][0])
    slot = lb.SCOOP_W / (lb.TINES - 1) - 2 * lb.TINE_R
    assert grain < slot < 2 * min(min(c[3]) for c in lay.clumps)


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_scene_and_task(robot):
    skills.load_candidates()
    task = load_task("clean_litter_box")
    assert validate(task) == []
    ctx, env, _ = SCENES["litter_box"].setup(0, None, robot=robot)
    done = {c.name: c.passed for c in SCENES["litter_box"].final_checks_run(ctx, task["success"])}
    assert not done["clumps_in_trash"] and not done["bag_cinched"]
    assert done["lid_on"] and done["scoop_home"] and done["hands_off_litter"] and done["clean_litter_kept"]


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost"])
def test_finds_can_loops_and_lid_by_camera(robot, monkeypatch):
    """With the camera's mounting error, from where the robot starts (1.5 m away)."""
    monkeypatch.setenv("HOMEBOT_EYES", "1")
    ctx, env, _ = SCENES["litter_box"].setup(2, None, robot=robot)
    w = ctx.world
    w.marks().calibrate()
    for item, most in (("trash_can", 15), ("bag_loop_left", 15), ("bag_loop_right", 15), ("litter_lid", 25)):
        found = w.look(item)
        assert found[item], item
        assert w.miss(item)[0] < most, (item, w.log[-1])


def test_lanes_cover_the_whole_bed():
    """Every spot where a lump can lie is on a lane, whichever lanes the arm can't do along one side."""
    from homebot.skills.candidates import sift_out as so

    ctx, _, _ = SCENES["litter_box"].setup(0, None)
    gp, a, o = ctx.tools.grasp("litter_scoop", "handle")
    from homebot.robot import tcp_frame
    ctx.memory["tool_in_hand"] = {"right": {"item": "litter_scoop", "rel": (gp, tcp_frame(a, o))}}
    s, t = so._Scoop(ctx, "litter_scoop", "right"), so._Tray(ctx, "litter_box")
    lanes = so._lanes(t, s)
    assert np.any([q.cells for q in lanes], axis=0).mean() > 0.99  # all but the very corners
    square = [q.cells for q in lanes if round(np.degrees(q.h)) in (0, 180) and q.steep == 38]
    assert np.any(square, axis=0).mean() > 0.9


def test_brown_is_told_from_litter_shadow_and_scoop():
    from homebot.skills.candidates.sift_out import _brown

    rgb = np.array([[[92, 69, 46], [40, 30, 20], [235, 230, 214], [120, 114, 102], [38, 115, 190], [184, 168, 148]]], np.uint8)
    assert _brown(rgb).tolist() == [[True, True, False, False, False, False]]


def test_a_jam_marks_the_strips_beside_the_lane_to_be_combed_again():
    from homebot.skills.candidates import sift_out as so

    x, y = np.meshgrid(np.arange(-0.2, 0.2, 0.01), np.arange(-0.15, 0.15, 0.01))
    t = type("T", (), dict(cells=np.c_[x.ravel(), y.ravel()]))()
    lane = so._Lane.__new__(so._Lane)
    lane.u, lane.v, lane.side, lane.start, lane.end, lane.half = np.array([1.0, 0]), np.array([0, 1.0]), 0.0, -0.15, 0.15, 0.05
    got = t.cells[lane.beside(t, 0.04)]
    assert 0.07 < np.abs(got[:, 1]).max() < 0.0901 and got[:, 0].min() > -0.151


def test_the_blue_grey_can_is_not_taken_for_the_scoop():
    """Held in front of the can, the scoop's fit ran off by 50 degrees when the can counted as blue too. Colours from a picture."""
    import numpy as np
    from litter_box import _blue

    scoop, can = np.array([[56.0, 138, 220], [56, 140, 223]]), np.array([[52.0, 65, 77], [44, 55, 68], [51, 63, 78]])
    assert _blue(scoop).all() and not _blue(can).any()


def test_a_push_stops_when_the_scoop_is_caught():
    from homebot.skills.candidates import sift_out as so

    class Stuck:
        """A hand that can't get further than x = 1 cm."""
        sent = 0

        def move_hands(self, targets, seconds, correct=0, joints=None):
            self.sent, self.to = self.sent + 1, targets["right"][0]
            return {"right": float(np.linalg.norm(self.to - self.tcp_pose("right")[0]))}

        def tcp_pose(self, hand):
            return np.array([min(self.to[0], 0.01), 0.0, 0.0]), np.eye(3)

        def wait(self, seconds):
            pass

    pose = lambda x: ((np.array([x, 0.0, 0.0]), np.eye(3)), np.zeros(6))  # noqa: E731
    r = Stuck()
    assert so._push(r, "right", pose(0.0), pose(0.3)) > so.HELD_BACK and r.sent == 1
    r = Stuck()
    assert so._push(r, "right", pose(0.0), pose(0.009)) < 1e-6 and r.sent == 3


@pytest.fixture(scope="module")
def robot_with_low_hand():
    _, env, _ = SCENES["litter_box"].setup(0, None, robot="tall_onepost")
    return env.robot


def _stand(r, base, q):
    import grasping

    grasping._set_base(r.m, r.d, *base)
    r.d.qpos[r.ctrl.qadr["r"]] = q
    r.d.ctrl[r.ctrl.aids["r"]] = q
    mujoco.mj_forward(r.m, r.d)


def test_no_spinning_wrist_with_a_loose_load(robot_with_low_hand):
    """In a run, the wrist came to its end stop on the way to the can and went round the other way: the clump flew off."""
    r, base = robot_with_low_hand, (1.5, -0.8, 2.171)
    _stand(r, base, [0.43, -0.09, 0.54, -0.52, 0.39, 0.0])
    goal = r.tcp_pose("right")
    _stand(r, base, [0.47, 0.60, -0.07, 2.95, 0.21, 0.0])
    assert r.reachable_here({"right": [goal]}, tol=0.012, straight_in=True) is not None
    assert r.reachable_here({"right": [goal]}, tol=0.012, straight_in="steady") is None


def test_what_is_dragged_stays_on_the_floor(robot_with_low_hand):
    r = robot_with_low_hand
    _stand(r, (1.5, -0.8, 0.0), [0.30, 0.3, -0.3, 0.0, 0.3, 0.0])
    low, there = r.tcp_pose("right")[0][2], [(3.5, -0.8, 0.0)]
    r.dragging = True
    assert r._raise_hands(there, ()) is None and abs(r.tcp_pose("right")[0][2] - low) < 0.01
    r.dragging = False
    assert r._raise_hands(there, ()) is not None and r.tcp_pose("right")[0][2] > low + 0.2
