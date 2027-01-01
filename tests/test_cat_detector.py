"""The cat as boxes from a detector (homebot/cat_detector.py), the watches for slower computers, and the OAK-D's side of it with a pretend camera."""
import datetime
import os
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "sim" / "household"), str(REPO / "robot"), str(REPO / "tests")]
warnings.filterwarnings("ignore")
os.environ.setdefault("MUJOCO_GL", "egl")

from cat import Cat  # noqa: E402
from test_cat_eyes import FLOOR  # noqa: E402

from homebot.animals import CatGuard  # noqa: E402
from homebot.cat_detector import Box, place  # noqa: E402
from homebot.cat_eyes import WATCHES, cat_sight  # noqa: E402
from homebot.simple_env import OPTION, SimpleEnv, make_context  # noqa: E402


def test_a_box_gives_the_place_on_the_floor():
    tilt = np.radians(30)  # down, from 1.3 m, looking along x
    R = np.array([[0, -np.sin(tilt), np.cos(tilt)], [-1, 0, 0], [0, -np.cos(tilt), -np.sin(tilt)]])
    pos, f, size = np.array([0, 0, 1.3]), 372.0, (288, 512)

    def box(xy, depth):
        p = np.array([[xy[0], xy[1] + dy, z] for dy in (-0.15, 0.15) for z in (0.02, 0.28)])
        c = (p - pos) @ R
        uv = c[:, :2] / c[:, 2:] * f + [256, 144]
        return Box((*(uv.min(0) / [512, 288]), *(uv.max(0) / [512, 288])), float(c[:, 2].mean()) if depth else 0.0)

    for depth in (True, False):
        xy, wide = place(box((2.0, 0.3), depth), pos, R, f, size)
        assert np.linalg.norm(xy - [2.0, 0.3]) < 0.2 and 0.2 < wide < 0.45
    assert place(Box((0.4, 0.1, 0.6, 0.2)), pos, np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]]), f, size) is None  # above the horizon, no depth


@pytest.mark.parametrize("kind", WATCHES)
def test_every_watch_finds_and_follows_the_cat(kind, monkeypatch):
    monkeypatch.setenv("HOMEBOT_CAT_WATCH", kind)
    env = SimpleEnv(f"<mujoco>{OPTION}<worldbody>{FLOOR}{Cat.mjcf((1.7, 0.4))}</worldbody></mujoco>", robot="tall_onepost", eyes=True, seed=1)
    cat = Cat(env.model, env.data, seed=0, mood="still")
    ctx = make_context(env)
    ctx.world.believe_joint("cat_z", -5.0)
    watch = cat_sight(ctx.world, env.robot, ("cat",), low=())
    env.robot.guard = guard = CatGuard(watch, env.robot)
    env.robot.wait(3.0)
    assert watch.age < guard.stale and np.linalg.norm(watch.xy - cat.pos[:2]) < 0.25
    env.data.qpos[env.model.joint("cat_y").qposadr[0]] -= 0.6
    env.robot.wait(2.5)
    assert watch.age < guard.stale and np.linalg.norm(watch.xy - cat.pos[:2]) < 0.25
    env.data.qpos[env.model.joint("cat_z").qposadr[0]] = -4.0  # gone
    env.robot.wait(3.0)
    assert guard.out_of_sight


class Queue(list):
    def tryGetAll(self):
        out = self[:]
        self.clear()
        return out

    send = list.append


def test_the_oak_side_sorts_its_answers():
    from vision.oak_cat import OTHERS, OakCat

    now = datetime.timedelta(seconds=100)
    cam = OakCat(others=("front", "rear"), zoom=False)
    cam.dai = types.SimpleNamespace(Clock=types.SimpleNamespace(now=lambda: now))
    cam.names, cam.qp = ["person", "cat"], None

    def answer(number, *boxes):
        found = [types.SimpleNamespace(label=k, confidence=s, xmin=b[0], ymin=b[1], xmax=b[2], ymax=b[3]) for k, s, b in boxes]
        return types.SimpleNamespace(detections=found, getSequenceNum=lambda: number, getTimestamp=lambda: now - datetime.timedelta(seconds=0.1))

    z = np.zeros((360, 640), np.uint16)
    z[100:200, 100:300] = 2000
    cam.qz = Queue([types.SimpleNamespace(getFrame=lambda: z)])
    cam.q = Queue([answer(7, (1, 0.8, (0.2, 0.3, 0.4, 0.5))), answer(2 * OTHERS + 3, (1, 0.6, (0.1, 0.1, 0.2, 0.2)), (0, 0.9, (0, 0, 1, 1)))])
    head, _ = cam.boxes()
    rear, _ = cam.boxes("rear")
    assert [(b.label, b.depth) for b in head] == [("cat", 2.0)]
    assert [(b.label, b.depth) for b in rear] == [("cat", 0.0), ("person", 0.0)]
    assert cam.boxes("front")[0] == [] and abs(cam.log[0][1] - 0.1) < 1e-6


def test_the_second_picture_follows_the_cat():
    from vision.oak_cat import Zoom

    z = Zoom()
    corners = {z.next() for _ in range(4)}
    assert corners == {(0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 1.0, 0.5), (0.0, 0.5, 0.5, 1.0), (0.5, 0.5, 1.0, 1.0)}
    z.saw((0.55, 0.4, 0.65, 0.5), looks=2)
    assert np.allclose([z.next(), z.next()], [(0.35, 0.2, 0.85, 0.7)] * 2)
    assert z.next() in corners
