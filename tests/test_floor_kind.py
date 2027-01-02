"""Carpet, rugs and mats told from hard floor by camera, on materials the finder was not fitted to, and a plan that keeps off them."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "robot"), str(REPO / "sim" / "rooms")]
pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")
import floors  # noqa: E402
import mujoco  # noqa: E402
from vision import floor_kind  # noqa: E402


@pytest.fixture(scope="module")
def model():
    try:
        floor_kind._eyes()
    except Exception as e:  # no network and not downloaded before
        pytest.skip(f"the picture model is not here: {e}")


def look_at(hard, coverings=(), stops=((-1.3, 0.0),), within=0.6):
    """A bare floor seen from eye height, judged within `within` metres of its middle (few pieces, to be quick)."""
    a, g = floors.mjcf(SimpleNamespace(floor_photo=hard, floor_tile=1.5, coverings=list(coverings)))
    m = mujoco.MjModel.from_xml_string(f'''<mujoco><visual><global offwidth="1280" offheight="960"/></visual><asset>{a}</asset><worldbody>
      <light pos="0.5 1 2.6" dir="0 0 -1" diffuse=".7 .7 .7"/><geom type="plane" size="4 4 .1" material="{hard}"/>{g}
      <camera name="c" fovy="58" pos="0 0 1.77"/></worldbody></mujoco>''')
    d = mujoco.MjData(m)
    kinds = floor_kind.FloorKind((-1.5, -1.5), (60, 60), 0.05)
    with mujoco.Renderer(m, 960, 1280) as r:
        f = 480 / np.tan(np.radians(29))
        for x, yaw in stops:
            p = np.array([x, -1.3 if yaw == np.pi / 2 else 0.0, 1.77])
            c, s, tilt = np.cos(yaw), np.sin(yaw), np.radians(52)
            ahead = np.array([c * np.cos(tilt), s * np.cos(tilt), -np.sin(tilt)])
            right = np.array([s, -c, 0.0])
            R = np.c_[right, np.cross(ahead, right), ahead]  # x right, y down, z ahead
            mujoco.mj_forward(m, d)
            d.cam_xpos[0], d.cam_xmat[0] = p, (R * [1, -1, -1]).ravel()
            r.update_scene(d, "c")

            def project(P, p=p, R=R):
                q = (np.asarray(P, float) - p) @ R
                return np.c_[640 + f * q[:, 0] / q[:, 2], 480 + f * q[:, 1] / q[:, 2]]

            noise = np.random.default_rng(0).normal(0, 3, (960, 1280, 3))
            rgb = np.clip(r.render() + noise, 0, 255).astype(np.uint8)
            kinds.look(SimpleNamespace(rgb=rgb, pos=p, R=R, f=f, project=project), np.ones((960, 1280), bool), ask=lambda q: np.abs(q).max(1) <= within)
    return kinds


def test_no_photo_was_used_for_fitting():
    used = {n for v in json.loads((REPO / "robot" / "vision" / "floor_kind_materials.json").read_text()).values() for n in v}
    assert not [p for k in ("carpet", "wood", "tile", "marble") for p in floors.photos(k) if p.split("_", 1)[1] in used]


@pytest.mark.parametrize("hard", [p for k in ("wood", "tile", "marble") for p in floors.photos(k)])
def test_patterned_hard_floor_is_not_a_rug(model, hard):
    kinds = look_at(hard)
    seen = kinds.seen()
    assert seen.sum() > 400  # of 5 cm cells
    assert kinds.hard()[seen].mean() > 0.7  # 0.8 before the colour limit went down for a grey mat on grey stone, see docs/new_tasks/wetjet_mopping.md


def test_plain_grey_mat_on_plain_grey_stone(model):
    """Nothing but a slightly other grey tells them apart; 72% of the mat was taken for floor when the colour limit was the same for every room."""
    mat = floors.Covering("mat", (0.0, 0.0), (0.45, 0.35), 0.1, "carpet_cgbc_basic_carpet_001", 1.1, 0.005)
    kinds = look_at("marble_acg_marble_024", [mat], within=0.9)
    assert kinds.hard()[mat.holds(kinds.cells(), -0.03)].mean() < 0.2  # 12% when written: the hardest case known, not solved
    assert kinds.hard()[kinds.seen() & ~mat.holds(kinds.cells(), 0.25)].mean() > 0.7


@pytest.mark.parametrize("k", range(6))
def test_thin_flat_mats_and_a_carpet_edge_are_found(model, k):
    """A 3 mm mat, a runner, and wall-to-wall carpet that begins at a line, as in a doorway."""
    soft = floors.photos("carpet")
    hard = [p for n in ("wood", "tile", "marble") for p in floors.photos(n)]
    on = [floors.Covering("mat", (0.1, 0.45), (0.38, 0.25), 0.2, soft[k % len(soft)], 1.1, 0.003),
          floors.Covering("hall", (0.0, -1.7), (1.5, 1.2), 0.0, soft[(k + 3) % len(soft)], 1.2, 0.010)]
    kinds = look_at(hard[(5 * k + 1) % len(hard)], on, within=0.75)
    c, sure = kinds.cells(), kinds.hard()
    carpet = np.any([o.holds(c) for o in on], axis=0)
    assert (carpet & kinds.seen()).sum() > 300
    # 3 cm in from the edge: the planner keeps 5 cm away from what may be carpet, and the robot's record of its place is 1 cm off
    assert sure[np.any([o.holds(c, -0.03) for o in on], axis=0)].mean() < 0.01
    away = kinds.seen() & ~np.any([o.holds(c, 0.25) for o in on], axis=0)
    assert sure[away].mean() > 0.7


def test_plan_keeps_pad_and_spray_off_the_rugs():
    from homebot import coverage
    from room import make_room

    room = make_room(0)
    floors.lay_floor(room, 0)
    plan = coverage.FloorPlanner(room, coverage.Mop(), soft=lambda p: room.soft(p, 0.06))
    L, y = room.length / 2, room.door[0]
    rounds = coverage.plan_rounds(plan, (-L - 0.6, y, 0.0), (-L - 0.6, y, 0.0), rounds=1, min_new=40)
    wet = np.any([plan.wet_cells(s.base, s.strokes) for r in rounds for s in r.spots], axis=0)
    assert wet.sum() > 500
    assert not (wet & room.soft(plan.cells)).any()
    # where the button is out of reach the robot sprays a little further round: that has to be asked for too
    spots = [s for r in rounds for s in r.spots]
    assert any(not plan.may_spray(s.base, a) for s in spots for a in np.linspace(-0.5, 0.35, 9))
    for s in spots:
        for a in np.linspace(-0.5, 0.35, 9):
            if plan.may_spray(s.base, a):
                assert not room.soft(plan.cells[plan.stroke_cells(s.base, coverage.Stroke(a, 0.9, plan.mop.spray[0]), shrink=0.0, half=plan.mop.spray[1])]).any()


def test_mopping_keeps_out_of_a_zone_to_keep_dry():
    """Drawn on the phone: the same planner leaves it dry, and still does most of the rest."""
    from types import SimpleNamespace

    from homebot import coverage, skills
    from homebot.app.zones import Zones
    from room import make_room

    skills.load_candidates()
    from homebot.skills.candidates.mopping import _keep_dry

    room, z = make_room(0), Zones()
    z.add([[0.2, -0.4], [1.0, -0.4], [1.0, 0.4], [0.2, 0.4]], "keep_dry")
    ctx = SimpleNamespace(memory={"keep_dry": lambda p: z.dry(p, 0.06)})
    assert _keep_dry(SimpleNamespace(memory={}), SimpleNamespace(coverings=[])) is None
    L, y = room.length / 2, room.door[0]
    plan = coverage.FloorPlanner(room, coverage.Mop(), soft=_keep_dry(ctx, SimpleNamespace(coverings=[])))
    rounds = coverage.plan_rounds(plan, (-L - 0.6, y, 0.0), (-L - 0.6, y, 0.0), rounds=1, min_new=40)
    wet = np.any([plan.wet_cells(s.base, s.strokes) for r in rounds for s in r.spots], axis=0)
    dry = z.dry(plan.cells)
    assert (dry & room.free_cells(plan.cells, 0.0, legs=True)).sum() > 50 and not (wet & dry).any()  # floor that it would have mopped
    assert wet.sum() > 500
