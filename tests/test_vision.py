"""robot/vision without the detector (which needs a 650 MB download): the outlines come from
the simulator here, and the depth faults and the pose fitting are what is tested."""

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # must be set before mujoco loads
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "robot"), str(REPO / "robot" / "aharobot"), str(REPO / "sim" / "dish_unloading")]
import variants  # noqa: E402
from dish_unloading import scene  # noqa: E402
from dish_unloading.items import ITEM_TYPES  # noqa: E402
from vision.camera import Camera  # noqa: E402
from vision.detector import PROMPTS, Detection  # noqa: E402
from vision.locate import WORD, Locator  # noqa: E402

PLACES = {"side_plate": (-0.85, 0.38), "bowl": (-0.60, 0.40), "mug": (-0.42, 0.40), "glass": (-0.88, 0.12),
          "fork": (-0.62, 0.20), "spoon": (-0.62, 0.10)}


@pytest.fixture(scope="module", params=["tall_stock_gripper", "pitch"])
def view(request):
    items = []
    for t, (x, y) in PLACES.items():
        s = ITEM_TYPES[t]
        z = scene.COUNTER_Z + {"plate": s.dims[1] / 2 + 0.002, "hollow": 0.002}.get(s.kind, 0.012)
        items.append(scene.PlacedItem(f"{t}_0", t, np.array([x, y, z]), np.array([1.0, 0, 0, 0]), "counter"))
    m = variants.attach(scene.build_mjcf(scene.Layout(0, {}, {}, items), gripper=False), request.param).compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, request.param, base=(-0.62, -0.55, np.pi / 2), lift=0.6)
    mujoco.mj_step(m, d, 300)
    return m, d


def outlines(m, d, cam):
    seg = cam._render(d, "seg")
    body = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, m.geom_bodyid[seg[..., 0]], 0)
    return {t: body == m.body(f"{t}_0").id for t in PLACES}


@pytest.mark.parametrize("depth", ["pair", "active"])
def test_depth_fails_on_glass_and_shiny_metal_but_not_on_china(view, depth):
    m, d = view
    cam = Camera(m, depth=depth)
    fr, seen = cam.see(d), outlines(m, d, cam)
    cam.close()
    missing = {t: np.mean(fr.depth[k] == 0) for t, k in seen.items()}
    assert missing["glass"] > 0.3 and missing["spoon"] > 0.2
    assert missing["side_plate"] < 0.1
    err = fr.points(seen["side_plate"])[:, 2] - (scene.COUNTER_Z + ITEM_TYPES["side_plate"].dims[1])
    assert abs(np.median(err)) < 0.02 and np.std(err) > 0.0005


def test_finds_pose_and_type_from_outlines(view):
    m, d = view
    cam = Camera(m, perfect=True)
    fr, seen = cam.see(d), outlines(m, d, cam)
    cam.close()
    loc = Locator(ITEM_TYPES, scene.COUNTER_Z)
    for t, mask in seen.items():
        v, u = np.nonzero(mask)
        words = {w: 0.1 for w in PROMPTS} | {WORD.get(t, t): 0.5}
        det = Detection(t, 0.5, np.array([u.min(), v.min(), u.max(), v.max()], float), [mask], words)
        b = d.body(f"{t}_0")
        o = loc.locate(fr, det, types=[t])
        assert np.linalg.norm(o.pos[:2] - b.xpos[:2]) < 0.006, t
        if ITEM_TYPES[t].kind == "cutlery":
            assert o.R[:, 0] @ b.xmat.reshape(3, 3)[:, 0] > 0.99, t
        else:
            assert o.resting in ("up", "flat"), t


def test_sees_the_handle_when_the_outline_stops_at_the_wall(view):
    m, d = view
    cam = Camera(m)
    fr, mask = cam.see(d), outlines(m, d, cam)["mug"].copy()
    cam.close()
    b = d.body("mug_0")
    v, u = np.nonzero(mask)
    box = np.array([u.min(), v.min(), u.max(), v.max()], float)
    rt, h = ITEM_TYPES["mug"].dims[1:3]
    side = b.xpos + rt * b.xmat.reshape(3, 3)[:, 0] + [0, 0, h / 2]  # the handle starts here
    mask[:, int(fr.project([side])[0, 0]):] = False
    det = Detection("mug", 0.5, box, [mask], {w: 0.1 for w in PROMPTS} | {"mug": 0.5})
    o = Locator(ITEM_TYPES, scene.COUNTER_Z).locate(fr, det, types=["mug"])
    assert o.resting == "up"
    assert o.R[:, 0] @ b.xmat.reshape(3, 3)[:, 0] > 0.98
