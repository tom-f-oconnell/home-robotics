import sys
from pathlib import Path

import mujoco

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "sim"):
    sys.path.insert(0, str(p))

from homebot import hygiene  # noqa: E402


def washes(*chores, **k):
    return [x for x in hygiene.plan(chores, **k) if "wash" in x]


def test_no_wash_between_clean_chores():
    assert washes("unload_dishwasher", "fold_laundry", start="clean") == []


def test_waste_then_food_is_washed_once_and_sanitized():
    w = washes("clean_litter_box", "unload_dishwasher")
    assert len(w) == 1 and w[0]["sanitize"] and w[0]["wash"] == ["right", "left"]


def test_two_dirty_chores_in_a_row_share_one_wash():
    assert len(washes("clean_litter_box", "take_out_trash")) == 1


def test_food_later_still_gets_sanitizer():
    w = washes("clean_litter_box", "fold_laundry", "unload_dishwasher")
    assert [x["sanitize"] for x in w] == [False, True]


def test_bleach_is_washed_off_without_more_bleach():
    w = washes("clean_with_bleach", "fold_laundry")
    assert len(w) == 1 and not w[0]["sanitize"]


def test_unknown_chore_is_treated_as_dirty_and_delicate():
    assert len(washes("something_new")) == 2


def test_every_recorded_task_has_a_rule():
    tasks = {p.stem for p in (REPO / "homebot" / "tasks").glob("*.json")} - {"mop_room_chairs", "mop_room_rugs"}
    assert tasks <= set(hygiene.rules()["chores"])


def test_covers_sit_in_their_rack():
    from household import finger_covers as fc

    m = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom type="plane" size="1 1 .1"/>{fc.rack()}{fc.covers()}</worldbody><contact>{fc.exclude()}</contact></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, 500)
    for n, s in (("cover_left", 1), ("cover_right", -1)):
        assert abs(d.body(n).xpos - fc.cover_place((0, 0, 0), s)).max() < 0.004
