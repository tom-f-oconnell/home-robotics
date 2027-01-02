"""Dusting: where the arm gets the duster, what may be moved, and one short run with a thing moved aside."""


import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from homebot import skills  # noqa: E402
from homebot.scenes import SCENES  # noqa: E402
from homebot.surfaces import Cover  # noqa: E402

skills.load_candidates()
import homebot.skills.candidates.dusting as du  # noqa: E402
from homebot.skills.candidates.set_aside import can_move, places, top_of  # noqa: E402


@pytest.fixture(scope="module")
def room():
    ctx, env, _ = SCENES["dust_room"].setup(0, None)
    return ctx, env


def test_things_stand_still_on_their_tops(room):
    ctx, _ = room
    for k, name in ctx.memory["on_top"].items():
        assert top_of(ctx, k).name == name
        assert ctx.truth.pose(k)[1][2, 2] > 0.99


def test_what_may_be_moved(room):
    ctx, _ = room
    assert can_move(ctx, "candle") == (True, ("", ""))
    got = {k: can_move(ctx, k)[1][0] for k in ("lamp", "tv", "books_a", "vase", "figurine")}
    assert got["vase"] == "fragile" and got["figurine"] == "out_of_reach"  # the figurine has a shelf close above it
    assert got["lamp"] == got["tv"] == "hot_or_plugged_in" and got["books_a"] == "too_heavy"


def test_a_place_aside_is_free_and_out_of_the_way(room):
    ctx, _ = room
    top = ctx.memory["tops"]["dresser"]
    at = ctx.world.pose("candle")[0][:2]
    spots = places(ctx, "candle", top, [at])
    assert spots and all(np.hypot(*(np.array(s) - at)) > 0.08 for s in spots[:5])
    assert all(np.all(np.abs(top.local(s)) < top.half) for s in spots)


def test_strokes_planned_for_every_top_keep_off_things(room):
    ctx, _ = room
    for name in ("dresser", "bookcase_2"):
        cov = Cover(ctx.memory["tops"][name], du.things_on(ctx, name))
        n = 0
        for s in cov.strokes(du.TOOL):
            for t in np.linspace(0, 1, 8):
                assert cov.fits(du.TOOL, s.angle, [np.asarray(s.a) + t * np.subtract(s.b, s.a)])[0]
            cov.tick(s)
            n += 1
        assert n > 3 and cov.share() > 0.68  # was 0.70: strokes now end 10 mm further from the back of a shelf, where the tip got stuck and turned the duster


def test_the_left_arm_gets_the_duster_over_low_and_high_tops(room):
    ctx, _ = room
    lo, hi = du.Duster(ctx, "left").heights()
    assert lo - du.HAND_UP < 0.45 and hi - du.HAND_UP > 1.8
