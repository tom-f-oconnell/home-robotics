"""homebot/surfaces.py: strokes of a duster or cloth round the things on a top. Plain geometry."""

import math

import numpy as np

from homebot.surfaces import Cover, Thing, Tool, Top

PAD = Tool(half=(0.03, 0.05), parts=((0.0, 0.03, 0.02, 0.02), (0.1, 0.03, 0.06, 0.02)), angles=(0.0, 0.5, -0.5), room=0.005)


def wipe(cover, tool=PAD, **k):
    gen, out = cover.strokes(tool, **k), []
    try:
        s = next(gen)
        while True:
            out.append(s)
            cover.tick(s)
            s = gen.send(True)
    except StopIteration:
        return out


def test_an_empty_top_is_covered_whole():
    c = Cover(Top("table", (1.0, 2.0, 0.7), (0.4, 0.2), yaw=0.6))
    assert wipe(c) and c.share() > 0.97 and c.blocked_by() == {}


def test_strokes_keep_off_things_and_say_what_is_in_the_way():
    top = Top("table", (0, 0, 0.7), (0.4, 0.2))
    c = Cover(top, [Thing("vase", (0.1, 0.0), (0.04, 0.04), 0.3, 0.3)])
    for s in wipe(c):
        for t in np.linspace(0, 1, 20):
            assert c.fits(PAD, s.angle, [np.asarray(s.a) + t * np.subtract(s.b, s.a)])[0]
    assert 0.8 < c.share() < 1.0
    assert set(c.blocked_by()) == {"vase"} and c.blocked_by()["vase"] >= 0.0060
    bare = Cover(top)
    wipe(bare)
    assert bare.share() > c.share()


def test_a_low_shelf_keeps_the_tool_out_and_walls_keep_it_off():
    low = Cover(Top("shelf", (0, 0, 0.7), (0.4, 0.15), ceiling=0.05, closed=("back", "left", "right")))
    assert wipe(low) == [] or low.share() < 0.5
    c = Cover(Top("shelf", (0, 0, 0.7), (0.4, 0.15), ceiling=0.3, closed=("back", "left", "right")))
    for s in wipe(c):
        assert all(abs(p[0]) <= 0.4 - 0.03 - PAD.room + 1e-6 for p in (s.a, s.b))


def test_a_refused_stroke_is_made_up_for_by_others():
    c = Cover(Top("table", (0, 0, 0.7), (0.3, 0.15)))
    gen = c.strokes(PAD)
    first = next(gen)
    again = gen.send(False)
    assert (again.a, again.b, again.angle) != (first.a, first.b, first.angle)
    assert again.mask.sum() > 0 and c.share() == 0


def test_ways_go_round_a_thing_and_start_at_the_front_edge():
    c = Cover(Top("table", (0, 0, 0.7), (0.4, 0.2)), [Thing("lamp", (0.0, -0.05), (0.05, 0.05), 0, 0.5)])
    w = c.ways(PAD, 0.04)
    w.start(0.0, (-0.25, 0.1))
    way = w.way(0.0, (0.25, 0.1))
    assert way[0][1][0] < -0.2 and way[-1][1][0] > 0.2
    assert all(c.fits(PAD, a, [p], 0.04)[0] for a, p in way)
    edge = w.edge(0.0, (0.25, 0.1))
    assert edge[0][1][1] <= -0.2 and math.dist(edge[-1][1], (0.25, 0.1)) < 0.03


def test_press_ticks_only_what_lies_under_the_pad():
    c = Cover(Top("table", (0.5, 0, 0.7), (0.2, 0.1), yaw=math.pi / 2))
    hit = c.press([(0.45, -0.05), (0.55, -0.05), (0.55, 0.05), (0.45, 0.05)])
    assert abs(len(hit) * c.area - 0.01) < 0.0015
    assert abs(c.share() - 0.125) < 0.02
