"""Mapping a home (robot/mapping), without downloads, RTAB-Map or a renderer."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robot" / "mapping"))
import things  # noqa: E402
from floor_map import CELL, FREE, TAKEN, UNKNOWN, FloorMap, _no_joints, squareness, view  # noqa: E402
from route import Routes  # noqa: E402
from slam import compose, inverse, wrap  # noqa: E402

BODY = (-0.583, 0.070, 0.277)  # both robots' base
F, SIZE = 690.0, (720, 960)


def camera(height=1.6, down=math.radians(35), pan=0.0):
    c, s = math.cos(down), math.sin(down)
    R = np.array([[0, -s, c], [-1, 0, 0], [0, -c, -s]])  # right, down, ahead in the robot's frame
    Z = np.array([[math.cos(pan), -math.sin(pan), 0], [math.sin(pan), math.cos(pan), 0], [0, 0, 1]])
    return np.array([0.0, 0, height]), Z @ R


def picture_of(boxes, cam, floor=lambda x, y: 0.0, rng=None):
    """Depth picture of a level floor with boxes (x0, x1, y0, y1, top) on it."""
    h, w = SIZE
    v, u = np.mgrid[0:h, 0:w]
    ray = np.stack([(u - w / 2 + 0.5) / F, (v - h / 2 + 0.5) / F, np.ones((h, w))], -1) @ cam[1].T
    o = cam[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ray[..., 2] < -1e-6, -o[2] / ray[..., 2], np.inf)
        for x0, x1, y0, y1, top in boxes:
            a = (np.array([x0, y0, 0]) - o) / ray
            b = (np.array([x1, y1, top]) - o) / ray
            n, f = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
            t = np.where((n < f) & (n > 0) & (n < t), n, t)
    z = np.where(np.isfinite(t) & (t < 6), t, 0.0)
    return z if rng is None else np.where(z > 0, z + 0.25 * z**2 / 66 * rng.standard_normal(z.shape), 0)


def test_a_can_near_the_robot_is_on_the_map_and_bare_floor_is_bare():
    cam = camera()
    d = picture_of([(1.5, 1.6, -0.05, 0.05, 0.045), (2.9, 3.5, -1.0, 1.0, 2.5)], cam, rng=np.random.default_rng(0))
    m = FloorMap(12)
    m.add(1, view(d, F, cam, BODY))
    st = m.draw({1: np.zeros(3)})
    at = lambda x, y: st[tuple(m.cell((x, y))[::-1])]  # noqa: E731
    assert at(1.525, 0.0) == TAKEN and at(2.925, 0.3) == TAKEN
    i = m.cell([(x, y) for x in np.arange(1.2, 2.7, 0.05) for y in (-0.4, 0.4)])
    assert (st[i[:, 1], i[:, 0]] == FREE).mean() > 0.97
    assert at(-2.0, 0.0) == UNKNOWN


def test_the_map_survives_a_tilted_camera():
    true, believed = camera(), camera(down=math.radians(35.6))  # its mounting is 0.6 degrees off
    d = picture_of([], true, rng=np.random.default_rng(1))
    v = view(d, F, believed, BODY)
    assert (v.stuff > 0).mean() < 0.01


def test_the_map_moves_with_the_pictures():
    cam = camera()
    d = picture_of([(1.5, 1.8, -0.1, 0.1, 0.4)], cam)
    m = FloorMap(12)
    m.add(1, view(d, F, cam, BODY))
    m.draw({1: np.zeros(3)})
    st = m.draw({1: np.array([0.5, 0.0, math.pi / 2])})
    x, y = compose((0.5, 0, math.pi / 2), (1.55, 0, 0))[:2]
    assert st[tuple(m.cell((x, y))[::-1])] == TAKEN
    assert st[tuple(m.cell((1.55, 0))[::-1])] != TAKEN


def rooms(gap):
    """Two rooms with a doorway `gap` wide between them."""
    m = FloorMap(10)
    st = np.full((m.n, m.n), TAKEN, np.uint8)
    gx, gy = m.centre(*np.meshgrid(np.arange(m.n), np.arange(m.n)))
    st[(np.abs(gx) < 3) & (np.abs(gy) < 2)] = FREE
    st[(np.abs(gx) < 0.05) & (np.abs(gy) > gap / 2)] = TAKEN
    return m, st


@pytest.mark.parametrize("gap, through", [(0.90, True), (0.50, False)])
def test_it_goes_through_a_door_only_if_it_fits(gap, through):
    m, st = rooms(gap)
    r = Routes(st, m, (-1.5, 0.0, 0.0), BODY)
    k = r.node(np.array([1.6, 0.8, 0.0]))
    assert k is not None and np.isfinite(r.dist[k]) == through
    if not through:
        return
    way = r.way(k)
    for a, b in zip(way, way[1:]):  # only turns on the spot and straight drives along the heading, never through anything
        d = b - a
        if np.hypot(*d[:2]) > 1e-6:
            assert abs(d[2]) < 1e-9 and abs(math.sin(math.atan2(d[1], d[0]) - a[2])) < 1e-6
        for t in np.linspace(0, 1, 5):
            p = np.array([*(a + t * d)[:2], a[2]])
            for u in np.linspace(BODY[0], BODY[1], 9):
                for v in (-BODY[2], 0, BODY[2]):
                    q = compose(p, (u, v, 0))
                    assert st[tuple(m.cell(q)[::-1])] == FREE


def test_poses():
    a = np.array([1.0, 2, 0.7])
    assert np.allclose(compose(a, inverse(a)), 0)


def test_sightings_of_one_thing_are_put_together():
    words = {"dishwasher": (("x",), 0.35, 1.0), "knife block": (("x",), 0.05, 0.4)}
    hit = lambda x, p: dict(k=x, box=np.zeros(4), p=np.array(p), lo=np.array([x, 0, 0]), hi=np.array([x + 0.6, 0.6, 0.85]), edge=False)  # noqa: E731
    f = things.gather([hit(0, [0.3, 0.1]), hit(0.05, [0.35, 0.0]), hit(3, [0.4, 0])], words, list(words), words)
    best = things.where(f, "dishwasher")
    assert abs(best.pos[0] - 0.32) < 0.05 and best.score > 0.3 and len(best.seen) == 2


def test_one_clear_look_beats_many_vague_ones_and_a_guess_says_so():
    words = {"litter box": (("x",), 0.25, 0.75), "laundry basket": (("x",), 0.25, 0.9), "trash can": (("x",), 0.15, 0.8)}
    wanted = {k: words[k] for k in ("litter box", "laundry basket")}
    hit = lambda x, p: dict(k=0, box=np.zeros(4), p=np.array(p), lo=np.array([x, 0, 0]), hi=np.array([x + 0.5, 0.5, 0.5]), edge=False, far=1.5)  # noqa: E731
    hamper = [hit(0, [0.3, 0.6, 0.4])] * 3 + [hit(0, [0.35, 0.2, 0.3])] * 30
    f = things.gather(hamper + [hit(3, [0.3, 0.05, 0.45])] * 3 + [hit(6, [0.05, 0.01, 0.5])], words, list(words), wanted)
    assert abs(things.where(f, "laundry basket").pos[0] - 0.25) < 0.1 and abs(things.where(f, "litter box").pos[0] - 3.25) < 0.1
    assert things.where(f, "litter box").entry(1)["location"]["known"]
    f = things.gather([hit(6, [0.05, 0.01, 0.5])], words, list(words), wanted)
    assert not things.where(f, "litter box") or not things.where(f, "litter box").entry(1)["location"]["known"]


def test_a_low_basket_is_no_litter_box():
    words = {k: things.WANTED[k] for k in ("litter box", "laundry basket")} | {"box": (("x",), 0.0, 9.0)}
    hit = lambda x, top, p: dict(k=0, box=np.zeros(4), p=np.array(p), lo=np.array([x, 0, 0]), hi=np.array([x + 0.5, 0.4, top]), edge=False, far=1.5)  # noqa: E731
    f = things.gather([hit(0, 0.23, [0.6, 0.45, 0.4]), hit(3, 0.42, [0.25, 0.1, 0.5])], words, list(words), things.WANTED)
    assert things.where(f, "litter box").pos[0] > 3 and things.where(f, "laundry basket").pos[0] < 1


def test_a_flat_thing_is_seen_by_its_colour_and_a_board_joint_is_not():
    cam = camera()
    d = picture_of([], cam, rng=np.random.default_rng(2))
    h, w = SIZE
    v, u = np.mgrid[0:h, 0:w]
    ray = np.stack([(u - w / 2 + 0.5) / F, (v - h / 2 + 0.5) / F, np.ones((h, w))], -1) @ cam[1].T
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = -cam[0][2] / ray[..., 2] * ray[..., 0], -cam[0][2] / ray[..., 2] * ray[..., 1]
    rgb = np.full((h, w, 3), (150, 110, 80), np.uint8)
    rgb[np.abs(x - 2.0) < 0.008] = (30, 20, 15)
    rgb[(np.abs(x - 1.5) < 0.012) & (np.abs(y) < 0.1)] = (200, 200, 205)
    m = FloorMap(12)
    m.add(1, view(d, F, cam, BODY, rgb=rgb))
    st = m.draw({1: np.zeros(3)})
    at = lambda x, y: st[tuple(m.cell((x, y))[::-1])]  # noqa: E731
    assert sum(at(1.5 + dx, 0.0) == TAKEN for dx in (-0.03, 0.02)) >= 1
    i = m.cell([(2.0 + dx, y) for y in np.arange(-0.7, 0.7, 0.05) for dx in (-0.02, 0.02)])
    assert (st[i[:, 1], i[:, 0]] == TAKEN).mean() < 0.05


def test_the_map_is_squared_up_with_the_walls():
    rng = np.random.default_rng(0)
    w = np.r_[np.c_[rng.uniform(-2, 2, 3000), np.full(3000, 1.5)], np.c_[np.full(2000, 2.0), rng.uniform(-1, 1.5, 2000)]]
    t = math.radians(20)
    turned = w @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]) + rng.normal(0, 0.01, (5000, 2))
    assert abs(math.degrees(squareness([turned])) - 20) < 1.5


def test_finds_itself_by_the_shape_of_the_walls():
    """Where the wallpaper repeats, an L-shaped home still says where the robot is, and the half-turned answer comes out worse."""
    from floor_map import View
    from places import Places

    rng = np.random.default_rng(0)

    def scan(pose):
        bare, wall = [], []
        for a in np.arange(0, 2 * np.pi, 0.01):
            for r in np.arange(0.5, 4.5, 0.04):
                x, y = pose[0] + r * math.cos(a), pose[1] + r * math.sin(a)
                if (0 < x < 5 and 0 < y < 4) or (5 <= x < 7 and 0 < y < 2.5):
                    bare.append((x, y))
                else:
                    wall.append((x, y))
                    break
        d, w = np.array(bare + wall) - pose[:2], np.r_[np.zeros(len(bare)), np.ones(len(wall))]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        xy = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]] + rng.normal(0, 0.01, (len(d), 2))
        return View(xy, 1 - w, w, w * 1.5, None, np.ones(len(xy), bool))

    places = Places.__new__(Places)
    places.map = FloorMap()
    poses = {1: np.array([1.5, 2, 0]), 2: np.array([4, 1, 1.0]), 3: np.array([6, 1, 0.0])}
    for k, p in poses.items():
        places.map.add(k, scan(p))
    places.map.draw(poses)
    places.grids = None
    real, odom = np.array([3, 2.6, 2.0]), np.array([1, 2, 0.5])
    best, other = places.by_walls([(scan(real), odom)])
    off = compose(best[0], odom) - real
    assert np.hypot(*off[:2]) < 0.05 and abs(off[2]) < 0.03
    assert other[1] < best[1] - 0.12
    near = places.settle(scan(real), real + [0.08, -0.05, 0.03])  # and puts right a place that is a little off
    assert np.hypot(*(near - real)[:2]) < 0.045 and abs(near[2] - real[2]) < 0.02


def test_lines_up_a_box_and_says_which_way_it_faces():
    """A hood with an opening in one side, as the depth camera sees it from the front and from behind."""
    from shape import Shape

    X, Y, H, I = 0.24, 0.19, 0.38, np.eye(3)
    walls = [((-X, 0, H / 2), (0.004, Y, H / 2), I), ((X, 0, H / 2), (0.004, Y, H / 2), I), ((0, Y, H / 2), (X, 0.004, H / 2), I),
             ((0, 0, H), (X, Y, 0.004), I), ((0, 0, 0.03), (X, Y, 0.03), I), ((0, -Y, 0.06), (X, 0.004, 0.06), I),
             ((-0.175, -Y, H / 2), (0.065, 0.004, H / 2), I), ((0.175, -Y, H / 2), (0.065, 0.004, H / 2), I)]
    shape = Shape(walls, front=(0, -1))
    cam = camera(down=math.radians(38))
    for turned, seen in ((-math.pi / 2 - 0.3, True), (math.pi / 2, False)):  # its opening towards the robot, and away from it
        real = np.array([1.1, 0.05, turned])
        c, s = math.cos(real[2]), math.sin(real[2])
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        d = cast(walls, R, real, cam) + np.random.default_rng(1).normal(0, 0.006, SIZE)
        fit = shape.fit([(d, F, cam, np.zeros(3))], real[:2] + [0.08, -0.06])
        assert np.hypot(*(fit.pose - real)[:2]) < 0.03
        assert fit.sure == seen
        if seen:
            assert abs((fit.pose[2] - real[2] + math.pi) % (2 * math.pi) - math.pi) < math.radians(4)


def cast(boxes, R, at, cam):
    """Depth picture of boxes standing on a floor."""
    h, w = SIZE
    v, u = np.mgrid[0:h, 0:w]
    ray = np.stack([(u - w / 2 + 0.5) / F, (v - h / 2 + 0.5) / F, np.ones((h, w))], -1) @ cam[1].T
    z = np.where(ray[..., 2] < -1e-3, -cam[0][2] / np.minimum(ray[..., 2], -1e-3), 9.0)
    o, r = (cam[0] - [at[0], at[1], 0]) @ R, ray @ R
    for mid, half, _ in boxes:
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (np.array(mid) - half - o) / r, (np.array(mid) + half - o) / r
        near, far = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
        z = np.where((near < far) & (near > 0), np.minimum(z, near), z)
    return z


def _drive(bend):
    """Two rounds on a square; the map's headings drift by `bend` rad in all. Pairs: round two against round one, and one wrong pair."""
    true, drawn = {}, {}
    for k in range(40):
        side, along = divmod(k % 20, 5)
        corner = compose((0.0, 0.0, 0.0), [(0, 0, 0), (5, 0, math.pi / 2), (5, 5, math.pi), (0, 5, -math.pi / 2)][side])
        true[k] = compose(corner, (along, 0.0, 0.0))
        drawn[k] = true[k] if k == 0 else compose(drawn[k - 1], compose(compose(inverse(true[k - 1]), true[k]), (0, 0, bend / 40)))
    found = [(j, j + 20, compose(inverse(true[j]), true[j + 20]), 50) for j in range(0, 20, 3)] + [(2, 30, np.array([0.3, 0.2, 0.1]), 30)]
    return true, drawn, found


def test_a_bent_map_is_straightened_despite_a_wrong_pair():
    from tighten import tighten

    true, drawn, found = _drive(0.08)
    off = lambda p: max(np.hypot(*(p[k] - true[k])[:2]) for k in true)  # noqa: E731
    new, used = tighten(None, drawn, found)
    assert used == 7 and off(new) < 0.4 * off(drawn)


def test_a_good_map_is_left_alone():
    from tighten import tighten

    _, drawn, found = _drive(0.002)
    new, used = tighten(None, drawn, found)
    assert used == 0 and all((new[k] == drawn[k]).all() for k in drawn)


def test_a_grey_box_the_size_of_a_dishwasher_is_one_and_not_a_trash_can():
    words = {k: things.WANTED[k] for k in ("dishwasher", "fridge", "trash can")}
    hit = lambda size: dict(k=0, box=np.zeros(4), p=np.array([0.26, 0.41, 0.44]), lo=np.zeros(3), hi=np.array(size), edge=False, far=2.0)  # noqa: E731
    first = lambda size: max(things.gather([hit(size)] * 2, words, list(words), words), key=lambda f: f.score).name  # noqa: E731
    assert first([0.63, 0.62, 0.86]) == "dishwasher"
    assert first([0.35, 0.35, 0.6]) == "trash can"
    assert first([0.7, 0.7, 1.7]) == "fridge"


def test_wires_in_the_open_dishwasher_dont_count_against_it():
    """A box with its door down and a rack full of stray depths: found with the rack named as clutter, and turned the way that the map says."""
    from shape import Shape

    I = np.eye(3)
    boxes = [(np.array([0, 0.3, 0.45]), np.array([0.3, 0.02, 0.4]), I), (np.array([-0.3, 0.1, 0.45]), np.array([0.02, 0.2, 0.4]), I),
             (np.array([0.3, 0.1, 0.45]), np.array([0.02, 0.2, 0.4]), I), (np.array([0, -0.45, 0.15]), np.array([0.3, 0.33, 0.03]), I)]
    rack = (np.array([0, -0.3, 0.32]), np.array([0.25, 0.2, 0.12]), I)
    real, rng, cam = np.array([1.5, 0.1, -math.pi / 2 + 0.08]), np.random.default_rng(4), camera(1.5, 0.75)
    c, s = math.cos(real[2]), math.sin(real[2])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    d = cast(boxes, R, real, cam)
    wire = (cast([*boxes, rack], R, real, cam) < d - 0.01) & (rng.random(SIZE) < 0.5)
    d = d + rng.normal(0, 0.006, SIZE) - wire * rng.uniform(0.0, 0.2, SIZE)
    view, rough = [(d, F, cam, np.zeros(3))], real[:2] + [0.1, -0.08]
    with_it, without = (Shape(boxes, clutter=k).fit(view, rough, least=0.2, facing=real[2] + 0.1) for k in ([rack], []))
    assert with_it.sure and np.hypot(*(with_it.pose - real)[:2]) < 0.03 and abs(with_it.pose[2] - real[2]) < math.radians(4)
    assert with_it.score > without.score + 0.03


def room_and_passage(things):
    """A map of two rooms with a 0.9 m wide opening between them, and low things lying about: (x0, x1, y0, y1)."""
    m = FloorMap(12)
    gx, gy = m.centre(*np.meshgrid(np.arange(m.n), np.arange(m.n)))
    inside = (np.abs(gx) < 4) & (np.abs(gy) < 2)
    wall = inside & (np.abs(gx - 0.5) < 0.1) & (np.abs(gy) > 0.45)
    low = np.zeros_like(wall)
    for x0, x1, y0, y1 in things:
        low |= (gx > x0) & (gx < x1) & (gy > y0) & (gy < y1)
    st = np.where(~inside, UNKNOWN, np.where(wall | low, TAKEN, FREE)).astype(np.uint8)
    m.top[wall], m.top[low] = 2.0, 0.1
    return m, st


@pytest.mark.parametrize("things, which", [([(0.4, 0.6, -0.1, 0.1), (-1.0, -0.8, -0.1, 0.1)], (0.5, 0.0)),  # it can go round the first
                                           ([(0.4, 0.6, -0.1, 0.1), (-1.0, -0.8, 1.2, 1.4)], (0.5, 0.0)),  # the one in the opening, not the one beside
                                           ([(-1.0, -0.8, 1.2, 1.4)], None)])
def test_it_knows_which_loose_thing_is_in_its_way(things, which):
    from types import SimpleNamespace

    from clear_way import ClearWay, places

    m, st = room_and_passage(things)
    w = ClearWay(SimpleNamespace(map=m, pose=np.array([-2.0, 0.0, 0.0]), b=SimpleNamespace(body=BODY)))
    there = np.array([2.5, 0.0, 0.0])
    got = w.blocker(st, lambda s, r: r.node(there))
    if which is None:
        way = got and got[2][got[0].cells].min()
        assert got is None or way == 10**6
        return
    assert np.hypot(*(got[0].mid - which)) < 0.05
    floor = w._floor(st, got[0], got[2])
    stick = np.c_[np.linspace(-0.45, 0.45, 40), np.zeros(40)]  # 90 cm long: it fits only along something
    spots = places(floor, stick, which)
    assert len(spots) > 3
    for x, y, a in spots:
        i = m.cell(np.array([x, y]) + stick @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]))
        assert (got[2][i[:, 1], i[:, 0]] == 10**6).all() and (st[i[:, 1], i[:, 0]] == FREE).all()  # not on the way through, nor in a wall


@pytest.mark.parametrize("start", [(-1.5, 1.3, 0.0), (-1.5, -1.3, 0.0), (-0.3, 1.3, -math.pi / 2)])
def test_it_stands_square_to_the_opening_to_pick_up_what_lies_behind_it(start):
    """Slanting against the post there was no room left for the arms (house 77)."""
    from types import SimpleNamespace

    from clear_way import ClearWay, loose_things

    m, st = room_and_passage([(0.75, 0.95, -0.25, 0.25)])
    w = ClearWay(SimpleNamespace(map=m, pose=np.array(start), b=SimpleNamespace(body=BODY)))
    t = loose_things(m, st)[0]
    r = Routes(st, m, np.array(start), BODY, 0.05)
    x, y, a = r.pose(w.stand(t, r))
    assert x < 0.2 and abs(math.atan2(-y, t.mid[0] - x)) < 0.3 and abs(wrap(a)) < 0.6


def test_it_lays_a_thing_where_it_shuts_nothing_off():
    """Two openings, one on the way it is about to go and one that it will need later."""
    from types import SimpleNamespace

    from clear_way import ClearWay, loose_things

    m, st = room_and_passage([(0.3, 0.7, -0.2, 0.2)])
    gx, gy = m.centre(*np.meshgrid(np.arange(m.n), np.arange(m.n)))
    st[(np.abs(gx + 1.5) < 0.1) & (gy > -2) & (gy < 1.05)] = TAKEN  # a wall behind the robot with an opening of 0.95 m at its end
    st[(np.abs(gx + 1.5) < 0.1) & (gy > 1.95) & (gy < 2)] = TAKEN
    m.top[(np.abs(gx + 1.5) < 0.1) & (gy < 1.05)] = 2.0
    w = ClearWay(SimpleNamespace(map=m, pose=np.array([-0.5, 0.0, 0.0]), b=SimpleNamespace(body=BODY)))
    t = next(t for t in loose_things(m, st) if abs(t.mid[0] - 0.5) < 0.1)
    w.grow = 0.02
    free = (st == FREE) & (np.hypot(gx - 0.5, gy) < 3.0) & (np.hypot(gx - 0.5, gy) > 0.3)
    good = w.harmless(st, t, np.c_[gx[free], gy[free]], enough=100, tries=200)
    assert len(good) > 5
    for mid in ((0.5, 0.0), (-1.5, 1.5)):
        assert np.hypot(*(good - mid).T).min() > 0.35
    when = np.full((m.n, m.n), 10**6)  # and clear of the way it is going to take, while there is room elsewhere
    when[np.hypot(gx - good[0][0], gy - good[0][1]) < 0.1] = 3
    off = np.hypot(*(w.harmless(st, t, np.c_[gx[free], gy[free]], when, enough=100, tries=200) - good[0]).T)
    assert off.min() > t.size / 2 + 0.1


def test_parts_of_one_picture_are_no_second_look():
    """A whole litter box and, in the same picture, its handle and a corner: these must not pull its name down."""
    from things import WANTED, gather, where

    names = [*WANTED, "box", "plunger"]
    words = WANTED | {"box": ((), 0, 9), "plunger": ((), 0, 9)}

    def hit(k, lo, hi, **p):
        return dict(k=k, lo=np.array(lo), hi=np.array(hi), edge=False, far=1.5, box=None, p=np.array([p.get(n.replace(" ", "_"), 0.01) for n in names]))

    whole = [hit(k, (0, 0, 0.05), (0.47, 0.5, 0.42), box=0.33, litter_box=0.21) for k in (1, 2)]
    parts = [hit(1, (0.05, 0.05, 0.05), (0.4, 0.45, 0.4), plunger=0.09 + i / 100) for i in range(3)]
    alone, both = (where(gather(h, words, names, WANTED), "litter box") for h in (whole, whole + parts))
    assert alone.score > 0.12 and abs(both.score - alone.score) < 0.01


def test_what_it_carried_off_is_bare_floor_afterwards():
    cam = camera()
    m = FloorMap(12)
    m.add(1, view(picture_of([(1.5, 1.6, -0.05, 0.05, 0.045)], cam, rng=np.random.default_rng(0)), F, cam, BODY))
    poses = {1: np.zeros(3)}
    i = tuple(m.cell((1.525, 0.0))[::-1])
    assert m.draw(poses)[i] == TAKEN
    m.taken_away(poses, (1.55, 0.0), 0.2)
    m.laid.append((1.5, 0.8, 0.1))
    st = m.draw(poses)
    assert st[i] == FREE and st[tuple(m.cell((1.5, 0.8))[::-1])] == TAKEN


def test_it_doesn_t_keep_turning_into_the_same_chair():
    from types import SimpleNamespace

    from explore import Explorer

    e = Explorer.__new__(Explorer)
    e.b, e.map, e.hit_turning = SimpleNamespace(body=BODY), FloorMap(12), []
    st = np.full((e.map.n, e.map.n), FREE, np.uint8)
    p = np.array([0.0, 0.0, 0.7])
    e.hit_turning.append((0.01, 0.0, 0.72, 1.0))
    assert not e._hits(p, 0.3)
    e.hit_turning.append((0.0, 0.01, 0.68, 1.0))
    assert e._hits(p, 0.3) and not e._hits(p, -0.3) and not e._hits(p, 0.0) and not e._hits(p + [0.5, 0, 0], 0.3)
    tried = []
    for _ in range(12):
        a, _ = e._retreat(st, p, tried)
        assert a <= 0.05


def test_it_clears_the_way_to_the_goal_that_it_came_for():
    """Two things bar two openings. Close to the first, the other goal looks nearer: it must not go off to that one."""
    from types import SimpleNamespace

    from clear_way import ClearWay

    m, st = room_and_passage([(0.3, 0.7, -0.25, 0.25), (-2.2, -2.0, 1.3, 1.5)])
    goals, asked, done = [np.array([2.5, 0.0, 0.0]), np.array([-2.5, -1.0, 0.0])], [], []

    def pick(gone, r):  # another goal each time that it is asked
        asked.append(1)
        return r.node(goals[min(len(asked) - 1, 1)])

    e = SimpleNamespace(map=m, pose=np.array([-1.0, 0.0, 0.0]), b=SimpleNamespace(body=BODY), redraw=lambda: st, log=lambda s: None, last="",
                        go=lambda *a: True, see=lambda *a: None)
    w = ClearWay(e)
    w._aside = lambda st, t, when, entry: done.append(t.mid) or True
    assert w.open(pick) and len(done) == 1 and abs(done[0][0] - 0.5) < 0.1


def test_cords_stay_on_the_map_even_when_it_looks_for_any_way_on():
    """The last resort takes the strip under a door for floor, and what most pictures don't show, but not a ball of cords in the doorway."""
    low, tall = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    tall[30, :20] = tall[30, 40:] = True  # a wall with a door a metre wide
    share = np.where(tall, 0.0, 1.0)
    strip, cords, speck = low.copy(), low.copy(), low.copy()
    strip[30, 20:40] = True
    cords[20:22, 28:30] = True
    speck[10, 10:13] = True
    share[speck] = 0.5
    every = strip | cords | speck
    assert (_no_joints(every, tall) & cords).any()
    left = _no_joints(every, tall, share)
    assert left[cords].all() and not left[strip].any() and not left[speck].any()


@pytest.mark.parametrize("reach, close, right", [(True, 0.5, 1), (True, 0.0, 0), (False, 0.14, 0), (False, 0.5, 1)])
def test_a_second_look_only_changes_an_answer_for_a_better_one(monkeypatch, reach, close, right):
    """Its first answer for the sink is at 0; a second candidate at 1 scores `close` from close by. reach: whether it got a look at the first."""
    import closer
    from types import SimpleNamespace as N

    spots = [things.Found("sink", np.array([3.0 * i, 0, 0.8]), np.full(3, 0.2), s, thing=i, alone=s) for i, s in enumerate((0.24, 0.10))]
    at = []
    e = N(b=None, pose=None, last="no way there", go=lambda pick, *a, **k: reach or at[-1] > 0, carefully=lambda do: do())
    monkeypatch.setattr(closer, "candidates", lambda *a: (at.append(i) or c for i, c in enumerate(spots)))
    monkeypatch.setattr(closer, "from_close_by", lambda b, p, pos: [things.Found("sink", pos, np.full(3, 0.2), close if pos[0] > 1 else 0.05, also={"sink": 1})])
    got = closer.look_again(e, spots, ["sink"], log=lambda s: None).get("sink", spots[0])
    assert got.pos[0] == 3.0 * right


def test_the_final_checks_of_a_home():
    """A clean run passes; each thing that must never happen fails it by itself."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim" / "houses"))
    from score_home import of_map, of_search

    run = dict(pose_error_turned_to_fit_cm=[1, 5], moved=[dict(thing="sock", touched_itself=None)], bumped_into=[], ran_over=[], open_seen=0.99, open_m2=50)
    failed = lambda rows: [r[0] for r in rows if not r[1]]  # noqa: E731
    assert not failed(of_map(run))
    for change, name in ((dict(bumped_into=["wall"]), "no_bump"), (dict(ran_over=["sock"]), "ran_over_nothing"), (dict(open_seen=0.9), "floor_seen"),
                         (dict(pose_error_turned_to_fit_cm=[1, 20]), "knows_its_place"), (dict(moved=[dict(thing="sock", touched_itself=[1])]), "no_self_contact"),
                         (dict(moved=[dict(thing="sock")]), "no_self_contact")):
        assert failed(of_map(run | change)) == [name]
    items = lambda n: {str(i): dict(right=i < n) for i in range(10)}  # noqa: E731
    look = dict(before=items(8), after=items(9), bumped=[], ran_over=[])
    assert not failed(of_search(look)) and failed(of_search(look | dict(after=items(8)))) == ["items_found"] and failed(of_search(None))


def test_the_map_is_split_into_rooms_at_the_doorway_and_a_rug_is_a_patch_of_soft_floor():
    import rugs

    state, top = np.full((120, 160), TAKEN, np.uint8), np.full((120, 160), 2.0)
    for room in (np.s_[10:110, 10:80], np.s_[10:110, 84:150], np.s_[50:66, 78:86]):  # two rooms, and an 80 cm doorway between them
        state[room], top[room] = FREE, 0.0
    state[40:60, 30:50], top[40:60, 30:50] = TAKEN, 0.7  # a table doesn't split a room
    of = rugs.rooms(state, top)
    assert of.max() == 2 and of[20, 20] != of[20, 120] and (of[10:110, 10:30] == of[20, 20]).all() and (of[state != FREE] == 0).all()
    layer = np.where(state == FREE, rugs.HARD, rugs.UNSEEN)
    layer[70:90, 90:120], layer[20, 20] = rugs.SOFT, rugs.SOFT
    (mid, size), = rugs.rugs(layer, -3.0)
    assert np.allclose(mid, (-3 + 105 * CELL, -3 + 80 * CELL)) and np.allclose(size, (1.5, 1.0))


def test_a_stray_high_reading_does_not_make_a_fork_furniture():
    """A fork in front of a doorway of house 89 looked 1.4 m high through one bad bit of depth, and was left there."""
    import clear_way
    from floor_map import View

    m = FloorMap()
    g = np.stack(np.meshgrid(np.arange(-20, 20), np.arange(-20, 20)), -1).reshape(-1, 2) * CELL + CELL / 2
    fork, leg = (np.abs(g - at).max(1) < 0.06 for at in ((0.5, 0.5), (-0.5, -0.5)))
    for k in range(10):
        top = np.where(leg, 0.7, np.where(fork, 1.4 if k == 3 else 0.02, 0.0))
        m.views[k] = View(g, np.where(fork | leg, 0.0, 1.0), np.where(fork | leg, 1.0, 0.0), top, close=np.ones(len(g), bool))
    st = m.draw({k: np.zeros(3) for k in m.views})
    (t,) = clear_way.loose_things(m, st)
    assert np.allclose(t.mid, (0.5, 0.5), atol=0.06) and m.top[t.cells].min() > 1


def test_a_doorway_that_looks_like_wall_from_afar_is_worth_a_closer_look():
    """House 100: from 4 m the depth is so rough that an open doorway was filled in, with specks of floor behind it."""
    from types import SimpleNamespace

    from explore import Explorer

    m = FloorMap(12)
    gx, gy = m.centre(*np.meshgrid(np.arange(m.n), np.arange(m.n)))
    st = np.zeros((m.n, m.n), np.uint8)
    st[(np.abs(gx) < 2) & (np.abs(gy) < 2)] = FREE
    st[(np.abs(gx) < 2.1) & (np.abs(gy - 2.05) < 0.1)] = TAKEN
    m.top[st == TAKEN], m.near[:] = 1.4, 4.0
    e = Explorer.__new__(Explorer)
    e.map, e.given_up, e.b = m, [], SimpleNamespace(body=BODY)
    assert not e.far_walls(st)
    specks = (np.abs(gx - 1) < 0.5) & (gy > 2.2) & (gy < 3.2) & (np.random.default_rng(0).random(gx.shape) < 0.4)
    st[specks], m.bare[specks] = FREE, 0.4
    got = e.far_walls(st)
    assert got and all(abs(q[0] - 1) < 1 and abs(q[1] - 2) < 0.2 for q in got)
    m.near[:] = 2.0  # seen from nearer, it is what it looks like
    assert not e.far_walls(st)


def test_it_gives_up_a_trip_that_goes_to_and_fro():
    from types import SimpleNamespace

    from explore import Explorer

    class Undecided(Explorer):
        def __init__(self):
            self.map, self.b, self.at, self.moves, self.poses = FloorMap(12), SimpleNamespace(body=BODY), np.zeros(3), 0, {}

        pose = property(lambda self: self.at.copy())
        redraw = lambda self: np.where(np.hypot(*self.map.centre(*np.meshgrid(np.arange(self.map.n), np.arange(self.map.n)))) < 4, FREE, UNKNOWN)  # noqa: E731
        wider = lambda self, st: st  # noqa: E731
        _on_to = lambda self, st, p, way: (0.0, 0.14 if p[0] < 0.1 else -0.14)  # noqa: E731
        _hits = lambda self, p, a: False  # noqa: E731
        see = lambda self, *a: None  # noqa: E731

        def ahead(self, s):
            self.at[0] += s
            self.moves += 1

    e = Undecided()
    assert not e.go(lambda r: r.node(np.array([2.5, 0.0, 0.0]))) and e.last == "to and fro" and e.moves < 15


@pytest.mark.parametrize("high,seen", [(0.34, True), (1.5, False)])
def test_it_looks_over_a_teddy_bear_in_a_doorway(high, seen):
    from types import SimpleNamespace

    from explore import Explorer
    from route import Routes

    m = FloorMap(12)
    gx, gy = m.centre(*np.meshgrid(np.arange(m.n), np.arange(m.n)))
    st = np.where((np.abs(gx) < 2) & (gy > -2) & (gy < 1.2), FREE, UNKNOWN)
    wall = (np.abs(gx) < 2) & (np.abs(gy - 1.0) < 0.08) & (np.abs(gx) > 0.4)
    thing = (np.abs(gx) < 0.38) & (np.abs(gy - 1.0) < 0.15)
    st[(np.abs(gx) > 0.4) & (gy > 1.0)] = UNKNOWN  # beyond the doorway it has seen a bit of floor
    st[wall | thing] = TAKEN
    m.top[:], m.top[wall], m.top[thing] = 0.0, 2.0, high
    m.tall[wall], m.low[~wall], m.tall[thing] = 1, 1, float(high > 1)
    m.near[:] = 1.0
    e = Explorer.__new__(Explorer)
    e.map, e.given_up, e.b = m, [], SimpleNamespace(body=BODY)
    end = [(0.0, 1.45, 0.9, None)]  # the end of the floor behind it
    assert bool(e.next_goal(st, Routes(st, m, np.array([0.0, -1.0, math.pi / 2]), BODY, 0.05), edges=end)) is seen


def test_it_takes_faint_marks_for_floor_only_if_there_is_no_other_way():
    from types import SimpleNamespace

    from explore import Explorer

    for works_carefully, tries in ((True, [False]), (False, [False, True])):
        e, had = Explorer.__new__(Explorer), []
        e.map, e.redraw = SimpleNamespace(bold=True), lambda: None
        assert e.carefully(lambda: had.append(e.map.bold) or e.map.bold or works_carefully)
        assert had == tries and e.map.bold


def test_on_a_bent_map_a_small_thing_is_where_the_last_pictures_show_it():
    import clear_way

    cam = camera()
    v = view(picture_of([(1.5, 1.6, -0.05, 0.05, 0.045)], cam, rng=np.random.default_rng(0)), F, cam, BODY)
    m, poses = FloorMap(12), {}
    for k in range(50):  # the map has the place where the first 40 pictures were taken 25 cm beside where it was
        m.add(k, v)
        poses[k] = np.array([0.0, 0.25 if k < 40 else 0.0, 0.0])
    st = m.draw(poses)
    got = clear_way.just_seen(m, st, poses)
    x, y = m.cell((1.525, 0.0))
    assert st[y, x] == FREE and got[y, x] == TAKEN and (got != st).sum() < 20
