"""The robot maps a house it has never seen, by itself, and the result is scored.

    export MUJOCO_GL=egl HOMEBOT_HEAD=oakd
    python sim/houses/map_house.py --house 5 --robot tall_onepost [--seed 0] [--junk 12] [--out outputs/houses]

Writes <out>/<house>_<robot>_<seed>/: map.png (next to the real floor plan), run.json (scores), map.npz, home.db (RTAB-Map's own
map) and shots/ (the pictures, for find_things.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parents[1] / "robot" / "mapping")) if p not in sys.path]
import house as hs  # noqa: E402
from explore import Explorer  # noqa: E402
from floor_map import CELL, FREE, TAKEN, UNKNOWN  # noqa: E402
from route import Routes  # noqa: E402
from sim_base import SimBase, free_start  # noqa: E402
from slam import Slam, compose, inverse, wrap  # noqa: E402


class TrueFloor:
    """The real floor in the clothes of a FloorMap, to ask where the base could have gone."""

    def __init__(self, tr, junk_ok=True):
        self.n = 2 * (max(tr.height.shape) // 2 + 1)
        self.x0, self.y0 = tr.x0, tr.y0
        self.st = np.full((self.n, self.n), TAKEN, np.uint8)
        a = tr.height < (0.16 if junk_ok else 0.004)
        self.st[: a.shape[0], : a.shape[1]][a] = FREE

    def cell(self, p):
        return np.floor((np.asarray(p)[..., :2] - [self.x0, self.y0]) / CELL).astype(int)

    def centre(self, ix, iy):
        return self.x0 + (np.asarray(ix) + 0.5) * CELL, self.y0 + (np.asarray(iy) + 0.5) * CELL


def without_loose(h, b):
    """The true heights of the floor with everything that could be picked up gone."""
    t = h.truth
    H = t.height.copy()
    for _, c, q in b.loose():
        lo, hi = t.cell(c - q), t.cell(c + q)
        here = H[lo[1]: hi[1] + 1, lo[0]: hi[0] + 1]
        here[here < c[2] + q[2] + 0.03] = 0
    return H


def reachable(h, start, body, grow=0.05, height=None):
    """Cells of floor the base could cover, really: bool like truth.height."""
    import cv2
    from route import HEAD, STEP, _mask

    f = TrueFloor(h.truth if height is None else replace(h.truth, height=height), junk_ok=False)
    r = Routes(f.st, f, start, body, grow)
    ox, oy = round((r.f.x0 - f.x0) / CELL), round((r.f.y0 - f.y0) / CELL)
    got = np.zeros((f.n, f.n), np.float32)
    for k in range(16):
        ok = np.zeros((f.n, f.n), np.float32)
        iy, ix = np.nonzero(np.isfinite(r.dist3[k]))
        ok[iy * STEP + oy, ix * STEP + ox] = 1
        got = np.maximum(got, cv2.filter2D(ok, -1, _mask(body, HEAD[k], 0.0)[::-1, ::-1]) > 0.5)
    ny, nx = h.truth.height.shape
    return got[:ny, :nx] > 0.5


def score(h, e, st, start, body, open_floor=None):
    tr = h.truth
    ny, nx = tr.height.shape
    gx, gy = np.meshgrid(tr.x0 + (np.arange(nx) + 0.5) * CELL, tr.y0 + (np.arange(ny) + 0.5) * CELL)
    inv = inverse(e.start)
    c, s = math.cos(inv[2]), math.sin(inv[2])
    i = e.map.cell(np.stack([inv[0] + c * gx - s * gy, inv[1] + s * gx + c * gy], -1))
    ok = ((i >= 0) & (i < e.map.n)).all(-1)
    got = np.where(ok, st[np.clip(i[..., 1], 0, e.map.n - 1), np.clip(i[..., 0], 0, e.map.n - 1)], UNKNOWN)
    reach = reachable(h, start, body)
    out = dict(reachable_m2=round(reach.sum() * CELL**2, 1), reachable_seen=round(float((got[reach] != UNKNOWN).mean()), 3),
               reachable_wrongly_taken=round(float((got[reach] == TAKEN).mean()), 3))
    if open_floor is None:
        open_floor = h.truth.height
    all_of_it = reachable(h, start, body, height=open_floor)  # what it could get to if nothing loose lay about
    out |= dict(open_m2=round(all_of_it.sum() * CELL**2, 1), open_seen=round(float((got[all_of_it] != UNKNOWN).mean()), 3))
    reach = reach | all_of_it
    rooms = {}
    for name, _ in tr.rooms:
        mine = np.array([[reach[a, b] and tr.room_of(gx[a, b], gy[a, b]) == name for b in range(0, nx, 3)] for a in range(0, ny, 3)])
        g = got[::3, ::3][mine]
        rooms[name] = [round(mine.sum() * 9 * CELL**2, 1), round(float((g != UNKNOWN).mean()), 2) if len(g) else None]
    out["rooms_reachable_m2_and_share_seen"] = rooms
    pos, turn = pose_errors(e)
    out |= dict(pose_error_cm=[round(100 * float(np.median(pos)), 1), round(100 * float(np.max(pos)), 1)],
                heading_error_deg=[round(float(np.degrees(np.median(turn))), 2), round(float(np.degrees(np.max(turn))), 2)])
    junk = {}
    for t in h.things:
        if t.kind != "junk":
            continue
        a = (np.abs(gx - t.pos[0]) < t.half[0]) & (np.abs(gy - t.pos[1]) < t.half[1]) & (tr.height > 0.004)
        junk[t.name] = dict(high_cm=round(200 * t.half[2], 1), on_map=round(float((got[a] == TAKEN).mean()), 2) if a.any() else None,
                            seen=round(float((got[a] != UNKNOWN).mean()), 2) if a.any() else None)
    out["junk"] = junk
    return out, got


def pose_errors(e):
    pos, turn = [], []
    for k, p in e.poses.items():
        if k in e.true_at:
            t = compose(inverse(e.start), e.true_at[k])
            pos.append(math.hypot(*(p - t)[:2])), turn.append(abs(wrap(p[2] - t[2])))
    return np.array(pos), np.array(turn)


def picture(h, e, got, path, title=""):
    import cv2

    tr = h.truth
    top = hs.top_view(h, 1000)
    H, W = top.shape[:2]
    im = np.full((*got.shape, 3), 120, np.uint8)
    im[got == FREE] = (245, 245, 245)
    im[got == TAKEN] = (40, 40, 60)
    im = cv2.resize(im[::-1], (W, H), interpolation=cv2.INTER_NEAREST)
    k = W / (tr.height.shape[1] * CELL)
    at = lambda p: (int((p[0] - tr.x0) * k), int(H - (p[1] - tr.y0) * k))  # noqa: E731
    ids = [i for i in sorted(e.poses) if i in e.true_at]
    for a, b in zip(ids, ids[1:]):
        cv2.line(im, at(compose(e.start, e.poses[a])), at(compose(e.start, e.poses[b])), (230, 90, 40), 2, cv2.LINE_AA)
        cv2.line(top, at(e.true_at[a]), at(e.true_at[b]), (230, 90, 40), 2, cv2.LINE_AA)
    cv2.circle(im, at(e.start), 8, (30, 150, 60), -1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.hstack([top, np.full((H, 12, 3), 255, np.uint8), im])[..., ::-1])


class Recorder(Explorer):
    """An Explorer that also notes where it really was, for scoring."""

    def __init__(self, base, slam, start, folder, **k):
        super().__init__(base, slam, **k)
        self.folder = folder
        self.start, self.true_at = np.asarray(start, float), {}

    def see(self, *a, **k):
        x = super().see(*a, **k)
        self.true_at[x.id] = self.b.true.copy()
        s = self.shots[x.id]  # straight to disk: 300 pictures are over a gigabyte
        cv2.imwrite(str(self.folder / f"{x.id:04d}.jpg"), s.rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
        cv2.imwrite(str(self.folder / f"{x.id:04d}.png"), s.depth)
        s.rgb = s.depth = None
        return x

    def pictures(self):
        return OnDisk(self.shots, self.folder)


class OnDisk(Mapping):
    """The pictures that a Recorder has put away, read one at a time."""

    def __init__(self, shots, folder):
        self.shots, self.folder = shots, folder

    def __getitem__(self, k):
        s, name = self.shots[k], str(self.folder / f"{k:04d}")
        return replace(s, rgb=cv2.imread(name + ".jpg")[..., ::-1], depth=cv2.imread(name + ".png", cv2.IMREAD_UNCHANGED))

    def __iter__(self):
        return iter(self.shots)

    def __len__(self):
        return len(self.shots)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--house", type=int, default=5)
    a.add_argument("--robot", default="tall_onepost")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--junk", type=int, default=12)
    a.add_argument("--in-doors", type=int, default=0, help="so many more loose things, each in the middle of a doorway")
    a.add_argument("--leave", action="store_true", help="don't let it move things out of its way")
    a.add_argument("--pictures", type=int, default=360)
    a.add_argument("--out", type=Path, default=Path("outputs/houses"))
    a = a.parse_args()
    out = a.out / f"{a.house}_{a.robot}_{a.seed}"
    (out / "shots").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    h = hs.make_house(a.house, a.robot, a.seed, a.junk, in_doors=a.in_doors)
    print(f"house {a.house}: {len(h.truth.rooms)} rooms, {len(h.things)} things, no room for {h.missing or 'none'}", flush=True)
    rng = np.random.default_rng(a.seed)
    start = free_start(h, None, rng)
    b = SimBase(h, start, a.seed)
    b.keep = out
    e = Recorder(b, Slam(out / "home.db"), start, out / "shots", log=lambda s: print(s, flush=True))
    if a.leave:
        e.aside = None
    before, open_floor = reachable(h, start, b.body), without_loose(h, b)
    try:
        st = e.run(most_pictures=a.pictures)
    finally:
        e.slam.close()
    first, start = start, compose(start, inverse(e.off0))  # where the map's origin really is
    e.start = start
    res, got = score(h, e, st, first, b.body, open_floor)
    res = dict(house=a.house, robot=a.robot, seed=a.seed, pictures=b.pictures, driven_m=round(e.total, 1), recognised=len(e.links),
               wheels_alone_off_m=round(float(np.hypot(*(compose(first, b.odom) - b.true)[:2])), 2),
               bumped_into=b.touched, ran_over=sorted(b.ran_over), minutes=round((time.time() - t0) / 60, 1), missing=h.missing, junk_n=a.junk, in_doors=a.in_doors,
               reachable_m2_as_it_lay=round(before.sum() * CELL**2, 1), moved=b.moved, in_the_way=e.aside.log if e.aside else None) | res
    (out / "run.json").write_text(json.dumps(res, indent=1))
    (out / "real.json").write_text(json.dumps([dict(name=t.name, kind=t.kind, pos=t.pos.tolist(), half=t.half.tolist(), yaw=t.yaw, room=t.room)
                                              for t in h.things]))
    picture(h, e, got, out / "map.png")
    import pickle

    (out / "floor.pkl").write_bytes(pickle.dumps(dict(views=e.map.views, clear=e.map.clear, felt=e.map.felt, laid=e.map.laid, bold=e.map.bold, poses=e.poses)))

    ids = sorted(e.shots)
    np.savez_compressed(out / "map.npz", state=st, x0=e.map.x0, start=start, ids=ids, poses=[e.poses.get(k, np.full(3, np.nan)) for k in ids],
                        true=[e.true_at[k] for k in ids], odom=[e.shots[k].odom for k in ids], f=[e.shots[k].f for k in ids], cam_p=[e.shots[k].cam[0] for k in ids],
                        cam_R=[e.shots[k].cam[1] for k in ids], body=b.body, top=e.map.top)
    from straighten import straighten

    print(json.dumps(straighten(out, h)))


if __name__ == "__main__":
    main()
