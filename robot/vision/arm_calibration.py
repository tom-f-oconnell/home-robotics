"""The robot finds out how its own arms are really put together, by looking at marks on its hands.

    python robot/vision/arm_calibration.py --out arm.json      # in simulation, on a robot without faults
    HOMEBOT_ARM=arm.json python ...                            # any chore by camera then uses what was learned

    got = calibrate(ctrl)          # moves both arms and the head, takes a picture at each stop
    save(got, "arm.json"); use(got, belief)

Each hand carries small printed AprilTags (`FACES`). The robot goes to a dozen poses per arm, and works out at once: the error of each
turning joint's zero, how the arm's foot leans and how much more it leans the further the arm reaches (a mount that gives), and where the
head camera sits. Then it goes to a few poses it hasn't used and compares. If the hand isn't where it should be there, nothing is saved.

The gearboxes' play can't be calibrated away: it is what is left.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is imported

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "robot"), str(ROOT / "robot" / "aharobot")]

TAG, CARD = 0.024, 0.030  # m: side of the black square, and of the card with its white border
# Where the cards sit on a hand, in the frame of its TCP (z out of the fingers, y the way they open): middle, and the way it faces.
# On the printed holders of robot/cad/handheld/hand_tags.py, which prints these numbers. They stay within the hand's outline in the model.
FACES = (((0.0515, -0.036, -0.128), (1, 0, 0)), ((0.0515, 0.036, -0.128), (1, 0, 0)), ((0.0132, -0.0448, -0.128), (-1, 0, 0)),
         ((0.0285, 0.06, -0.128), (0, 1, 0)), ((0.0285, -0.06, -0.128), (0, -1, 0)))
if os.environ.get("HOMEBOT_OWN") == "1" or os.environ.get("HOMEBOT_HAND") == "belt_hand":  # glued flat on the body of our own hand, whose axes are the TCP's
    _hand = json.loads((ROOT / "robot" / "cad" / "belt_hand" / "sim" / "hand.json").read_text())
    FACES = tuple((tuple(np.round(np.subtract(t["middle"], _hand["tcp"]), 5).tolist()), tuple(t["faces"])) for t in _hand["tags"])
HEADS = ((0.0, 0.0), (0.4, 0.2), (-0.4, 0.2), (0.0, 0.45))  # where the head looks: pan, tilt (rad)
SPEED = np.array([0.15, 0.8, 0.8, 1.0, 1.0, 1.0])  # m/s of the lift, rad/s of the joints
# what each number may be off by, 1 sigma: joint zeros; lean of the arm's foot about x and y, and its height; the same lean per N*m the arm
# pulls on it, sideways and forwards; the camera's place and turn
ZERO, LEAN, HEIGHT, GIVE, AT, TURN = np.radians(2.0), np.radians(0.3), 0.003, 5e-4, 0.005, np.radians(0.5)
PIXELS = 0.4  # how well a corner is found
PLAY = np.radians(0.15)  # which way the gears happen to lie: half a degree of play from side to side is 0.14 to the 1 sigma
GLUED = 0.0005, np.radians(0.5)  # m and rad: how exactly the cards sit on the hand
AGAIN = 4.0  # mm in `still_good`: time to calibrate anew
GOOD = 0.005  # m; worse than this on the poses kept for checking, in the middle, and the result isn't used


def card_axes(n):
    """Right, up and out of a card that faces along n."""
    n = np.array(n, float)
    up = np.array([0, 0, 1.0])
    return np.stack([np.cross(up, n), up, n], 1)


def corners():
    """number -> the tag's corners in its hand's TCP frame, in OpenCV's order. The right hand has the first numbers."""
    h = TAG / 2
    flat = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    return {k * len(FACES) + i: flat @ card_axes(n).T + c for k in range(2) for i, (c, n) in enumerate(FACES)}


def add_tags(spec, rng=None, at=0.0005, turned=np.radians(0.5)):
    """Put the cards on the model's hands. rng: glued on by hand, `at` m and `turned` rad off, 1 sigma, which the robot doesn't know."""
    import cv2

    book = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    n = 80  # pixels of the black square; its border is as wide as a cell of a tag ten cells wide
    edge = round(n * (CARD / TAG - 1) / 2)
    plain = spec.copy().compile()  # a spec doesn't always say where its sites are as plain numbers
    for k, s in enumerate("rl"):
        site, own = spec.site(f"{s}_tcp"), plain.site(f"{s}_tcp")
        Q = np.zeros(9)
        mujoco.mju_quat2Mat(Q, own.quat)
        Q = Q.reshape(3, 3)
        for i, (c, way) in enumerate(FACES):
            name = f"{s}_tag{i}"
            im = np.full((n + 2 * edge,) * 2, 255, np.uint8)
            im[edge:-edge, edge:-edge] = cv2.aruco.generateImageMarker(book, k * len(FACES) + i, n)
            t = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=len(im), height=len(im), nchannel=3)
            t.data = np.repeat(im[..., None], 3, -1).tobytes()
            mat = spec.add_material(name=name, specular=0, shininess=0)
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
            c, R = np.array(c, float), card_axes(way)
            if rng is not None:
                c, w = c + at * rng.standard_normal(3), turned * rng.standard_normal(3)
                R = _rot(w) @ R
            g = site.parent.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[CARD / 2, CARD / 2, 0.0005], mass=0, contype=0, conaffinity=0,
                                     group=2, material=name, rgba=[1, 1, 1, 1])
            g.pos = own.pos + Q @ (c - 0.0005 * R[:, 2])
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, (Q @ R).ravel())
            g.quat = q
    return spec


def _rot(w):
    q, R = np.zeros(4), np.zeros(9)
    a = np.linalg.norm(w)
    mujoco.mju_axisAngle2Quat(q, np.asarray(w, float) / a if a > 1e-12 else np.array([1.0, 0, 0]), a)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _spin(axis, a):
    """Turns by the angles a (n) about one axis: (n, 3, 3)."""
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)


class Arm:
    """An arm's geometry, in the axes of the robot's base: nominal, with what calibration changes."""

    def __init__(self, m, side):
        self.side = side
        self.b = [m.body(f"link_{side}{k}").id for k in range(1, 7)]
        self.j = [m.joint(f"joint_{side}{k}").id for k in range(1, 7)]
        self.adr = m.jnt_qposadr[self.j]
        self.pos = m.body_pos[self.b].copy()
        self.quat = m.body_quat[self.b].copy()
        R = np.zeros(9)
        self.rot = []
        for b in self.b:
            mujoco.mju_quat2Mat(R, m.body_quat[b])
            self.rot.append(R.reshape(3, 3).copy())
        self.axis = m.jnt_axis[self.j].copy()
        k = m.site(f"{side}_tcp").id
        mujoco.mju_quat2Mat(R, m.site_quat[k])
        self.tcp = m.site_pos[k].copy(), R.reshape(3, 3).copy()
        self.mass = m.body_mass[self.b].copy()
        self.com = m.body_ipos[self.b].copy()
        self.mass[-1] += sum(m.body_mass[m.body(f"link_{side}7{e}").id] for e in "lr")

    def pull(self, q):
        """N*m with which the arm's weight tips its foot about the base's x and y, at each of the poses q (n, 6)."""
        return self.hand(q, np.zeros(10))[2]

    def hand(self, q, x):
        """TCP position (n, 3) and axes (n, 3, 3) in the base's axes, and the pull on the foot. x: five zeros, lean x y, height, give x y."""
        q = np.atleast_2d(q)
        n = len(q)
        p0 = self.pos[0] + q[:, :1] * (self.rot[0] @ self.axis[0])
        R = np.broadcast_to(self.rot[0], (n, 3, 3))
        p, out = np.zeros((n, 3)), np.zeros((n, 3))  # from the foot
        out += self.mass[0] * (R @ self.com[0])
        for k in range(1, 6):
            p = p + R @ self.pos[k]
            R = R @ self.rot[k] @ _spin(self.axis[k], q[:, k] + x[k - 1])
            out += self.mass[k] * (p + R @ self.com[k])
        p, R = p + R @ self.tcp[0], R @ self.tcp[1]
        pull = 9.81 * np.c_[-out[:, 1], out[:, 0]]  # r x (0, 0, -mg)
        w = np.c_[x[5] + x[8] * pull[:, 0], x[6] + x[9] * pull[:, 1], np.zeros(n)]
        turn = lambda v: v + np.cross(w, v)  # small
        return p0 + [0, 0, x[7]] + turn(p), R + np.cross(w[:, None, :], R.transpose(0, 2, 1)).transpose(0, 2, 1), pull


class Look:
    """One picture's tags: which hand, the pose, the camera in the base's axes, and the corners found."""

    def __init__(self, side, q, pos, R, f, size, found):
        self.side, self.q, self.pos, self.R, self.f, self.size, self.found = side, q, pos, R, f, size, found


def detector():
    import cv2

    P = cv2.aruco.DetectorParameters()
    P.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    P.minMarkerDistanceRate = 0.01
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), P)


def fit(arms, looks):
    """{"r": ten numbers, "l": ten numbers, "camera": shift and turn in its own axes}, and the corners' errors (pixels).

    Besides those, every pose has its own small joint errors (the play lies one way or the other) and every card sits a little off. Both
    are solved for along with the rest and then thrown away: otherwise a whole pose that is off would count as eight or twelve corners
    that say the same."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    C = corners()
    sides = [s for s in "rl" if any(l.side == s for l in looks)]
    each = np.r_[np.tile(np.r_[np.full(5, ZERO), LEAN, LEAN, HEIGHT, GIVE, GIVE], len(sides)), np.full(3, AT), np.full(3, TURN)]
    n0, cards = len(each), sorted({i for l in looks for i in l.found})
    each = np.r_[each, np.full(5 * len(looks), PLAY), np.tile(np.r_[np.full(3, GLUED[0]), np.full(3, GLUED[1])], len(cards))]
    sets, at, rows, pat = [], n0, 0, []
    for k, s in enumerate(sides):
        mine = [l for l in looks if l.side == s]
        row = np.concatenate([np.full(4 * len(l.found), i) for i, l in enumerate(mine)])
        card = np.concatenate([np.full(4, cards.index(i)) for l in mine for i in l.found])
        mid = np.concatenate([np.repeat(C[i].mean(0)[None], 4, 0) for l in mine for i in l.found])
        sets.append((arms[s], 10 * k, at, np.array([l.q for l in mine]), row, card, mid, np.concatenate([C[i] for l in mine for i in l.found]) - mid,
                     np.concatenate([uv for l in mine for uv in l.found.values()]), np.array([l.pos for l in mine]), np.array([l.R for l in mine]),
                     mine[0].f, np.array(mine[0].size[::-1]) / 2 - 0.5))
        pat += [(rows + 2 * i + e, 10 * k, at + 5 * r, n0 + 5 * len(looks) + 6 * c) for i, (r, c) in enumerate(zip(row, card)) for e in (0, 1)]
        at += 5 * len(mine)
        rows += 2 * len(row)
    S = lil_matrix((rows + len(each), len(each)), dtype=int)
    for r, arm_, pose, card in pat:
        S[r, arm_:arm_ + 10] = S[r, n0 - 6:n0] = S[r, pose:pose + 5] = S[r, card:card + 6] = 1
    S[np.arange(rows, rows + len(each)), np.arange(len(each))] = 1

    def off(x):
        out, dp, dR, glue = [], x[n0 - 6:n0 - 3], _rot(x[n0 - 3:n0]), x[n0 + 5 * len(looks):].reshape(-1, 6)
        for arm, a0, p0, q, row, card, mid, c, uv, pos, R, f, half in sets:
            own = q.copy()
            own[:, 1:] += x[p0:p0 + 5 * len(q)].reshape(-1, 5)
            p, H, _ = arm.hand(own, x[a0:a0 + 10])
            c = mid + glue[card, :3] + c + np.cross(glue[card, 3:], c)
            P = p[row] + np.einsum("nij,nj->ni", H[row], c)
            eye, axes = pos + R @ dp, R @ dR
            v = np.einsum("nij,ni->nj", axes[row], P - eye[row])
            out.append((f * v[:, :2] / np.maximum(v[:, 2:], 1e-3) + half - uv).ravel())
        return np.concatenate(out)

    keep = np.ones(rows, bool)
    y = np.zeros(len(each))
    for _ in range(2):  # the second time without corners that are far off: a tag read wrongly
        y = least_squares(lambda y: np.r_[off(y * each) * keep / PIXELS, y], y, jac_sparsity=S, x_scale=1.0).x
        e = np.hypot(*off(y * each).reshape(-1, 2).T)
        keep = np.repeat(e < max(8 * np.median(e), 8 * PIXELS), 2)
    x = y * each
    return {s: x[10 * k:10 * k + 10] for k, s in enumerate(sides)} | {"camera": x[n0 - 6:n0]}, e


def _base(d):
    """The base's place and axes as the robot has them."""
    b = d.body("base_link")
    return b.xpos.copy(), b.xmat.reshape(3, 3).copy()


def candidates(m, d, arms, rng, n=250):
    """Poses in which the head camera sees a hand's tags and the arm touches nothing: side, head, arm pose, and how the corners' pixels
    change with what is to be found (for choosing among them)."""
    e, cm = mujoco.MjData(m), _roomy(m)
    cam, C, out = m.camera("head_cam").id, corners(), []
    f = 0.5 / np.tan(np.radians(m.cam_fovy[cam]) / 2)  # in picture heights
    from vision.camera import head_size

    wide = head_size()[1] / head_size()[0]
    head = m.jnt_qposadr[[m.joint(f"joint_head_{k}").id for k in ("pan", "tilt")]]
    turns = m.jnt_range[[m.joint(f"joint_head_{k}").id for k in ("pan", "tilt")]].T
    usual = touching(cm, d.qpos)

    def clear(eye, p):
        far = np.linalg.norm(p - eye)
        hit = mujoco.mj_ray(m, e, eye, (p - eye) / far, None, 1, m.cam_bodyid[cam], np.zeros(1, np.int32))
        return hit < 0 or hit > far - 0.004

    for side, arm in arms.items():
        span = m.jnt_range[arm.j] * np.r_[1, np.full(5, 0.9)][:, None]
        got, tries = 0, 0
        while got < n and tries < 60000:
            tries += 1
            q, h = rng.uniform(span[:, 0], span[:, 1]), tuple(np.clip(HEADS[rng.integers(len(HEADS))], *turns))
            e.qpos[:] = d.qpos
            e.qpos[head], e.qpos[arm.adr] = h, q
            mujoco.mj_kinematics(m, e)
            mujoco.mj_camlight(m, e)
            k = m.site(f"{side}_tcp").id
            H, eye, R = e.site_xmat[k].reshape(3, 3), e.cam_xpos[cam], e.cam_xmat[cam].reshape(3, 3) * [1, -1, -1]
            v = (e.site_xpos[k] - eye) @ R
            if not 0.35 < v[2] < 0.85:
                continue
            show, at = [], e.site_xpos[k].copy()
            for i, (c, way) in enumerate(FACES):
                p, a = at + H @ c, H @ np.array(way, float)
                u = (p - eye) @ R
                far = np.linalg.norm(eye - p)
                if u[2] > 0.25 and abs(u[0]) * f / u[2] < 0.45 * wide and abs(u[1]) * f / u[2] < 0.45 and a @ (eye - p) > 0.5 * far:
                    tag = i + len(FACES) * (side == "l")
                    if all(clear(eye, at + H @ (c + (q_ - c) * CARD / TAG)) for q_ in C[tag]):  # the arm isn't in front of it
                        show.append(tag)
            if not show or touching(cm, e.qpos) - usual:
                continue
            bp, bR = _base(e)
            look = Look(side, q.copy(), bR.T @ (eye - bp), bR.T @ R, f, (1, 1), show)
            P = np.concatenate([C[i] for i in show])

            def px(x):
                p, T, _ = arm.hand(q, x[:10])
                w = (p[0] + P @ T[0].T - look.pos - look.R @ x[10:13]) @ look.R @ _rot(x[13:])
                return (f * w[:, :2] / w[:, 2:]).ravel()

            each = np.r_[np.full(5, ZERO), LEAN, LEAN, HEIGHT, GIVE, GIVE, np.full(3, AT), np.full(3, TURN)]
            J = np.stack([(px(1e-3 * each * u) - px(-1e-3 * each * u)) / 2e-3 for u in np.eye(16)], 1) * 1080
            N = PIXELS**2 * np.eye(len(J)) + (K := J[:, :5] * PLAY / ZERO) @ K.T  # corners are found so well, and the play moves them all
            out.append((side, h, q.copy(), J.T @ np.linalg.solve(N, J)))
            got += 1
    return out


def choose(cands, n):
    """n poses that together tell the most, added one by one."""
    A, got, left = np.eye(16), [], list(range(len(cands)))
    while len(got) < n and left:
        L = np.linalg.cholesky(np.linalg.inv(A))
        k = max(left, key=lambda k: np.linalg.slogdet(np.eye(16) + L.T @ cands[k][3] @ L)[1])
        got.append(k)
        left.remove(k)
        A += cands[k][3]
    return [cands[k] for k in got]


def _roomy(m, gap=0.015):
    """A copy of the model in which things count as touching from 1.5 cm apart."""
    import copy

    c = copy.copy(m)
    c.geom_margin[:] = c.body_margin[:] = gap  # the second for the whole bodies that are looked at first
    for s in "rl":  # a wrist's own parts are closer together than that whatever the arm does
        c.geom_margin[c.geom_bodyid == c.body(f"link_{s}4").id] = 0
    return c


def touching(cm, q, e=None):
    e = e or mujoco.MjData(cm)
    e.qpos[:] = q
    mujoco.mj_kinematics(cm, e)
    mujoco.mj_comPos(cm, e)
    mujoco.mj_collision(cm, e)
    return {tuple(sorted(x)) for x in cm.geom_bodyid[e.contact.geom[:e.ncon]].tolist()} if e.ncon else set()


class Mover:
    """Joint moves past the robot's own body: straight, or by way of random poses."""

    def __init__(self, ctrl, rng):
        self.c, self.rng, self.cm = ctrl, rng, _roomy(ctrl.m, 0.008)
        self.e = mujoco.MjData(self.cm)
        self.usual = touching(self.cm, ctrl.d.qpos, self.e)

    def free(self, side, a, b):
        q = self.c.d.qpos.copy()
        for t in np.linspace(0, 1, max(3, int(np.abs(b - a).max() / 0.08))):
            q[self.c.qadr[side]] = a + t * (b - a)
            if touching(self.cm, q, self.e) - self.usual:
                return False
        return True

    def route(self, side, b, tries=150):
        a = np.array([self.c.d.ctrl[i] for i in self.c.aids[side]])
        if self.free(side, a, b):
            return [b]
        span, best = self.cm.jnt_range[self.c.jids[side]], None
        for _ in range(tries):
            via = self.rng.uniform(span[:, 0], span[:, 1])
            long = self._time(a, via) + self._time(via, b)
            if (best is None or long < best[0]) and self.free(side, a, via) and self.free(side, via, b):
                best = long, via
        return None if best is None else [best[1], b]

    @staticmethod
    def _time(a, b):
        return max(0.6, 1.5 * float((np.abs(b - a) / SPEED).max()))

    def go(self, side, q):
        way = self.route(side, np.asarray(q, float))
        if way is None:
            return False
        for p in way:
            self.c.move_joints(side, p, self._time(np.array([self.c.d.ctrl[i] for i in self.c.aids[side]]), p), transit=False)
        return True


def _gather(ctrl, arms, plan, rng, see):
    """Go to the poses of plan ({side: [(candidate, list its look goes into)]}), the nearest first, take a picture at each, and go home."""
    import cv2
    from vision.aim import turn_head

    d, find, move = ctrl.d, detector(), Mover(ctrl, rng)
    home = {s: np.array([d.ctrl[i] for i in ctrl.aids[s]]) for s in plan}
    for side, pick in plan.items():
        pick = list(pick)
        while pick:
            now, head = np.array([d.ctrl[i] for i in ctrl.aids[side]]), (d.actuator("head_pan").ctrl[0], d.actuator("head_tilt").ctrl[0])
            k = min(range(len(pick)), key=lambda k: move._time(now, pick[k][0][2]) + 0.5 * (pick[k][0][1] != head))
            (_, h, q, _), to = pick.pop(k)
            if not move.go(side, q):
                continue
            turn_head(ctrl, *h)
            ctrl.run(0.4)
            f = see()
            grey = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2GRAY)
            found = {}
            for im in (np.uint8(255 * np.sqrt(grey / 255)), grey):  # brighter first, for tags in the shade; where both find a tag the picture as it is counts
                cs, ids, _ = find.detectMarkers(im)
                found |= {int(i): c.reshape(4, 2).astype(float) for c, i in zip(cs, ids.ravel())} if ids is not None else {}
            found = {i: c for i, c in found.items() if i // len(FACES) == (side == "l")}
            if found:
                p, R = _base(d)
                to.append(Look(side, d.qpos[ctrl.qadr[side]].copy(), R.T @ (f.pos - p), R.T @ f.R, f.f, f.depth.shape, found))
        move.go(side, home[side])
    turn_head(ctrl, 0.0, 0.0)


def _eye(ctrl, see, seed):
    from vision.camera import Camera

    if see is not None:
        return see, lambda: None
    c = Camera(ctrl.m, depth="none", seed=seed)
    return lambda: c.see(ctrl.d), c.close


def calibrate(ctrl, poses=14, checks=4, seed=0, see=None, log=print):
    """Do it all: {"r", "l", "camera", "check_mm", ...} as `fit` gives them, or None if the robot can't see enough or it doesn't come out.
    see: takes a picture; by default with the head camera, as sharp as it gets."""
    m, d, rng = ctrl.m, ctrl.d, np.random.default_rng(seed)
    see, close = _eye(ctrl, see, seed)
    arms, t0, looks, tests, plan = {s: Arm(m, s) for s in "rl"}, float(d.time), [], [], {}
    cands = candidates(m, d, arms, rng)
    for side in "rl":
        mine = [c for c in cands if c[0] == side]
        pick = choose(mine, poses + 4)  # in some the arm itself will be in the way
        rest = [c for c in mine if not any(c is p for p in pick)]
        plan[side] = [(c, looks) for c in pick] + [(rest[i], tests) for i in rng.permutation(len(rest))[:checks]]
    _gather(ctrl, arms, plan, rng, see)
    close()
    n = {s: sum(l.side == s for l in looks) for s in "rl"}
    if min(n.values()) < 6 or len(tests) < 2:
        log(f"too few poses in which the tags were found: {n}, {len(tests)} to check")
        return None
    got, e = fit(arms, looks)
    before, after = (check(arms, tests, x) for x in ({k: np.zeros(len(v)) for k, v in got.items()}, got))
    got |= dict(pixels=float(np.median(e)), poses=n, check_before_mm=[round(1000 * v, 1) for v in before], check_mm=[round(1000 * v, 1) for v in after],
                seconds=round(float(d.time) - t0, 1))
    if np.median(after) > GOOD:
        log(f"not used: the hand is still {1000 * np.median(after):.1f} mm off in the poses kept for checking")
        return None
    return got


def still_good(ctrl, got=None, poses=3, seed=0, see=None):
    """Is the calibration still right? Looks at each hand in a few poses: {"r": mm, "l": mm} in the middle, and the seconds it took. None
    for a hand it couldn't see. got: what `calibrate` gave, if the robot doesn't use it yet. Above AGAIN: calibrate anew."""
    m, rng, looks = ctrl.m, np.random.default_rng([77, seed]), []
    see, close = _eye(ctrl, see, seed)
    arms, t0 = {s: Arm(m, s) for s in "rl"}, float(ctrl.d.time)
    cands = candidates(m, ctrl.d, arms, rng, 40)
    _gather(ctrl, arms, {s: [(c, looks) for c in choose([c for c in cands if c[0] == s], poses + 1)] for s in "rl"}, rng, see)
    close()
    x = got or {"r": np.zeros(10), "l": np.zeros(10), "camera": np.zeros(6)}
    off = {s: check(arms, [l for l in looks if l.side == s], x) for s in "rl"}
    return {s: round(1000 * float(np.median(v)), 1) if v else None for s, v in off.items()} | {"seconds": round(float(ctrl.d.time) - t0, 1)}


def check(arms, looks, x):
    """m between where each picture shows a hand and where it should be, across the line of sight (along it a picture of small tags tells little)."""
    C, out = corners(), []
    for l in looks:
        p, H, _ = arms[l.side].hand(l.q, x[l.side])
        P = p[0] + np.concatenate([C[i] for i in l.found]) @ H[0].T
        v = (P - l.pos - l.R @ x["camera"][:3]) @ l.R @ _rot(x["camera"][3:])
        uv = l.f * v[:, :2] / v[:, 2:] + np.array(l.size[::-1]) / 2 - 0.5
        out.append(float(np.linalg.norm((uv - np.concatenate(list(l.found.values()))).mean(0)) * v[:, 2].mean() / l.f))
    return out


def save(got, path, **more):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in (got | more).items()}, indent=1) + "\n")


def load(path):
    got = json.loads(Path(path).expanduser().read_text())
    return {k: np.array(v) if k in ("r", "l", "camera") else v for k, v in got.items()}


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R).ravel())
    return q


def lean(m, arm, w, turn=0.0):
    """Lean an arm by w (rad, about the base's axes) where it is bolted to the lift's carriage; the carriage itself runs as straight as
    before. turn: of its first turning joint besides, rad. arm: as it was."""
    W = arm.rot[0].T @ _rot(w) @ arm.rot[0]
    m.body_pos[arm.b[1]] = W @ arm.pos[1]
    m.body_quat[arm.b[1]] = _quat(W @ arm.rot[1] @ _rot(arm.axis[1] * turn))


def shift_ends(m, arm, zeros):
    """A joint's end stops are plastic and stay where they are: with its zero off by this much, its sensor reads that much less there."""
    for k, z in enumerate(zeros, 1):
        m.jnt_range[arm.j[k]] -= z
        m.actuator_ctrlrange[m.actuator(f"{arm.side}{k + 1}").id] -= z


def use(got, belief):
    """Correct the robot's own model (belief.bm), and what it takes its camera's place to be. How far the hand hangs because the mount gives
    depends on the arm's pose: the robot takes the lift to be that much lower, and sends it that much higher (Belief.hang)."""
    m = belief.bm
    for s in "rl":
        arm, x = Arm(m, s), got[s]
        nominal = Arm(m, s)
        for k in range(1, 6):
            m.body_quat[arm.b[k]] = _quat(arm.rot[k] @ _rot(arm.axis[k] * x[k - 1]))
        lean(m, nominal, np.array([x[5], x[6], 0.0]), x[0])
        m.body_pos[arm.b[0], 2] += x[7]
        shift_ends(m, arm, x[:5])
        belief.hang[s] = lambda q, arm=nominal, x=x: lift_for(arm, x, q)
    belief.learned["head_cam"] = got["camera"][:3].copy(), got["camera"][3:].copy()


def true_error(b, got, n=60, seed=5):
    """In simulation: how far the hand is from where the robot takes it to be, as its camera sees it, before and after: mm, middle and 9 in 10."""
    m, rng, out = b.bm, np.random.default_rng(seed), []
    cands = candidates(m, b.bd, {s: Arm(m, s) for s in "rl"}, rng, n // 2)
    hid, real = getattr(b, "hidden", None), mujoco.MjData(b.m)
    nominal = {s: Arm(m, s) for s in "rl"}
    dp, dr = b.mounts.get("head_cam", (np.zeros(3), np.zeros(3)))
    for side, h, q, _ in cands:
        b.d.qpos[nominal[side].adr] = q
        if hid:
            hid.to["rl".index(side)] = q[1:] + hid.h * rng.uniform(-1, 1, 5)
            hid.update()
        real.qpos[:] = b.d.qpos
        for j, v in zip(("pan", "tilt"), h):
            real.qpos[b.m.joint(f"joint_head_{j}").qposadr[0]] = v
        mujoco.mj_kinematics(b.m, real)
        mujoco.mj_camlight(b.m, real)
        cam = b.m.camera("head_cam").id
        R = real.cam_xmat[cam].reshape(3, 3) * [1, -1, -1]
        seen = (real.site_xpos[b.m.site(f"{side}_tcp").id] - real.cam_xpos[cam]) @ R  # in the camera's own axes
        bp, bR = real.body("base_link").xpos, real.body("base_link").xmat.reshape(3, 3)
        row = []
        for x in (None, got):
            p = nominal[side].hand(q, np.zeros(10) if x is None else _stiff(x[side]))[0][0]
            if x is not None:
                p = p + [0, 0, lift_for(nominal[side], x[side], q)]
            P, A = real.cam_xpos[cam] + R @ dp, R @ _rot(dr)
            if x is not None:
                P, A = P + A @ x["camera"][:3], A @ _rot(x["camera"][3:])
            row.append(1000 * np.linalg.norm(P + A @ seen - (bp + bR @ p)))
        out.append(row)
    return {k: [round(float(np.percentile(v, c)), 1) for c in (50, 90)] for k, v in zip(("before", "after"), np.array(out).T)}


def _stiff(x):
    """The same ten numbers with a mount that doesn't give."""
    return np.r_[x[:8], 0, 0]


def lift_for(arm, x, q):
    """m the hand is higher than a mount that doesn't give would have it (below zero: it hangs), with the arm at q (6)."""
    return float(arm.hand(q, x)[0][0, 2] - arm.hand(q, _stiff(x))[0][0, 2])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poses", type=int, default=14, help="per arm")
    ap.add_argument("--out")
    ap.add_argument("--knocks", type=float, nargs="+", help="afterwards try `still_good`: as it is, and with the right elbow's zero this many degrees further off")
    ap.add_argument("--picture", help="save the last view here")
    a = ap.parse_args()
    import variants
    from aharobot_utils import Controller, use_robot
    from belief import Belief

    os.environ.pop("HOMEBOT_ARM", None)
    use_robot(a.robot)
    spec = variants.make_spec(a.robot)
    spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.6, 0.58, 0.55, 1], contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
    add_tags(spec, np.random.default_rng([4400, a.seed]))
    m = spec.compile()
    d = mujoco.MjData(m)
    for j, v in variants.HOME[variants.ROBOTS[a.robot].arms].items():
        d.qpos[m.joint(f"joint_{j}").qposadr[0]] = v
    for s in "rl":
        d.qpos[m.joint(f"joint_{s}1").qposadr[0]] = 0.5
    mujoco.mj_forward(m, d)
    b = Belief(m, d, seed=a.seed)
    c = Controller(b.bm, b.bd)
    c.run(1.0)
    t = time.time()
    got = calibrate(c, poses=a.poses, seed=a.seed)
    if got is None:
        raise SystemExit("calibration failed")
    if a.knocks:
        was = b.hidden.zero[0][1]  # only under sim/stress/faults.py
        for k in (0.0, *a.knocks):
            b.hidden.zero[0][1] = was + np.radians(k)
            b.hidden.update()
            c.run(0.2)
            print(f"elbow {k} degrees further off:", still_good(c, got, seed=a.seed), flush=True)
        b.hidden.zero[0][1] = was
    got["true_mm"] = true_error(b, got)
    got["real_s"] = round(time.time() - t)
    print(json.dumps({k: np.round(np.degrees(v[:5]), 2).tolist() if k in "rl" else v for k, v in got.items() if k != "camera"}))
    if a.out:
        save(got, a.out, robot=a.robot, made=time.strftime("%Y-%m-%d %H:%M"))
    if a.picture:
        import cv2
        from vision.camera import Camera

        cv2.imwrite(a.picture, Camera(b.bm, depth="none").see(b.bd).rgb[..., ::-1])


if __name__ == "__main__":
    main()
