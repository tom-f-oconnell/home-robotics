"""A small open trash can lined with a drawstring bag whose tape can be pulled shut.

    xml, extra = trash_can.mjcf(pos=(1.0, -0.4), yaw=0.3)     # body text, and text outside the worldbody
    entry = trash_can.tool_entry()                            # for the house tool list
    env.hooks.append(trash_can.LimpTape(m, d))                # lets a loop fall once it has been pulled
    trash_can.mouth(m, d)                                     # how wide the bag's mouth is (m)

The bag: its hem is folded over the rim, as a loop of 12 small nodes that hang outside the
can just below the rim. Two tapes run through the hem, one per half, each fixed at the side
seams, as on ordinary kitchen drawstring bags. Each tape shows as a loop at a notch in the
middle of its half. A tape is a tendon that can go slack but not get longer, so pulling its
loop up shortens the hem, lifts it over the rim and gathers it: nothing else closes the bag.
A film tendon from each node to the bottom of the bag stops the hem at the bag's real length.

Assumed: the loops already stick out about 4 cm from the can (someone pulled them out when
putting the bag in); the hem stays where it is let go (0.08 N of friction per node stands
for crinkled film); the robot's fingers pass through the hem but not the loops.
"""

from __future__ import annotations

import math

import numpy as np

R, H, T = 0.125, 0.30, 0.003  # outer radius, height, wall thickness (m)
WALLS = 16
NODES = 12
NODE_R = 0.006
HEM_R, HEM_Z = R + 0.010, H - 0.020
LOOP_R, LOOP_Z = 0.168, H - 0.015  # centre of the part of the loop a hand can take
FILM = 0.45  # m of film from the middle of the bag's bottom to its hem
PROXIES = (
    "trash bag: the hem is 12 nodes on two drawstring tapes, with no film between them; it cannot tear or stick",
    "trash bag: the tape loops stick out 4 cm from the can, so somebody pulled them out when the bag was put in",
    "trash bag: friction of 0.08 N per hem node stands for crinkled film, and keeps the bag shut once it is let go",
    "the robot's fingers pass through the bag's hem at the rim (a real hand pinches the film with the rim)",
)


def _node(k):
    a = 2 * math.pi * k / NODES
    return np.array([HEM_R * math.cos(a), HEM_R * math.sin(a), HEM_Z])


def _loop_sites(sign):
    """The two points where a loop's tape leaves the hem side of the loop."""
    return [np.array([s * 0.007, sign * (LOOP_R - 0.018), LOOP_Z]) for s in (sign, -sign)]


def _tape(sign):
    """[(site name, position)] along one tape, seam to seam."""
    ks = [0, 1, 2, "a", "b", 4, 5, 6] if sign > 0 else [6, 7, 8, "a", "b", 10, 11, 0]
    ab = dict(zip("ab", _loop_sites(sign)))
    side = "left" if sign > 0 else "right"
    return [(f"loop_{side}_{k}", ab[k]) if isinstance(k, str) else (f"hem{k}", _node(k)) for k in ks]


def mjcf(pos=(0.0, 0.0), yaw=0.0, name="trash_can", rgba="0.35 0.42 0.5 1", mass=0.7, litter_mass=0.3) -> tuple[str, str]:
    """(body, extra): the can as a loose body standing on the floor at pos, and the text that
    belongs directly under <mujoco> (tendons and contact pairs)."""
    out = [f'<body name="{name}" pos="{pos[0]:.4f} {pos[1]:.4f} 0.001" euler="0 0 {math.degrees(yaw):.3f}">',
           f'<freejoint name="{name}"/>',
           f'<geom name="{name}_bottom" type="cylinder" size="{R - T:.4f} 0.003" pos="0 0 0.003" mass="{0.3 * mass:.3f}" rgba="{rgba}"/>',
           # what is in the can already: rubbish lying in the bottom
           f'<geom name="{name}_rubbish" type="cylinder" size="{R - 0.012:.4f} 0.015" pos="0 0 0.021" mass="{litter_mass:.3f}" rgba="0.6 0.6 0.55 1"/>']
    half = R * math.tan(math.pi / WALLS) + 0.0005
    for k in range(WALLS):
        a = 2 * math.pi * k / WALLS
        rc = R - T / 2
        out.append(f'<geom name="{name}_wall{k}" type="box" size="{T / 2} {half:.4f} {H / 2}" pos="{rc * math.cos(a):.5f} '
                   f'{rc * math.sin(a):.5f} {H / 2}" euler="0 0 {math.degrees(a):.3f}" mass="{0.7 * mass / WALLS:.4f}" rgba="{rgba}"/>')
    slides = lambda n, fr, damp: "".join(  # noqa: E731
        f'<joint name="{n}_{ax}" type="slide" axis="{v}" frictionloss="{fr}" damping="{damp}" armature="0.002"/>'
        for ax, v in (("x", "1 0 0"), ("y", "0 1 0"), ("z", "0 0 1")))
    out.append('<site name="bag_bottom" pos="0 0 0.02" size="0.002" rgba="0 0 0 0"/>')
    for k in range(NODES):
        p = _node(k)
        out.append(f'<body name="hem{k}" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}">{slides(f"hem{k}", 0.08, 0.4)}'
                   f'<geom name="hem{k}" type="sphere" size="{NODE_R}" mass="0.002" contype="0" conaffinity="0" rgba="0.95 0.95 0.97 1"/>'
                   f'<site name="hem{k}" size="0.002" rgba="0 0 0 0"/></body>')
    for sign, side in ((1, "left"), (-1, "right")):
        c = np.array([0.0, sign * LOOP_R, LOOP_Z])
        a, b = _loop_sites(sign)
        out.append(f'<body name="loop_{side}" pos="0 {c[1]:.5f} {c[2]:.5f}">{slides(f"loop_{side}", 0.15, 0.4)}'
                   f'<geom name="loop_{side}" type="box" size="0.007 0.018 0.016" mass="0.003" friction="1 0.01 0.0005" condim="4" rgba="0.85 0.1 0.1 1"/>'
                   f'<site name="loop_{side}_a" pos="{a[0]:.4f} {a[1] - c[1]:.4f} 0" size="0.002" rgba="0 0 0 0"/>'
                   f'<site name="loop_{side}_b" pos="{b[0]:.4f} {b[1] - c[1]:.4f} 0" size="0.002" rgba="0 0 0 0"/></body>')
    out.append("</body>")
    tend, pairs = [], []
    for sign, side in ((1, "left"), (-1, "right")):
        path = _tape(sign)
        length = sum(float(np.linalg.norm(q - p)) for (_, p), (_, q) in zip(path, path[1:]))
        tend.append(f'<spatial name="tape_{side}" limited="true" range="0 {length + 0.005:.4f}" width="0.002" rgba="0.85 0.1 0.1 1" '
                    'solreflimit="0.01 1">' + "".join(f'<site site="{s}"/>' for s, _ in path) + "</spatial>")
    side_len = float(np.linalg.norm(_node(1) - _node(0))) + 0.005
    for k in range(NODES):
        tend.append(f'<spatial name="film{k}" limited="true" range="0 {FILM}" width="0.0008" rgba="0.95 0.95 0.97 0.5">'
                    f'<site site="hem{k}"/><site site="bag_bottom"/></spatial>')
        tend.append(f'<spatial name="hem_edge{k}" limited="true" range="0 {side_len:.4f}" width="0.0015" rgba="0.95 0.95 0.97 1">'
                    f'<site site="hem{k}"/><site site="hem{(k + 1) % NODES}"/></spatial>')
        near = round(k * WALLS / NODES)
        for w in (near - 1, near, near + 1):
            pairs.append(f'<pair geom1="hem{k}" geom2="{name}_wall{w % WALLS}" condim="1"/>')
    return "\n".join(out), "<tendon>" + "\n".join(tend) + "</tendon>\n<contact>" + "\n".join(pairs) + "</contact>"


def tool_entry(name="trash_can") -> dict:
    return {
        "id": name, "name": "Small open trash can with a drawstring bag", "kind": "container",
        "location": {"room": "unknown", "place": "floor", "frame": "world", "pos": [0, 0, 0], "known": True},
        "size_m": [2 * R, 2 * R, H], "footprint": round(R + 0.01, 3), "uses": ["rubbish", "used litter"],
        "opening": {"center": [0.0, 0.0, H], "half_size": [R - T, R - T], "round": True},
        # the rim, pinched from above away from the tape loops: one finger inside, one outside
        "grasp_points": {f"rim_{a}": {"pos": [math.cos(math.radians(a)) * (R - T / 2), math.sin(math.radians(a)) * (R - T / 2), H - 0.012],
                                      "approach": [0, 0, -1], "opening": [math.cos(math.radians(a)), math.sin(math.radians(a)), 0]}
                         for a in (0, 180, 45, 135, 225, 315)},
        "limits": ["Drag it, do not lift it by the rim when it is full: the rim is thin and the load hangs off to one side."],
        "sim_body": name,
    }


def loop_entries(name="trash_can") -> list[dict]:
    """The two tape loops as things to hold (they move with the can)."""
    return [{"id": f"bag_loop_{side}", "name": f"Trash bag's {side} drawstring loop", "kind": "tool", "part_of": name,
             "location": {"known": True}, "size_m": [0.014, 0.036, 0.032], "uses": ["pull up to close the bag"],
             "grasp_points": {"top": {"pos": [0, 0, 0.008], "approach": [0, 0, -1], "opening": [1, 0, 0]}}, "sim_body": f"loop_{side}"}
            for side in ("left", "right")]


class Finder:
    """For ctx.world.finders: where the can and its tape loops are, from the red of the tape in one colour picture.
    Both loops give the can's place and turn, as long as neither has been pulled."""

    size = (1080, 1920)

    def __init__(self, world, name="trash_can"):
        self.w, self.name = world, name
        for item in (name, "bag_loop_left", "bag_loop_right"):
            world.finders[item] = self

    def _red(self, f, near, z, within):
        """(place at height z, size in px) of every red patch that lies within that distance of `near`."""
        import cv2

        c = f.rgb.astype(float)
        red = ((c[..., 0] > 2.2 * c[..., 1]) & (c[..., 0] > 2.2 * c[..., 2]) & (c[..., 0] > 40)).astype(np.uint8)
        red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # the tape itself is a thin line
        n, _, stat, cen = cv2.connectedComponentsWithStats(red)
        out = []
        for k in range(1, n):
            p = f.on_plane(cen[k][None], z)[0]
            if stat[k, cv2.CC_STAT_AREA] >= 20 and np.hypot(*(p - near)[:2]) < within:
                out.append((p, int(stat[k, cv2.CC_STAT_AREA])))
        return out

    def __call__(self, frames, item, guess):
        f, w = frames[0], self.w
        if item == self.name:
            p, R0 = guess
            got = self._red(f, p, p[2] + LOOP_Z, LOOP_R + 0.15)
            best = None
            for i, (a, _) in enumerate(got):
                for b, _ in got[i + 1:]:
                    d = (a - b)[:2]
                    if abs(np.hypot(*d) - 2 * LOOP_R) < 0.03:
                        yaw = math.atan2(d[1], d[0]) - math.pi / 2  # the left loop is on the can's +y
                        old = math.atan2(R0[1, 0], R0[0, 0])
                        turn = (yaw - old + math.pi / 2) % math.pi - math.pi / 2  # either loop may be the left one
                        mid = (a + b) / 2
                        e = np.hypot(*(mid - p)[:2])
                        if best is None or e < best[0]:
                            best = e, mid, turn
            if best is None:
                return None
            _, mid, t = best
            c, s = math.cos(t), math.sin(t)
            return np.array([mid[0], mid[1], p[2]]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R0
        got = self._red(f, guess[0], guess[0][2], 0.05)
        if not got:
            return None
        p = max(got, key=lambda q: q[1])[0]
        side = item.rsplit("_", 1)[1]
        move = w.pose(self.name)[1].T @ (p - guess[0])
        for ax, v in zip("xy", move):
            w.believe_joint(f"loop_{side}_{ax}", w.b.joint[f"loop_{side}_{ax}"] + v)
        return True


class LimpTape:
    """Step hook: a loop sticks out from the hem or lies over the rim, until it is lifted more than 3 cm.
    From then on it is limp tape, which falls when it is let go (its own friction would hold it up in the air)."""

    def __init__(self, m, d):
        self.left = {side: [m.joint(f"loop_{side}_{ax}") for ax in "zxy"] for side in ("left", "right")}

    def __call__(self, m, d):
        for side, joints in list(self.left.items()):
            if d.qpos[joints[0].qposadr[0]] > 0.03:
                for j in joints:
                    m.dof_frictionloss[j.dofadr[0]], m.dof_damping[j.dofadr[0]] = 0.005, 0.1
                del self.left[side]


def mouth(m, d) -> float:
    """Widest distance across the bag's hem (m): about 0.27 when it hangs over the rim."""
    p = np.array([d.xpos[m.body(f"hem{k}").id] for k in range(NODES)])
    return float(np.linalg.norm(p[:, None] - p[None], axis=2).max())
