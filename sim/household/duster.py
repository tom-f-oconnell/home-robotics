"""A short-handled fluffy duster (Swiffer Duster kind) in a stand on the wall, for MuJoCo scenes.

From shop listings: 15 in (0.38 m) over all with the duster on. Guesses, nobody has measured one: the fluff is 18 cm long
and 8 cm thick, weighs 25 g, the handle 45 g, and the fluff gives like a spring, 72 N/m in all,
so pressing it 12 mm flat takes about 0.9 N (0.2 lbf). Real fluff has no even stiffness and trails behind.

The fluff's end is bent up by BEND from the handle, so that the fluff lies flat while the handle rises to the hand
(the extendable handles lock at such an angle).

Frame (body `duster`): origin where the hand holds it, z along the handle towards the fluff, x to the side that is up in use.
The fingers close along y.

The fluff is four pieces along the fork, each free to give 2 cm any way on springs.
"""

from __future__ import annotations

import math

import numpy as np

BEND = math.radians(25)
TAIL, FORK, HEAD = -0.035, 0.155, (0.165, 0.345)  # along z: the handle's end, where the fork starts, the fluff
R = 0.04  # m, the fluff's radius
N = 4
SPRING = 18.0  # N/m for each of the four pieces: 72 N/m together
DAMPING = 0.8  # N s/m for each piece: fluff doesn't bounce. With a third of this it threw the duster out of its stand when it was let go
GIVE = 0.022
CUP = (0.056, 0.175)  # inner half width and depth of the stand: nearly all of the fluff, or the duster tips out over the front edge when let go
MASS = 0.07


def flat_to_hand():
    """Rotation from the fluff's frame (z along it, x up when it lies flat) to the duster's."""
    c, s = math.cos(BEND), math.sin(BEND)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def along(s) -> np.ndarray:
    """A point on the fluff's axis in the duster's frame; s counts like HEAD, along the handle and round the bend."""
    return np.array([0, 0, FORK]) + (s - FORK) * flat_to_hand()[:, 2]


def parked_pose(pos, yaw):
    """(position, rotation, rotation of the stand) of the duster in its stand. The stand leans out from the wall by BEND, so
    that the handle is upright and a hand can come straight down on it."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.diag([-1.0, 1.0, -1.0])
    f = R @ along(1.0) - R @ along(0.0)
    f /= np.linalg.norm(f)
    side = np.array([-s, c, 0.0])
    Rs = np.stack([np.cross(side, -f), side, -f], 1)
    return np.array(pos, float) + Rs @ [0, 0, 0.001] - R @ along(HEAD[1]), R, Rs


def mjcf(pos, yaw=0.0) -> str:
    """The stand, `pos` the middle of its floor, and the duster in it, handle up. yaw: the way out from the wall (+x)."""
    w, h = CUP
    wall = 'type="box" rgba="0.25 0.3 0.35 1" friction="0.3 0.005 0.0001"'
    cup = f'<geom {wall} size="{w + 0.004} {w + 0.004} 0.003" pos="0 0 -0.003"/>'
    cup += "".join(f'<geom {wall} size="0.002 {w + 0.004} {h / 2}" pos="{s * (w + 0.002)} 0 {h / 2}"/><geom {wall} size="{w} 0.002 {h / 2}" pos="0 {s * (w + 0.002)} {h / 2}"/>' for s in (-1, 1))
    L = (HEAD[1] - HEAD[0]) / N
    cb, sb = math.cos(BEND / 2), math.sin(BEND / 2)
    v = lambda p: " ".join(f"{q:.5f}" for q in p)  # noqa: E731
    fluff = ""
    for i in range(N):
        j = f'type="slide" stiffness="{SPRING}" damping="{DAMPING}" range="{-GIVE} {GIVE}" armature="0.002"'
        # the last piece has a round end, like the real one, and slides off an edge it meets
        end = f'type="ellipsoid" size="{R} {R} 0.030" pos="0 0 -0.0075"' if i == N - 1 else f'type="cylinder" size="{R} {L / 2 - 0.001:.4f}"'
        fluff += (f'<body name="duster_fluff{i}" pos="{v(along(HEAD[0] + (i + 0.5) * L))}" quat="{cb:.6f} 0 {sb:.6f} 0"><joint name="duster_x{i}" axis="1 0 0" {j}/><joint name="duster_y{i}" axis="0 1 0" {j}/><joint name="duster_z{i}" axis="0 0 1" type="slide" stiffness="60" damping="{2 * DAMPING}" range="-0.012 0.012" armature="0.002"/>'
                  f'<geom name="duster_fluff{i}" {end} mass="0.006" rgba="0.55 0.75 0.95 0.9" friction="0.35 0.005 0.0001" priority="1" solref="0.01 1"/></body>')
    grip = 'friction="1.0 0.02 0.0002" condim="4" solref="0.01 1" solimp="0.9 0.97 0.003"'
    at, Rd, Rs = parked_pose(pos, yaw)
    return f'''<body name="duster_stand" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" xyaxes="{v(Rs[:, 0])} {v(Rs[:, 1])}">{cup}
  <geom {wall} size="0.02 0.03 0.03" pos="{-w - 0.022} 0 0.03"/></body>
<body name="duster" pos="{v(at)}" xyaxes="{v(Rd[:, 0])} {v(Rd[:, 1])}"><freejoint name="duster_free"/>
  <geom name="duster_handle" type="box" size="0.014 0.007 {(FORK - TAIL) / 2:.4f}" pos="0 0 {(FORK + TAIL) / 2:.4f}" mass="0.038" rgba="0.95 0.8 0.15 1" {grip}/>
  <geom name="duster_fork" type="box" size="0.003 0.010 {(HEAD[1] - FORK) / 2 - 0.002:.4f}" pos="{v(along((HEAD[1] + FORK) / 2 - 0.002))}" quat="{cb:.6f} 0 {sb:.6f} 0" mass="0.008" rgba="0.95 0.8 0.15 1" friction="0.3 0.005 0.0001"/>
  {fluff}</body>'''


CONTACT = "<contact>" + "".join(f'<exclude body1="duster" body2="duster_fluff{i}"/>' for i in range(N)) + "".join(
    f'<exclude body1="duster_fluff{i}" body2="duster_fluff{j}"/>' for i in range(N) for j in range(i)) + "</contact>"


def item(pos, yaw=0.0) -> dict:
    """Its entry in the house tool list."""
    at, Rd, Rs = parked_pose(pos, yaw)
    return {
        "id": "duster", "name": "fluffy duster, short handle", "kind": "tool", "sim_body": "duster",
        "location": {"room": "living room", "place": "stand on the wall", "frame": "world", "pos": at.tolist(),
                     "yaw_deg": math.degrees(yaw), "known": True,
                     "R": Rd.tolist(), "pull": Rs[:, 2].tolist(),
                     "tol_m": 0.06},
        "size_m": [0.028, 0.014, 0.38], "uses": ["dusting shelves, furniture and electronics, dry"],
        "grasp_points": {"handle": {"pos": [0, 0, 0], "approach": [0, 0, 1], "opening": [0, 1, 0]}},
        "consumables": ["duster refill"],
        "limits": ["Dry only.", "Throw the fluff away when it is grey: it then leaves dust behind.", "Not on rough stone, rough wood or open flames."],
    }


def eyes(world):
    """How the robot sees it: by the yellow handle."""
    from homebot.eyes import ColourFinder

    def yellow(a):
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        return (r > 60) & (b < 0.35 * r) & (g > 0.62 * r)

    of_handle = lambda q: (q[:, 2] < FORK - 0.003) & (np.abs(q[:, 0]) < 0.016) & (np.abs(q[:, 1]) < 0.009)  # noqa: E731
    f = ColourFinder(world, "duster", yellow, held_part=lambda q: of_handle(q) & (q[:, 2] > 0.05))
    pts = f.pts[of_handle(f.pts)]
    f.seen = lambda frame, p, R: pts
    return f
