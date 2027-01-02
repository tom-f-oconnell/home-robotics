"""Joining a pair of socks with a short loose tube. The second sock waits in the tube, the tube's end stands in the first sock's cuff, closed
fingers push the sock through, and the tube is pulled up over the fingers, which hold the sock down meanwhile. Newton cloth, floating hands, no arms.

    python sim/clothes_storage/sock_tube.py --cell 0.008 --out runs/sock_tube

Taken as given: the cuff is open, the second sock is in the tube already, and something holds the tube (a second gripper, by a handle).
`joined` = lifted by the first sock's cuff, the second comes along; `upside_down` = it also stays inside when lifted by the toe. Both only count with few `crossed`.
"""

from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import sock_join as sj
import warp as wp

fn, gb, CM, TT, MID = sj.fn, sj.gb, sj.CM, sj.TT, sj.MID
WALL, STAVES = 0.003, 14


def hand_and_tube(robot, inner, length):
    """A floating hand, and a tube that only moves up and down (tube_z: its lower end above the table)."""
    urdf, _ = gb.make_hand(robot)
    root = ET.parse(urdf).getroot()
    el = ET.SubElement(root, "link", name="link_t7r")  # named like a finger, so that cloth also meets it between its points
    i = ET.SubElement(el, "inertial")
    ET.SubElement(i, "mass", value="0.1")
    ET.SubElement(i, "inertia", ixx="1e-4", iyy="1e-4", izz="1e-4", ixy="0", ixz="0", iyz="0")
    r = inner / 2 + WALL / 2
    for k in range(STAVES):
        a = 2 * np.pi * k / STAVES
        c = ET.SubElement(el, "collision")
        ET.SubElement(c, "origin", xyz=f"{r * np.cos(a)} {r * np.sin(a)} {length / 2}", rpy=f"0 0 {a}")
        ET.SubElement(ET.SubElement(c, "geometry"), "box", size=f"{WALL} {2 * (r + WALL / 2) * np.tan(np.pi / STAVES) + 0.0005} {length}")
    j = ET.SubElement(root, "joint", name="tube_z", type="prismatic")
    ET.SubElement(j, "origin", xyz=f"{MID[0]} {MID[1]} {TT}", rpy="0 0 0")
    ET.SubElement(j, "parent", link="bench")
    ET.SubElement(j, "child", link="link_t7r")
    ET.SubElement(j, "axis", xyz="0 0 1")
    ET.SubElement(j, "limit", lower="-10", upper="10", effort="100", velocity="10")
    out = Path(urdf).with_name("tube.urdf")
    ET.ElementTree(root).write(out)
    return out


def bench(robot, device, cell, inner, length, depth, push, stretch, bend, slip, out):
    t0 = time.perf_counter()
    fn.au.ROBOT_URDF = hand_and_tube(robot, inner, length)
    v1, t1, ring1 = sj.cup(cell, depth, 0.93)
    v2, t2, _ = sj.cup(cell, length - 0.008, around=np.pi * (inner - 0.006))  # bunched to fit the tube: a stand-in, thinner than a whole sock
    up0 = depth + 0.02  # the tube starts above the cuff
    v = np.r_[v1 + [*MID, TT + 0.006], v2 + [*MID, TT + up0 + 0.004]]
    tri = np.r_[t1, t2 + len(v1)]

    def add(builder, prm):
        builder.add_cloth_mesh(vertices=[wp.vec3(*(p * CM)) for p in v], indices=tri.reshape(-1).tolist(), rot=wp.quat_identity(), pos=wp.vec3(0.0, 0.0, 0.0),
                               vel=wp.vec3(0.0, 0.0, 0.0), density=0.03, scale=1.0, **{**prm, "tri_ke": prm["tri_ke"] * stretch, "tri_ka": prm["tri_ka"] * stretch, "edge_ke": prm["edge_ke"] * bend})

    sim = fn.FoldSim("socks", device, substeps=20, add_cloth=add)
    sim.prismatic |= {"bench_x", "bench_y", "bench_z", "tube_z"}
    m = sim.model
    link = [m.body_label[b].split("/")[-1] if b >= 0 else "" for b in m.shape_body.numpy()]
    mu = m.shape_material_mu.numpy()
    mu[[k for k, x in enumerate(link) if x == "link_t7r"]] = slip ** 2 / fn.MU[0]  # smooth plastic
    m.shape_material_mu.assign(mu)
    st = dict(p=np.array([*MID, TT + up0 + length + 0.03]), g=0.003, lean=0.0, tube=up0)
    frames, hands, n1, marks = [], [], len(v1), {}
    edges = sj.tangle_check.edges_of(tri)

    def pose():
        return {"bench_x": st["p"][0], "bench_y": st["p"][1], "bench_z": st["p"][2], "bench_yaw": 0.0, "bench_lean": st["lean"],
                "joint_r7r": st["g"], "joint_r7l": -st["g"], "tube_z": st["tube"]}

    def cloth():
        return sim.state_0.particle_q.numpy() / CM

    def go(seconds, **to):
        k, was = max(1, round(seconds * sim.fps)), dict(st)
        for i in range(1, k + 1):
            f = 0.5 - 0.5 * np.cos(np.pi * i / k)
            for key, val in to.items():
                st[key] = was[key] + f * (np.asarray(val) - was[key])
            sim.set_robot_target(pose())
            sim.step()
            if i % 4 == 0 or i == k:
                frames.append(cloth())
                hands.append([*st["p"], st["g"], *MID, TT + st["tube"], 0.0])

    def mark(name):
        c = cloth()
        a, b = c[:n1], c[n1:]
        marks[name] = dict(inside=round(float(sj.inside(a, t1, ring1, b).mean()), 2), z=[round(100 * float(x[:, 2].mean() - TT), 1) for x in (a, b)],
                           slid=round(100 * float(np.linalg.norm(a[:, :2].mean(0) - MID)), 1),  # cm, the first sock along the table
                           crossed=len(sj.tangle_check.crossings(np.asarray(c, float), tri, edges)), len=len(frames))
        print(" ", name, json.dumps(marks[name]), flush=True)

    sim.set_robot_pose(pose())
    carry = np.zeros((len(v), 3), np.float32)
    carry[n1:, 2] = 9.81 * CM * m.particle_mass.numpy()[n1:]
    carry, loose = wp.array(carry, dtype=wp.vec3, device=device), []
    for s in (sim.state_0, sim.state_1):
        def clear(s=s, was=s.clear_forces):
            was()
            if not loose:
                wp.copy(s.particle_f, carry)
        s.clear_forces = clear
    go(0.3)
    mark("at rest")
    low = depth - 0.03  # the tube's end goes 3 cm into the cuff
    go(0.8, tube=low, p=st["p"] + [0, 0, low - up0])
    mark("tube in the cuff")
    down = np.array([*MID, TT + low + length - push])  # the fingertips, pushed this far into the tube
    go(1.0, p=down)
    loose.append(True)
    mark("pushed")
    go(1.0, tube=low + length + 0.02)
    mark("tube off")
    go(0.8, p=down + [0, 0, 0.16], tube=low + length + 0.18)
    go(0.5)
    mark("hand out")
    sim_end = {}
    # by the cuff, then, set down again, by the toe
    for name, z in (("by the cuff", None), ("by the toe", 0.016)):
        a = cloth()[:n1]
        ring = a[ring1 == 0] if z is None else a[a[:, 2] < TT + 0.03]
        side = ring[ring[:, 0].argmin()]
        at = np.array([side[0] + (0.014 if z else 0.004), side[1], TT + 0.022 if z else side[2] - 0.012])
        go(0.5, p=np.array([at[0] - 0.05, at[1], st["p"][2]]), g=0.028 if z else 0.02)
        go(0.8, p=np.array([*at[:2], at[2] + 0.10]))
        go(0.6, p=at)
        go(0.5, g=0.003)
        go(1.2, p=at + [0, 0, 0.18])
        go(0.5)
        mark("lifted " + name)
        sim_end[name] = bool(min(marks["lifted " + name]["z"]) > 5)
        go(1.0, p=at + [0, 0, 0.01])
        go(0.4, g=0.02)
        go(0.6, p=at + [0, 0, 0.16])
    r = dict(robot=robot, cell=cell, inner=inner, length=length, depth=depth, push=push, stretch=stretch, bend=bend, slip=slip, friction=fn.MU, joined=sim_end["by the cuff"],
             upside_down=sim_end["by the toe"], inside=marks["hand out"]["inside"], crossed=max(x["crossed"] for x in marks.values()), marks=marks, wall_s=round(time.perf_counter() - t0))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{robot}_i{100 * inner:g}_h{100 * length:g}_d{100 * depth:g}_u{100 * push:g}_k{stretch:g}_b{bend:g}_s{slip:g}_f{fn.MU[0]:g}_c{1000 * cell:g}.npz",
                        cloth=np.array(frames, np.float32), hands=np.array(hands), tris=tri, n1=n1, ring1=ring1, result=json.dumps(r, default=float))
    with open(out / "sock_tube.jsonl", "a") as fh:
        fh.write(json.dumps(r, default=float) + "\n")
    print("RESULT", json.dumps({k: x for k, x in r.items() if k != "marks"}, default=float), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cell", type=float, default=0.008)
    ap.add_argument("--inner", type=float, default=0.040, help="m, the tube's inner diameter; its wall is 3 mm")
    ap.add_argument("--length", type=float, default=0.06, help="m; the fingers are only about 5 cm long")
    ap.add_argument("--depth", type=float, default=0.08, help="m from the first sock's cuff down to the table")
    ap.add_argument("--push", type=float, default=0.05, help="m that the closed fingertips go into the tube")
    ap.add_argument("--stretch", type=float, default=3.0)
    ap.add_argument("--bend", type=float, default=10.0)
    ap.add_argument("--slip", type=float, default=0.3, help="friction of cloth on the tube")
    ap.add_argument("--friction", type=lambda s: tuple(float(x) for x in s.split(",")), default=(0.4, 0.5, 0.61), help="cloth on cloth, table, fingers")
    ap.add_argument("--out", type=Path, default=Path("runs/sock_tube"))
    a = ap.parse_args()
    fn.FACES, fn.CLOTH_RADIUS, fn.MU = True, 0.2, a.friction
    fn.IGNORE_NEAR = 0.0  # `cup` leaves no points that start too close, and the two socks' layers must not pass through each other
    bench(a.robot, a.device, a.cell, a.inner, a.length, a.depth, a.push, a.stretch, a.bend, a.slip, a.out)


if __name__ == "__main__":
    main()
