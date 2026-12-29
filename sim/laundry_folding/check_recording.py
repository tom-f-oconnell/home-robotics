"""What today's checks say about fold recordings, old ones included.

    python sim/laundry_folding/check_recording.py fold_runs/*.npz

Newton moves the robot kinematically and collides it only with the cloth, so a recording
can show things a real robot can't do. This replays the recorded joint angles in MuJoCo
and reports the three that fold_garment.py now checks in every run:

  arms through each other    smallest gap between the two arms (negative = overlap)
  fingers in the table       lowest the fingers went relative to the table top
  arm jumps                  frames in which an arm joint turns faster than JUMP_SPEED

Recordings made before 2026-12-29 can have all three. The jumps matter most: where the IK
was free to turn the hand the other way round mid-fold, the wrist spins half a turn in 3
frames and throws the cloth out of the fingers. Each jump is listed with its time, so it
can be matched to a video, and with the step of the fold if the run wrote a trace file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fold_garment as fg  # noqa: E402
import fold_newton as fn  # noqa: E402


def check(path: Path, m, d, pairs, fingers):
    z = np.load(path, allow_pickle=True)
    fps = int(z["fps"])
    names = [str(n) for n in z["joint_names"]]
    qpos = np.asarray(z["qpos"], float)
    table_top = float(z["table_top"]) if "table_top" in z else fg.TT
    adr = [m.jnt_qposadr[m.joint(n).id] for n in names]
    trace = path.with_name(path.stem + "_trace.json")
    events = json.loads(trace.read_text())["events"] if trace.exists() else []

    def stage(t):
        last = ""
        for e in events:
            if e["t"] <= t + 1e-6:
                last = f"{e['stage']}, after '{e['event']}'"
        return last

    tcp = {s: [] for s in "rl"}
    yaw = {s: [] for s in "rl"}
    gap, low = (np.inf, "", "", 0.0), (np.inf, "", 0.0)
    for i, q in enumerate(qpos):
        d.qpos[adr] = q
        mujoco.mj_kinematics(m, d)
        for s in "rl":
            st = d.site(f"{s}_tcp")
            tcp[s].append(st.xpos.copy())
            yaw[s].append(np.arctan2(st.xmat[4], st.xmat[1]))  # the finger-opening axis, seen from above
        if i % fg.GAP_EVERY == 0:
            g, a, b = fg.arms_closest(m, d, pairs)
            if g < gap[0]:
                gap = (g, a, b, i / fps)
            h, bn = fg.fingers_lowest(d, fingers, table_top)
            if h < low[0]:
                low = (h, bn, i / fps)
    jumps, fastest = [], 0.0
    for s in "rl":
        cols = [i for i, n in enumerate(names) if n in fn.au.ARM_JOINTS[s][1:]]  # the turning joints
        speed = np.abs(np.diff(qpos[:, cols], axis=0)).max(1) * fps
        fastest = max(fastest, float(speed.max()))
        bad = np.flatnonzero(speed > fg.JUMP_SPEED)
        if not len(bad):
            continue
        p, y = np.array(tcp[s]), np.array(yaw[s])
        for g in np.split(bad, np.flatnonzero(np.diff(bad) > 3) + 1):
            hand = np.linalg.norm(np.diff(p[g[0]:g[-1] + 2], axis=0), axis=1).max() * fps
            turn = np.degrees(abs((y[g[-1] + 1] - y[g[0]] + np.pi) % (2 * np.pi) - np.pi))
            jumps.append((g[0] / fps, s, len(g), float(speed[g].max()), float(hand), float(turn), stage(g[0] / fps)))
    return dict(seconds=len(qpos) / fps, gap=gap, low=low, fastest=fastest, jumps=sorted(jumps))


def main():
    paths = [Path(p) for p in sys.argv[1:] if p.endswith(".npz")]
    if not paths:
        sys.exit(__doc__)
    for a in sys.argv[1:]:
        if a.startswith("--robot="):  # a robot from robot/aharobot/variants.py
            fn.au.use_robot(a.split("=")[1])
    m = mujoco.MjModel.from_xml_path(str(fn.au.SCENE_XML))
    d = mujoco.MjData(m)
    pairs, fingers = fg.arm_pairs(m), fg.finger_meshes(m)
    for path in paths:
        try:
            r = check(path, m, d, pairs, fingers)
        except Exception as e:  # an unreadable or unrelated file shouldn't stop the rest
            print(f"{path}: could not read ({type(e).__name__}: {e})")
            continue
        wrong = [w for w, bad in (("arms overlap", r["gap"][0] < -fg.ARM_OVERLAP_TOL),
                                  ("fingers in the table", r["low"][0] < -fg.TABLE_TOL),
                                  ("arm jump", r["fastest"] > fg.JUMP_SPEED)) if bad]
        print(f"{path}: {r['seconds']:.1f} s. " + ("Would not count today: " + ", ".join(wrong) if wrong
                                                    else "Nothing a real arm couldn't do, by these three checks"))
        print(f"    arms at closest {r['gap'][0] * 1000:.0f} mm ({r['gap'][1]}/{r['gap'][2]} at {r['gap'][3]:.1f} s), "
              f"fingers at lowest {r['low'][0] * 1000:.1f} mm from the table top ({r['low'][1]} at {r['low'][2]:.1f} s), "
              f"fastest joint {r['fastest']:.1f} rad/s")
        for t, s, n, v, hand, turn, where in r["jumps"]:
            print(f"    jump at {t:6.2f} s, {'right' if s == 'r' else 'left'} arm: {n} frame{'' if n == 1 else 's'}, "
                  f"joint at {v:.0f} rad/s, hand at {hand:.1f} m/s, hand turned {turn:.0f} deg"
                  + (f"  ({where})" if where else ""))


if __name__ == "__main__":
    main()
