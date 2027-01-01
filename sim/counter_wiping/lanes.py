"""Which strokes out over a counter the arm makes without changing its shape, by how far to the side of the shoulder they are. Writes
homebot/data/wipe_lanes.json, from which the wiping skill picks where to stand.   python sim/counter_wiping/lanes.py -0.3 0.4 0.02 OUT.json"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "sim"), str(ROOT / "sim/counter_wiping")]

import numpy as np  # noqa: E402

from homebot import skills  # noqa: E402
from homebot.scenes import SCENES  # noqa: E402
from homebot.skills.candidates import rags  # noqa: E402

TURNS = (0, -15, 15, -30, 30)  # degrees the hand is turned from straight towards the wall
TOPS = (0.58, 0.55, 0.52, 0.49, 0.46, 0.42)  # how far out a stroke goes, best first


def main(lo, hi, step, out):
    skills.load_candidates()
    ctx, env, _ = SCENES["counter_wiping"].setup(0, None)
    for k, i in enumerate(ctx.memory["stood_at"]):  # nothing in the way
        env.data.joint(i + "_free").qpos[:3] = [3 + 0.3 * k, 0, 0.01]
    env.robot.wait(0.1)
    r, rows = ctx.robot, []
    z = float(ctx.tools.get("counter_left")["top"]["center"][2])
    sh = r.shoulder("right")
    for dx in np.arange(lo, hi + 1e-6, step):
        S = np.array([-0.6 - dx, rags.STAND_Y + sh[0]])
        base = (float(S[0] + sh[1]), rags.STAND_Y, np.pi / 2)
        got = []
        for turn in TURNS:
            for flip in (0, 1):
                for top in TOPS:
                    W, _ = rags.lane_poses(S, -0.6, 0.0, top, z, turn, flip)
                    q = r.arm_line("right", W, base=base, step=0.025, tries=12, self_gap=0.013)
                    if q:
                        got.append(dict(dx=round(float(dx), 3), turn=turn, flip=flip, top=top, q=[round(float(v), 3) for v in q[0][-1]]))
                        break
        rows += sorted(got, key=lambda g: -g["top"])[:4]
        print(round(float(dx), 2), [(g["top"], g["turn"], g["flip"]) for g in got], flush=True)
    Path(out).write_text("[\n" + ",\n".join(json.dumps(g) for g in rows) + "\n]\n")


if __name__ == "__main__":
    main(*map(float, sys.argv[1:4]), sys.argv[4])
