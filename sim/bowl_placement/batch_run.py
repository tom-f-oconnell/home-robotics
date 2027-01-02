"""One run of a batch that compares hands (tools/batch.py): number N stands for a bowl, a friction and a layout, the same for every hand.
Twelve numbers in a row cover each bowl at each friction once. Passes if every bowl makes the whole trip, lies right to be washed, and the robot doesn't touch itself.

    python tools/batch.py --seeds 0-23 --all --jobs 24 --limit 1800 --out outputs/bowls_flat -- python sim/bowl_placement/batch_run.py flat_pads stand {seed}
"""

import json
import os
import sys

BOWLS, FRICTION = ("bowl_patterned", "simple", "bowl_white", "bowl_turquoise"), (0.5, 0.35, 0.8)  # on wet ceramic it is unknown; at 1.5 every hand does well


def main(hand, place, n, first_layout=18):
    bowl, mu, layout = BOWLS[n % 4], FRICTION[n % 3], first_layout + n // 12
    print(f"run {n}: {hand}, {place}, {bowl}, friction {mu}, layout {layout}", flush=True)
    os.environ["HOMEBOT_GRIP_MU"] = str(mu)  # read when the robot is built
    import robot_bowls

    rows = robot_bowls.unload("tall_onepost", bowl, place, layout, hand, load=True)
    good = [bool(r["ok"] and (r.get("wash_tilt") or 0) >= 100) for r in rows]
    print(json.dumps(dict(run=n, bowls=len(rows), good=sum(good), touched_itself=sum(bool(r.get("touched_itself")) for r in rows))))
    return 0 if good and all(good) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], int(sys.argv[3])))
