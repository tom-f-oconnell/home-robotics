"""One whole mixed load of a batch (tools/batch.py), two stock hands with larger pads and the bowl stand: number N stands for a layout, a friction
and a bowl. Two numbers in a row are the same layout and bowl at friction 0.8 and 0.5. Passes if every piece is in its place and the robot didn't touch itself.

    python tools/batch.py --seeds 0-17 --all --jobs 18 --limit 7200 --out outputs/loads_flat -- python sim/bowl_placement/load_run.py flat_pads {seed}
"""

import json
import os
import sys
from pathlib import Path

BOWLS = ("bowl_white", "simple", "bowl_patterned", "bowl_turquoise")


def main(hand, n, first_layout=22):
    layout, mu, bowl = first_layout + n // 2, (0.8, 0.5)[n % 2], BOWLS[n // 2 % 4]
    print(f"run {n}: {hand}, layout {layout}, friction {mu}, {bowl}", flush=True)
    os.environ["HOMEBOT_GRIP_MU"] = str(mu)  # read when the robot is built
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dishwasher_loading/scripts"))
    import full_load as fl

    fl.scene.use_dishwasher("real")
    r, _ = fl.run("tall_onepost", hand, layout, True, log=lambda s: print(s, flush=True), stand=bowl)
    print(json.dumps(dict(run=n, layout=layout, mu=mu, bowl=bowl, loaded=r["loaded"], bowls=r["by_type"].get("bowl"), touched_itself=bool(r.get("touched_itself")))
                     | dict(by_type=r["by_type"], fails=r["fails"], no_room=r.get("no_room"))), flush=True)
    return 0 if r["loaded"][0] == r["loaded"][1] and not r.get("touched_itself") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2])))
