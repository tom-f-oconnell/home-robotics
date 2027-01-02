"""Run a task in simulation and write its run directory (report, frames, traces, video).

    python -m homebot.run clear_print_bed --seeds 0 1 2
    python -m homebot.run clear_print_bed --seeds 0 --overrides '{"flex": {"depth": 0.014}}'
    python -m homebot.run my_task --candidates        # allow skills from skills/candidates/
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*[Aa]ttach.*")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--stop-after")
    ap.add_argument("--overrides", type=json.loads, default=None, help='{"step_id": {"arg": value}}')
    ap.add_argument("--out", help="run directory (one seed only)")
    ap.add_argument("--candidates", action="store_true", help="load candidate skills (simulation only)")
    ap.add_argument("--robot", default=os.environ.get("HOMEBOT_ROBOT") or "stock",
                    help="a robot from robot/aharobot/variants.py")
    a = ap.parse_args()
    os.environ["HOMEBOT_ROBOT"] = a.robot
    from . import control, skills
    from .tasks import RUNS_DIR, load_task, run_task

    if a.candidates:
        skills.load_candidates()
    ok_all = True
    for s in a.seeds:
        name = load_task(a.task)["name"]
        run_dir = Path(a.out) if a.out else RUNS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}_s{s}"
        run_dir.mkdir(parents=True, exist_ok=True)
        status = run_dir / "status.json"
        status.write_text(json.dumps({"state": "running", "pid": os.getpid(), "started": time.time(), "seed": s}))
        try:
            r = run_task(a.task, seed=s, stop_after=a.stop_after, overrides=a.overrides, run_dir=run_dir)
        except Exception:
            status.write_text(json.dumps({"state": "crashed", "seed": s, "traceback": traceback.format_exc()}))
            control.done(crashed=True)
            control.hang_up()
            raise
        status.write_text(json.dumps({"state": "finished", "seed": s, "success": r["success"]}))
        ok_all &= r["success"]
        steps = " ".join(f"{x['id']}:{'ok' if x['ok'] else 'FAIL'}" for x in r["steps"])
        fin = " ".join(f"{c['name']}={'PASS' if c['passed'] else 'FAIL'}" for c in r["final_checks"])
        print(f"seed {s}: {'SUCCESS' if r['success'] else 'FAILED'} | {steps} | {fin} | {r['run_dir']}")
    control.hang_up()
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
