#!/bin/bash
# before_after.sh OLD_COMMIT TASK EYES SEED...: the same runs with the code of OLD_COMMIT and with this one, side by side
OLD=$1 T=$2 E=$3; shift 3
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HOMEBOT_VIDEO=0 HOMEBOT_EYES=$E
git worktree add -q --detach /tmp/old "$OLD"; ln -s "$PWD" /tmp/new
one() {
  V=$1 S=$2 O=/tmp/out/$T-e$E-s$S-$V; mkdir -p $O; cd /tmp/$V; export HOMEBOT_TALLY=/tmp/out/tally-$V HOMEBOT_SHARED=/tmp/out/shared-$V; a=$(date +%s)
  case $T in
    dishwasher_cycle) timeout 14000 python -W ignore sim/dishwasher_cycle/run_cycle.py --robot tall_onepost --seeds $S ;;
    dishwasher_loading) timeout 14000 python -W ignore sim/dishwasher_loading/scripts/full_load.py --seeds $S ;;
    detergent) timeout 14000 python -W ignore sim/detergent/dose.py --robot tall_onepost_tray --washer $([ $S = 0 ] && echo front || echo top) ;;
    *) timeout 14000 python -W ignore -m homebot.run $T --robot tall_onepost --candidates --seeds $S --out $O ;;
  esac > $O/log 2>&1
  echo "exit $? after $(( $(date +%s) - a )) s" >> $O/log
}
# the first run makes the files that all runs share (the dishes' shapes), so nothing else starts before they are there
if [ $T = dishwasher_loading ]; then (cd /tmp/new; timeout 90 python -W ignore sim/dishwasher_loading/scripts/full_load.py --seeds $1 > /dev/null 2>&1); fi
for S in "$@"; do one old $S & one new $S & done; wait
python - <<'P'
import glob, json, os
for d in sorted(glob.glob("/tmp/out/*-s*")):
    log = open(d + "/log", errors="replace").read().strip().splitlines()
    try:
        r = json.load(open(d + "/report.json"))
        print("RESULT", os.path.basename(d), json.dumps(dict(ok=r["success"], aborted=r["aborted_at"], sim_s=r["sim_time_s"], steps=[[s["id"], str(s["failure"])[:120]] for s in r["steps"] if not s["ok"]],
              checks=[[c["name"], str(c["value"])[:200]] for c in r["final_checks"] if c["passed"] is not True])), log[-1])
    except OSError:
        print("RESULT", os.path.basename(d), " | ".join(x[:900] for x in log[-3:]))
P
