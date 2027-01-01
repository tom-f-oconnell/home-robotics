"""Washing the fingers in the sink: one layout of the two-tub insert, and the soap pump."""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(*code):
    env = {**os.environ, "HOMEBOT_ROBOT": "tall_onepost"}
    env.pop("HOMEBOT_EYES", None)
    return subprocess.run([sys.executable, *code], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)


def test_insert_washes_both_hands():
    r = run("sim/hand_washing/wash.py", "0", "--sink", "--tap", "none")
    assert "0 PASS" in r.stdout, r.stdout[-1500:] + r.stderr[-800:]


def test_soap_pump_goes_down():
    r = run("-c", """
import sys; sys.path[:0] = ['.', 'sim']
from homebot import skills; from homebot.core import run_skill; from homebot.scenes import SCENES
skills.load_candidates(); ctx, env, _ = SCENES['sink_washing'].setup(0, None)
import mujoco; m = env.model; j = [k for k in range(m.njnt) if 'pump' in (m.joint(k).name or '')]
low = [0.0]; was = mujoco.get_mjcb_passive()
def see(m, d):
    if was: was(m, d)
    low[0] = max(low[0], abs(float(d.qpos[m.jnt_qposadr[j[0]]])))
mujoco.set_mjcb_passive(see)
r = run_skill(ctx, 'press_soap', dict(hand='right')); print('OK' if r.ok else r, 'pump_mm', round(low[0]*1000, 1))""")
    assert "OK" in r.stdout and float(r.stdout.split("pump_mm")[1].split()[0]) > 5, r.stdout[-800:] + r.stderr[-1500:]
