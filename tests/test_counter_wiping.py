"""Wiping counters: a rag from its box, wet and into the tub and the hamper; a round thing aside and back; a rag left in the hand."""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HEAD = """
import sys; sys.path[:0] = ['.', 'sim']
from homebot import skills; from homebot.core import run_skill; from homebot.scenes import SCENES
skills.load_candidates(); ctx, env, _ = SCENES['counter_wiping'].setup(SEED, None)
def do(name, **kw):
    r = run_skill(ctx, name, kw); assert r.ok, (name, r.failure, [(c.name, c.value) for c in r.checks]); return r
"""


def run(code, seed=0):
    env = {**os.environ, "HOMEBOT_ROBOT": "tall_onepost_tray", "HOMEBOT_VIDEO": "0"}
    env.pop("HOMEBOT_EYES", None)
    r = subprocess.run([sys.executable, "-c", HEAD.replace("SEED", str(seed)) + code + "\nprint('DONE')"], cwd=REPO, env=env, capture_output=True, text=True, timeout=400)
    assert "DONE" in r.stdout, r.stdout[-800:] + r.stderr[-1500:]
    return r.stdout


def test_damp_rag_to_hamper():
    """In layout 2 the rag used to catch on the mug by the sink, so that the tap stayed a little open."""
    run("""
do('fetch_cloth'); do('dampen_cloth')
assert ctx.robot.tcp_pose('right')[0][2] > 1.25  # carried high enough to pass over what stands there
do('drop_used_cloth'); do('empty_used_cloths')""", seed=2)


def test_round_bottle_goes_back():
    """In layout 0 the arm can't hold the oil bottle turned as it was; being round, it may go back at any turn."""
    run("do('set_aside', item='oil', surface='counter_right'); r = do('set_back', item='oil'); assert r.outputs['off_mm'] <= 20")


def test_hand_is_freed():
    run("""
from homebot.skills.candidates.set_aside import put_anywhere, set_aside, _lift, tops, top_of
do('set_aside', item='mug', surface='counter_right')
assert _lift(ctx, 'mug', 'right', top_of(ctx, 'mug')).ok
assert put_anywhere(ctx, 'mug') and not ctx.memory['held'].get('right')""")
