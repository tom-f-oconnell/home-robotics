"""One common form for why a run failed, so that runs can be grouped by it without looking at them, and the motion to show it afterwards.

    failures.note("dropped", step="mug to rack", parts=["mug"], at_s=41.2, height_cm=12)

adds a line to $HOMEBOT_FAIL_LOG (tools/batch.py gives every run its own): which check failed first, in which step, the parts or things involved (bodies of the
simulation, if possible: the clip aims at them), and when. at_s is simulated time; left out, it's the moment of the note, and the clip then shows more of what
came before; the same with exact=False, for the end of the step that failed. Anything else given is kept beside these, to split a group by.

While $HOMEBOT_FAIL_LOG is set, Controller also hands every step to track(), which keeps the whole motion at FPS pictures a second. If something was noted, the
motion and the model are saved beside the log when the scene changes or the program ends. tools/failure_clips.py turns them into clips. Without the variable none of this
happens.
"""

from __future__ import annotations

import atexit
import gzip
import hashlib
import json
import multiprocessing
import os
import re
import signal
import sys
import threading
from multiprocessing import util
from pathlib import Path

import numpy as np

FPS = 12.5
CHUNK = 1 << 20  # models are kept in pieces of this size, named by content: layouts of one chore share nearly all of theirs


class _Scene:
    """The motion of one simulated scene."""

    def __init__(self, m):
        self.m, self.t, self.q, self.mocap, self.noted = m, [], [], [], False
        self.name = f"{os.getpid()}-{_state['n']}"
        _state["n"] += 1


_state = dict(n=0, scene=None, pid=None, step=None)


def _log():
    f = os.environ.get("HOMEBOT_FAIL_LOG")
    return Path(f) if f else None


def note(check: str, step: str | None = None, parts=(), at_s: float | None = None, exact: bool = True, **numbers) -> dict:
    s = _state["scene"] if _state["pid"] == os.getpid() else None
    row = dict(check=check, step=step, parts=sorted(map(str, parts)), at_s=at_s if at_s is not None or not (s and s.t) else round(s.t[-1], 2), exact_time=exact and at_s is not None, **numbers)
    if _log():
        if s:
            s.noted, row["motion"] = True, s.name
        with open(_log(), "a") as out:
            out.write(json.dumps(row, default=str) + "\n")
    return row


def track(m, d):
    """Called after every physics step."""
    if "HOMEBOT_FAIL_LOG" not in os.environ:
        return
    s = _state["scene"]
    if s is None or s.m is not m or _state["pid"] != os.getpid() or d.time < s.t[-1] - 1e-9:
        if _state["pid"] != os.getpid():
            _at_the_end()
        else:
            save()
        s = _state["scene"] = _Scene(m)
    if not s.t or d.time - s.t[-1] >= 1 / FPS - 1e-6:
        s.t.append(float(d.time))
        s.q.append(d.qpos.astype(np.float32))
        s.mocap.append(np.concatenate([d.mocap_pos.ravel(), d.mocap_quat.ravel()]).astype(np.float32))


def _at_the_end():
    _state.update(pid=os.getpid(), scene=None)
    if multiprocessing.parent_process() is None:
        atexit.register(save)
    else:  # workers of a pool end without atexit
        util.Finalize(None, save, exitpriority=1)
    if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
        signal.signal(signal.SIGTERM, _told_to_stop)


def step(name):
    """What the chore is doing now, for a run that is stopped because it takes too long."""
    _state["step"] = name


def same_step(sid: str) -> str:
    """A loop's second pass is another try: "tidy.mug.2.pick" is "tidy.mug.pick"."""
    return re.sub(r"\.\d+(?=\.[^.]+$)", "", sid)


def unrecovered(steps, recovers=None) -> list:
    """The steps of a run that failed and were never made good. steps: dicts with "id" and "ok", in the order they ran, as in a homebot report.

    A step is made good by a later try of the same step that works, or by a later step that the task says does so: recovers = {"tidy_again": ["tidy",
    "check"]}, from "recovers" in the task's steps. In two loops that goes by the thing: "tidy.mug.pick" needs "tidy_again.mug.pick"."""
    last, at = {}, {}
    for k, s in enumerate(steps):
        last[same_step(s["id"])], at[same_step(s["id"])] = s, k

    def good(name):
        loop, _, rest = name.partition(".")
        for by, what in (recovers or {}).items():
            if loop in what:
                # the same thing in the later loop; for a plain step, all that the later step did
                redone = [x for x in last if (x == f"{by}.{rest}" if rest else x == by or x.startswith(by + ".")) and at[x] > at[name]]
                if redone and all(last[x]["ok"] for x in redone):
                    return True
        return False

    return [s for name, s in last.items() if not s["ok"] and not good(name)]


def _told_to_stop(*_):
    if multiprocessing.parent_process() is not None and not (_log() and (_log().parent / "too_long").exists()):
        os._exit(143)  # a pool that is done ends its workers this way: nothing failed
    note("took too long", _state["step"])
    sys.exit(143)


def save():
    """Write the motion of the scene so far, if something was noted in it."""
    s, log = _state["scene"], _log()
    if s is None or _state["pid"] != os.getpid() or not s.noted or not log or not s.t:
        return
    s.noted = False
    np.savez_compressed(log.parent / f"motion_{s.name}.npz", time=np.array(s.t), qpos=np.array(s.q), mocap=np.array(s.mocap))
    (log.parent / f"motion_{s.name}.model").write_text("\n".join(_put(s.m, log.parent.parent / "chunks")))


def _put(m, store: Path) -> list[str]:
    import mujoco

    buf = np.zeros(mujoco.mj_sizeModel(m), np.uint8)
    mujoco.mj_saveModel(m, None, buf)
    store.mkdir(parents=True, exist_ok=True)
    names = []
    for k in range(0, len(buf), CHUNK):
        piece = buf[k:k + CHUNK].tobytes()
        names.append(hashlib.sha256(piece).hexdigest()[:24])
        f = store / f"{names[-1]}.gz"
        if not f.exists():
            part = store / f".{names[-1]}.{os.getpid()}"
            part.write_bytes(gzip.compress(piece, 1))
            part.replace(f)  # several runs write here at once
    return names


def load(folder: Path, name: str):
    """(model, times, qpos, mocap) of a saved motion."""
    import mujoco

    store = folder.parent / "chunks"
    raw = b"".join(gzip.decompress((store / f"{n}.gz").read_bytes()) for n in (folder / f"motion_{name}.model").read_text().split())
    with np.load(folder / f"motion_{name}.npz") as z:
        return mujoco.MjModel.from_binary_path("run.mjb", {"run.mjb": raw}), z["time"], z["qpos"], z["mocap"]
