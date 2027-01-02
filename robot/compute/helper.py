"""The computer that does the heavy thinking for the robot: a desktop on the home network, or the robot's own spare cores.

    python robot/compute/helper.py --pair                # on the desktop: shows a QR code for 2 minutes. Scan it in the phone app, under Helper
    python robot/compute/helper.py                       # on the desktop, whenever the robot works

Without the app: --make-key once, copy the file it names to the robot, and there set HOMEBOT_HELPER=desktop:7410.

The robot sends it function calls (find the dishes in this picture, plan this move) and it sends back the answers. It never talks to a motor. It
needs this repository at the same version, and the same versions of Python and MuJoCo. Anybody with the key can run any code here, so keep it
private, and keep the port inside the home.
"""

from __future__ import annotations

import argparse
import atexit
import functools
import multiprocessing as mp
import os
import pickle
import platform
import shutil
import socket
import sys
import threading
import time
import tempfile
import traceback
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "robot") not in sys.path:
    sys.path.insert(0, str(ROOT / "robot"))
from compute import wire  # noqa: E402

PORT = 7410
KEY = Path(os.environ.get("HOMEBOT_HELPER_KEY", Path.home() / ".config/home-robotics/helper.key"))


@functools.lru_cache
def versions() -> dict:
    """What has to be the same on both ends."""
    import hashlib
    import subprocess

    import mujoco

    run = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    git = f"{run('rev-parse', 'HEAD')[:12]} {hashlib.sha256(run('diff', 'HEAD', '--', '*.py').encode()).hexdigest()[:8]}"
    return dict(python=platform.python_version().rsplit(".", 1)[0], mujoco=mujoco.__version__, code=os.environ.get("HOMEBOT_CODE", git))


def _model(name, shelf):
    """A model another connection has already brought, or None."""
    f = Path(shelf) / name
    return f.read_bytes() if f.exists() else None


def serve_one(sock, key, shelf, nice=0):
    """One connection, in a process of its own. It ends with the connection, and whatever it was still working on ends with it."""
    os.environ["HOMEBOT_IN_HELPER"] = "1"
    atexit.unregister(shutil.rmtree)
    if nice:
        os.nice(nice)
    try:
        ch = wire.Channel(sock, key, quiet=5.0)
    except (wire.Lost, PermissionError) as e:
        print(f"refused: {e}", flush=True)
        os._exit(1)
    inbox, lock, ended = [], threading.Lock(), threading.Event()
    more = threading.Semaphore(0)

    def listen():
        try:
            while True:
                x = ch.receive()
                if x:
                    inbox.append(x)
                    more.release()
        except wire.Lost:
            os._exit(0)

    def still_here():
        while not ended.wait(0.3):
            try:
                with lock:
                    ch.send()
            except wire.Lost:
                os._exit(0)

    with lock:
        ch.send(pickle.dumps(versions()))
    threading.Thread(target=listen, daemon=True).start()
    threading.Thread(target=still_here, daemon=True).start()
    models, last = {}, None
    while True:
        more.acquire()
        n, body, blobs, setup, needs = pickle.loads(inbox.pop(0))
        t0, work, eyes = time.perf_counter(), time.process_time(), wire.models[0]
        try:
            for k, z in blobs.items():
                f = Path(shelf) / f"{k}.{os.getpid()}"
                f.write_bytes(zlib.decompress(z))
                f.rename(Path(shelf) / k)
            for k in needs:
                if k not in models and (raw := _model(k, shelf)) is not None:
                    models[k] = wire._Base(pickle.loads(raw), raw)
            missing = [k for k in needs if k not in models]
            if body is None or missing:
                answer = ("have", missing, 0.0)
            else:
                if setup is not None and setup != last:
                    wire.apply_settings(setup)
                    last = setup
                f, a, k, back = wire.unpack(body, models)
                out = f(*a, **k)
                answer = ("ok", wire.pack((out, {b: k[b] for b in back if b in k}))[0], time.perf_counter() - t0)
        except Exception as e:
            try:
                e.add_note("on the helper:\n" + traceback.format_exc())
                answer = ("error", wire.pack(e)[0], time.perf_counter() - t0)
            except Exception:
                answer = ("error", pickle.dumps(RuntimeError(traceback.format_exc())), time.perf_counter() - t0)
        eyes = wire.models[0] - eyes
        if not eyes:  # what it would take with a core to itself
            answer = (*answer[:2], time.process_time() - work)
        answer += (eyes,)
        while len(models) > 4:
            models.pop(next(iter(models)))
        with lock:
            try:
                ch.send(pickle.dumps((n, *answer), 5))
            except wire.Lost:
                os._exit(0)


def serve(host="0.0.0.0", port=PORT, key=None, nice=0, ready=None):
    import mujoco  # noqa: F401  so that each connection doesn't have to load it again

    key = KEY.read_bytes().strip() if key is None else key
    s = socket.create_server((host, port))
    if ready is not None:
        ready(s.getsockname()[1])
    ctx = mp.get_context("fork")
    running = []
    shelf = tempfile.mkdtemp(prefix="homebot-helper-")  # only this user can read it
    atexit.register(shutil.rmtree, shelf, True)
    while True:
        c, who = s.accept()
        p = ctx.Process(target=serve_one, args=(c, key, shelf, nice), daemon=True)
        p.start()
        c.close()
        running = [q for q in running if q.is_alive()] + [p]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--nice", type=int, default=0, help="let other programs go first")
    ap.add_argument("--make-key", action="store_true")
    ap.add_argument("--pair", action="store_true", help="let a robot in first, by a QR code")
    ap.add_argument("--at", default="", help="this computer's address in the home network, if it can't tell by itself (in Docker on Windows)")
    ap.add_argument("--name", default=socket.gethostname(), help="what the app calls it")
    ap.add_argument("--own", action="store_true", help=argparse.SUPPRESS)  # started by farm.py on the robot itself
    a = ap.parse_args()
    if a.own:
        key = sys.stdin.readline().strip().encode()
        # The pipe closes when the robot's program ends, even if it was killed: don't outlive it.
        threading.Thread(target=lambda: (os.read(0, 1), os._exit(0)), daemon=True).start()
        return serve("127.0.0.1", 0, key, nice=5, ready=lambda p: print(p, flush=True))
    from compute import link

    if a.make_key:
        if KEY.exists():
            raise SystemExit(f"{KEY} is there already; not changed")
        link.make_key(KEY)
        print(f"wrote {KEY}. Copy it to the same place on the robot, and show it to nobody")
        return
    if a.pair:
        if not KEY.exists():
            link.make_key(KEY)
        if not link.let_in(KEY.read_bytes().strip(), a.name, a.port, at=a.at):
            raise SystemExit("no robot came")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", a.port)) == 0:
                return  # a helper is running already
    if not KEY.exists():
        raise SystemExit(f"no key at {KEY}: run with --pair first")
    say = link.announce(KEY.read_bytes().strip(), a.name, a.port)  # noqa: F841  ends with this program
    print(f"listening on {a.host}:{a.port}, {versions()}", flush=True)
    serve(a.host, a.port, nice=a.nice)


if __name__ == "__main__":
    main()
