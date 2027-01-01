"""Where the heavy parts of a chore run: here, on the robot's spare cores, or on a helper on the home network. The chore's code
is the same in all three cases.

    @job()
    def plan_base(m, d, ...): ...            # a function that only depends on what it is given, and moves nothing

    plan = plan_base(m, d, ...)              # as ever; runs wherever HOMEBOT_HELPER says
    p = plan_base.soon(m, d, ...)            # start it now ...
    drive_somewhere()
    plan = p.result()                        # ... and wait only for what is left of it

HOMEBOT_HELPER: empty (default): everything runs in this program, one thing after another. "local": in processes of
their own on this computer, for the Jetson or a mini PC. "host:port": on a helper (helper.py), for a Raspberry Pi.

If the helper doesn't answer, the robot works it out by itself, more slowly, in such a process of its own, and takes whichever answer comes
first. So a chore never needs the network, it only gets slower without it. `farm.while_waiting` is called about 50 times a second while
the chore waits, for whatever must not stop, such as watching for the cat.
"""

from __future__ import annotations

import atexit
import functools
import inspect
import os
import pickle
import queue
import secrets
import socket
import threading
import time
import zlib

from . import wire

GRACE = 1.0  # s without the helper before the robot starts on the job itself
now = time.perf_counter


class Job:
    def __init__(self, name, n):
        self.name, self.n = name, n
        self.done = threading.Event()
        self.answer, self.where = None, None
        self.back = {}
        self.at, self.needed, self.ended = now(), None, None
        self.seconds = self.bytes = self.eyes = 0.0
        self.mark = farm.clock()
        self.kind, self.hurry, self.fetched = None, None, False

    def drop(self):
        """Nobody needs the answer any more."""
        self._got(("ok", None), "dropped")

    def _got(self, answer, where, seconds=0.0, size=0, eyes=0.0):
        if not self.done.is_set():
            self.answer, self.where, self.seconds, self.ended = answer, where, seconds, now()
            self.bytes, self.eyes = size, eyes
            self.done.set()

    def result(self):
        """The answer, waiting for it if need be. Raises what the function raised."""
        if not self.fetched:
            self.needed = self.needed or now()
            mark = farm.clock()
            while not self.done.wait(0.02):
                if farm.while_waiting:
                    farm.while_waiting()
                farm._hedge(self)
            self.fetched = True
            farm.log.append(dict(job=self.name, where=self.where, asked=self.mark, needed=mark, seconds=round(self.seconds, 4),
                                 bytes=int(self.bytes), eyes=round(self.eyes, 4), lane=self.kind, t0=self.at, t1=self.needed, ahead=round(self.needed - self.at, 4), waited=round(max(self.ended - self.needed, 0), 4)))
            if self.answer[0] == "ok" and self.where != "here":
                out, changed = wire.unpack(self.answer[1], {})
                for k, v in changed.items():
                    self.back[k].clear()
                    self.back[k].update(v)
                self.answer = ("ok", out)
            elif self.answer[0] == "error" and self.where != "here":
                self.answer = ("error", wire.unpack(self.answer[1], {}))
        if self.answer[0] == "error":
            raise self.answer[1]
        return self.answer[1]


class Lane:
    """One connection: does one job after another, and comes back by itself when the connection breaks."""

    def __init__(self, host, port, key, where, quiet=1.5):
        self.to, self.key, self.where, self.quiet = (host, port), key, where, quiet
        self.q: queue.Queue = queue.Queue()
        self.down_since, self.refused, self.ch = now(), None, None
        self.load = 0  # jobs waiting or being done
        self.bringing = None  # since when it has been sending a whole model, which takes a while over slow Wi-Fi
        threading.Thread(target=self._work, daemon=True).start()

    @property
    def down(self) -> float:
        """Seconds without a connection."""
        return 0.0 if self.down_since is None else now() - self.down_since

    def _connect(self):
        from .helper import versions

        ch = wire.Channel(socket.create_connection(self.to, timeout=self.quiet), self.key, self.quiet)
        theirs = b""
        while not theirs:
            theirs = ch.receive()
        theirs, mine = pickle.loads(theirs), versions()
        if theirs != mine:
            raise PermissionError(f"the helper has {theirs}, the robot {mine}")
        self.ch, self.known, self.setup, self.down_since = ch, set(), None, None

    def _work(self):
        item = None
        while True:
            try:
                if self.ch is None:
                    self._connect()
                    self.refused = None
                if item is None:
                    try:
                        item = self.q.get(timeout=0.25)
                    except queue.Empty:
                        self.ch.send()
                        self._hear()
                        continue
                if item[0].done.is_set():  # somebody else was quicker
                    item = None
                    self.load -= 1
                    continue
                self._one(*item)
                item = None
                self.load -= 1
            except PermissionError as e:
                if self.refused is None:
                    print(f"compute: {self.to[0]}:{self.to[1]} refused: {e}", flush=True)
                self.refused = str(e)
                self._drop(5.0)
            except OSError:
                self._drop(0.3)

    def _hear(self):
        """Read the "still here"s that have come in meanwhile."""
        import select

        while select.select([self.ch.sock], [], [], 0)[0]:
            self.ch.receive()

    def _drop(self, pause):
        if self.ch is not None:
            self.ch.close()
        self.ch = self.bringing = None
        self.down_since = self.down_since or now()
        time.sleep(pause)

    def _call(self, job, n, body, models, setup, names):
        """One question and its answer: (kind, answer, seconds of work, of which in the vision models)."""
        self.ch.send(pickle.dumps((n, body, models, setup, names), 5))
        while True:
            x = self.ch.receive()
            if x:
                got, *answer = pickle.loads(x)
                if got == n:
                    return answer
            self.ch.send()
            if job.done.is_set() and now() - job.ended > 1.0:  # somebody else was quicker: start afresh, which ends the work there
                raise wire.Lost("given up")

    def _one(self, job, body, models, setup):
        before = self.ch.up + self.ch.down
        new = [k for k in models if k not in self.known]
        if new:
            self.bringing = now()
            with farm.bringing:  # a model is many MB: one connection brings it, and the others find it there
                missing = self._call(job, 0, None, {}, None, new)[1]
                if missing:
                    self._call(job, 0, None, {k: zlib.compress(models[k], 1) for k in missing}, None, new)
            self.known |= set(new)
            self.bringing = None
        kind, out, seconds, eyes = self._call(job, job.n, body, {}, setup if setup != self.setup else None, list(models))
        self.setup = setup
        job._got((kind, out), self.where, seconds, self.ch.up + self.ch.down - before, eyes)


class Farm:
    def __init__(self):
        self.log: list[dict] = []
        self.clock = lambda: None  # a simulation sets this to its own time, for the log
        self.while_waiting = None
        self.n = 0
        self.remote, self.spare, self.own = {}, {}, None
        self.lock, self.bringing = threading.Lock(), threading.Lock()

    @property
    def workers(self) -> int:
        """How many searches to run at once."""
        return int(os.environ.get("HOMEBOT_WORKERS", 4)) if self.helper else 1

    @property
    def slow(self) -> float:
        """How many times as long as on a desktop a search may take. HOMEBOT_SLOW: 5 on a Pi 4, 2 on a Pi 5 or Jetson (README.md)."""
        return float(os.environ.get("HOMEBOT_SLOW", 1))

    @property
    def helper(self) -> str:
        return "" if os.environ.get("HOMEBOT_IN_HELPER") else os.environ.get("HOMEBOT_HELPER", "")

    def _own_port(self):
        """A helper on this computer, started when first needed. Returns its port and key."""
        if self.own is None:
            import subprocess
            import sys

            key = secrets.token_hex(32)
            p = subprocess.Popen([sys.executable, str(wire.ROOT / "robot/compute/helper.py"), "--own"], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, text=True)
            p.stdin.write(key + "\n")
            p.stdin.flush()
            atexit.register(p.kill)
            self.own = int(p.stdout.readline()), key.encode(), p
        return self.own[:2]

    def _lane(self, kind, which):
        """The connection for a kind of job. "plan" jobs don't depend on each other and go to the least busy of several."""
        with self.lock:
            lanes = self.remote if which == "remote" else self.spare
            if kind == "plan":
                n = self.workers if which == "remote" else min(self.workers, max(1, (os.cpu_count() or 2) - 1))
                open_ = [lanes[k] for k in lanes if k.startswith("plan")]
                free = [x for x in open_ if x.load == 0]
                if not free and len(open_) >= n:
                    return min(open_, key=lambda x: x.load)
                if free:
                    return free[0]
                kind = f"plan{len(open_)}"
            if kind not in lanes:
                if which == "remote":
                    from .helper import KEY

                    host, _, port = self.helper.rpartition(":")
                    lanes[kind] = Lane(host, int(port), KEY.read_bytes().strip(), "helper")
                else:
                    port, key = self._own_port()
                    lanes[kind] = Lane("127.0.0.1", port, key, "robot", quiet=20.0)
            return lanes[kind]

    def submit(self, f, a, k, lane, back, hurry) -> Job:
        self.n += 1
        f = getattr(f, "direct", f)
        j, eyes = Job(f.__name__, self.n), wire.models[0]
        j.kind = lane
        j.back = {b: k[b] for b in back if k.get(b) is not None}
        if not self.helper:
            try:
                answer = ("ok", f(*a, **k))
            except Exception as e:
                answer = ("error", e)
            j._got(answer, "here", now() - j.at, 0, wire.models[0] - eyes)
            return j
        body, blobs = wire.pack((_Named(f), a, k, list(j.back)))
        j.hurry, j.parcel = hurry, (body, blobs, wire.settings())
        j.hedged = self.helper == "local"
        self._put(j, "spare" if j.hedged else "remote")
        return j

    def _put(self, j, which):
        x = self._lane(j.kind, which)
        x.load += 1
        if which == "remote":
            j.lane = x
        x.q.put((j, *j.parcel))

    def _hedge(self, j):
        """The helper is gone, or takes too long: start on it here as well."""
        slow = j.lane.bringing
        if not j.hedged and (j.lane.down > GRACE or (slow and now() - slow > GRACE) or (j.hurry and now() - j.at > j.hurry)):
            j.hedged = True
            self._put(j, "spare")

    @property
    def connected(self) -> bool:
        """Whether the helper answered a moment ago. Always true without one."""
        return self.helper in ("", "local") or all(x.down == 0 for x in self.remote.values())


def first(calls, good=lambda x: x is not None, ahead=None):
    """The first answer, in order, that is good, as (its number, the answer), or None. calls: a list or generator of (job function,
    its arguments by name). Without a helper this is a plain loop. With one, several are worked on at once; the result is the same."""
    it, running, n = iter(enumerate(calls)), [], ahead or farm.workers
    while True:
        while len(running) < n and (x := next(it, None)) is not None:
            k, (f, how) = x
            running.append((k, f.soon(**how)))
        if not running:
            return None
        k, j = running.pop(0)
        x = j.result()
        if good(x):
            for _, j in running:
                j.drop()
            return k, x


def as_done(jobs):
    """The jobs, each as soon as its answer is there."""
    left, since = list(jobs), now()
    for j in left:
        j.needed = since
    while left:
        ready = [j for j in left if j.done.is_set()]
        for j in ready:
            left.remove(j)
            yield j
        if not ready:
            left[0].done.wait(0.01)
            if farm.while_waiting:
                farm.while_waiting()
            for j in left:
                farm._hedge(j)


class _Named:
    """Names a @job function so that the helper finds the function itself."""

    def __init__(self, f):
        self.module, self.name = f.__module__, f.__qualname__

    def __call__(self, *a, **k):
        import importlib

        f = importlib.import_module(self.module)
        for part in self.name.split("."):
            f = getattr(f, part)
        return f.direct(*a, **k)


farm = Farm()


def job(lane="plan", back=(), hurry: float | None = None):
    """For a function that only depends on what it is given and the modules' settings, and changes nothing but the dicts named in `back`.
    lane: jobs of one lane are done one after another. hurry: s after which the robot starts on it too."""
    def wrap(f):
        names = list(inspect.signature(f).parameters)

        def soon(*a, **k):
            k = {**dict(zip(names, a)), **k}
            return farm.submit(f, (), k, lane, back, hurry)

        @functools.wraps(f)
        def g(*a, **k):
            if not farm.helper:
                return f(*a, **k)
            return soon(*a, **k).result()

        g.soon, g.direct = soon, f
        return g
    return wrap


@job(lane="eyes")
def echo(x):
    """How much was sent: to time the way there and back."""
    return len(x)
