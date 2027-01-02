"""What goes over the network between the robot and its helper: who may talk, how messages are framed, and how a function
call with a whole MuJoCo scene in it becomes a small message.

Both ends must know the same secret key. Every message is encrypted (ChaCha20-Poly1305, which is quick on a Raspberry Pi too) and checked before it
is unpacked, so nobody without the key can read anything or make the other end do anything. Each connection has keys of its own, which are
forgotten when it ends: whoever gets hold of the secret later can't read what was recorded before.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import os
import pickle
import socket
import struct
import sys
import zlib
from pathlib import Path

import cloudpickle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MOST = 1 << 30  # bytes in one message
models = [0.0]  # s spent so far in the vision models, which a graphics chip does far faster (for sim/compute/replay.py)
SIMPLE = (int, float, str, bool, type(None), np.ndarray, np.generic)


class Lost(ConnectionError):
    """The other end is gone, or hasn't said anything for too long."""


class Channel:
    def __init__(self, sock: socket.socket, key: bytes, quiet: float = 1.5):
        """quiet: seconds without a word after which the other end counts as gone. It says so much as "still here" every 0.3 s."""
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(quiet)
        self.sock, self.sent, self.got = sock, 0, 0
        self.up = self.down = 0  # bytes
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

        once = X25519PrivateKey.generate()
        mine = once.public_key().public_bytes_raw()
        try:
            sock.sendall(mine)
            yours = self._read(32)
            code = lambda a, b: hmac.new(key, b"hello" + a + b, hashlib.sha256).digest()  # noqa: E731
            sock.sendall(code(mine, yours))
            if mine == yours or not hmac.compare_digest(self._read(32), code(yours, mine)):
                raise PermissionError("the other end has another key")
        except OSError as e:
            if isinstance(e, PermissionError):
                raise
            raise Lost(str(e)) from e
        # a key for each direction of this connection only, so that no message can be played back later or the other way
        try:
            shared = once.exchange(X25519PublicKey.from_public_bytes(yours))
        except ValueError as e:
            raise PermissionError("the other end sent no proper key") from e
        self.out, self.into = (ChaCha20Poly1305(hmac.new(key, b"talk" + a + b + shared, hashlib.sha256).digest()) for a, b in ((mine, yours), (yours, mine)))

    def _read(self, n):
        buf = bytearray()
        while len(buf) < n:
            try:
                x = self.sock.recv(min(n - len(buf), 1 << 20))
            except OSError as e:
                raise Lost(str(e)) from e
            if not x:
                raise Lost("closed")
            buf += x
        return bytes(buf)

    def send(self, body: bytes = b""):
        """An empty message means "still here"."""
        size = struct.pack(">Q", len(body) + 16)
        msg = size + self.out.encrypt(struct.pack(">IQ", 0, self.sent), body, size)  # numbered: each can come only once, and in order
        self.sent += 1
        try:
            view = memoryview(msg)
            while view:  # not sendall: its time limit is for the whole message
                view = view[self.sock.send(view[:1 << 16]):]
        except OSError as e:
            raise Lost(str(e)) from e
        self.up += len(msg)

    def receive(self) -> bytes:
        from cryptography.exceptions import InvalidTag

        size = self._read(8)
        n = struct.unpack(">Q", size)[0]
        if not 16 <= n <= MOST:
            raise Lost("message too long")
        try:
            body = self.into.decrypt(struct.pack(">IQ", 0, self.got), self._read(n), size)
        except InvalidTag as e:
            raise Lost("a message that wasn't made by the other end") from e
        self.got += 1
        self.down += n + 8
        return body

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


# ------------------------------------------------------------------------------------- packing

PLACES = ("xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat", "cam_xpos", "cam_xmat", "light_xpos",
          "light_xdir", "subtree_com", "cdof", "cinert")  # where things are, as the robot last worked it out. The rest is mjSTATE_INTEGRATION
BULK = ("mesh_", "tex_", "hfield_", "skin_", "flex_")  # shapes and pictures: most of a model, and nobody changes them once it's built
_known: dict[int, "_Base"] = {}


def _arrays(m):
    return [k for k in dir(m) if not k.startswith(("_",) + BULK) and isinstance(getattr(m, k), np.ndarray)]


def _options(m) -> dict:
    return {k: np.array(v) if isinstance(v, np.ndarray) else v for k in dir(m.opt) if not k.startswith("_")
            and isinstance(v := getattr(m.opt, k), (int, float, np.ndarray))}


def _differ(a, b):
    return a != b if not isinstance(a, np.ndarray) else not np.array_equal(a, b)


class _Base:
    """A model as it was when it was first seen, and what has been changed in it since."""

    def __init__(self, m, raw=None):
        self.m = m  # kept, so that its id stays its own
        self.raw = pickle.dumps(m, 5) if raw is None else raw
        self.name = hashlib.blake2b(self.raw, digest_size=16).hexdigest()
        self.was = {k: getattr(m, k).copy() for k in _arrays(m)}
        self.opt = _options(m)

    def changes(self):
        opt = _options(self.m)
        return {k: getattr(self.m, k).copy() for k, v in self.was.items() if not np.array_equal(getattr(self.m, k), v)}, {
            k: v for k, v in opt.items() if _differ(v, self.opt[k])}

    def become(self, arrays, opt):
        """On the other end: the model with these changes, and no others."""
        for k, v in self.was.items():
            new = arrays.get(k, v)
            if not np.array_equal(getattr(self.m, k), new):
                getattr(self.m, k)[:] = new
        for k, v in self.opt.items():
            v = opt.get(k, v)
            if isinstance(v, np.ndarray):
                getattr(self.m.opt, k)[:] = v
            elif getattr(self.m.opt, k) != v:
                setattr(self.m.opt, k, v)
        return self.m


def base_of(m) -> _Base:
    b = _known.get(id(m))
    if b is None:
        b = _known[id(m)] = _Base(m)
        while len(_known) > 8:
            _known.pop(next(iter(_known)))
    return b


def _state(m, d):
    import mujoco

    x = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, x, mujoco.mjtState.mjSTATE_INTEGRATION)
    return x


def _small(a: np.ndarray):
    """A large array, such as a picture, packed. Exactly the same numbers come out."""
    lean = a.astype(np.float32) if a.dtype == np.float64 and np.array_equal(a.astype(np.float32), a) else a
    return zlib.compress(np.ascontiguousarray(lean).tobytes(), 1), lean.dtype.str, a.shape, a.dtype.str


def _large(z, lean, shape, dtype):
    return np.frombuffer(zlib.decompress(z), lean).reshape(shape).astype(dtype)


class Packer(cloudpickle.Pickler):
    """Pickles anything. Of a MuJoCo model only the changes go in: the model itself is sent once, under a name made from
    what is in it (`models`: name -> bytes)."""

    def __init__(self, file, models: dict):
        super().__init__(file, protocol=5)
        self.models = models

    def persistent_id(self, x):
        import mujoco

        if isinstance(x, mujoco.MjModel):
            b = base_of(x)
            self.models[b.name] = b.raw
            return "model", b.name, *b.changes()
        if isinstance(x, mujoco.MjData):
            return "data", self.persistent_id(x.model), _state(x.model, x), {k: np.array(getattr(x, k)) for k in PLACES}
        return None

    def reducer_override(self, x):
        if hasattr(type(x), "to_send"):  # knows a smaller form of itself, good enough for the other end
            return x.to_send()
        if type(x) is np.ndarray and x.nbytes > 20000 and x.dtype.kind in "uifb":
            return _large, _small(x)
        return super().reducer_override(x)


class Unpacker(pickle.Unpickler):
    def __init__(self, file, models: dict):
        """models: name -> _Base"""
        super().__init__(file)
        self.models, self.ready = models, {}

    def persistent_load(self, pid):
        import mujoco

        if pid[0] == "model":
            if pid[1] not in self.ready:
                self.ready[pid[1]] = self.models[pid[1]].become(*pid[2:])
            return self.ready[pid[1]]
        _, model, state, places = pid
        m = self.persistent_load(model)
        d = mujoco.MjData(m)
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        for k, v in places.items():
            getattr(d, k)[:] = v
        return d


def pack(x) -> tuple[bytes, dict]:
    f, models = io.BytesIO(), {}
    Packer(f, models).dump(x)
    return f.getvalue(), models


def unpack(body: bytes, models: dict):
    return Unpacker(io.BytesIO(body), models).load()


# ------------------------------------------------------------------------------- settings of the chore

def _simple(x, deep=3) -> bool:
    if isinstance(x, np.ndarray):
        return x.dtype != object and x.nbytes < 50000
    if isinstance(x, SIMPLE):
        return not isinstance(x, str) or len(x) < 20000
    if not deep or not isinstance(x, (tuple, list, dict, set, frozenset)) or len(x) > 2000:
        return False
    if isinstance(x, dict):
        return all(_simple(k, deep - 1) and _simple(v, deep - 1) for k, v in x.items())
    return type(x) in (tuple, list, set, frozenset) and all(_simple(v, deep - 1) for v in x)


def settings() -> bytes:
    """Chores set numbers and switches on modules (which robot, how deep the door stands). The helper needs the same ones."""
    out = {}
    for name, mod in sorted(sys.modules.items()):
        if name == "__main__" or name.startswith(("compute", "robot.compute")) or not str(getattr(mod, "__file__", "") or "").startswith(str(ROOT)):
            continue
        out[name] = {k: v for k, v in vars(mod).items() if not k.startswith("_") and _simple(v)}
    paths = [os.path.relpath(p, ROOT) for p in sys.path if p and str(Path(p).resolve()).startswith(str(ROOT))]
    return pickle.dumps((paths, out), 5)


def apply_settings(body: bytes):
    import importlib

    paths, mods = pickle.loads(body)
    for p in reversed(paths):
        p = str((ROOT / p).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
    for name, values in mods.items():
        try:
            mod = importlib.import_module(name)
        except Exception:  # a script, or something only the robot's side has
            continue
        for k, v in values.items():
            old = getattr(mod, k, None)
            if isinstance(old, dict) and isinstance(v, dict):  # others may hold the same dict
                old.clear()
                old.update(v)
            else:
                setattr(mod, k, v)
