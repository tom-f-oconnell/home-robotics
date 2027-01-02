"""Robot and helper get to know each other once, by a QR code, and find each other again when an address changes.

    let_in(key, name, port)          # on the helper: shows the code, and gives the robot that comes with it the helper's key
    join(code, key_file)             # on the robot, with the code that the phone has scanned: {"id", "name", "at"}
    reach(at, key)                   # on the robot: whether the helper is there, is at the same version, and how fast the line is

The code holds a secret that works once and for OPEN_S. It opens one encrypted connection (wire.Channel), and over that comes the lasting key.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

from . import wire

if str(wire.ROOT) not in sys.path:
    sys.path.insert(0, str(wire.ROOT))  # for homebot.app

OPEN_S = 120.0  # s
SERVICE = "_homebot-helper._tcp.local."


def make_key(path: Path, key: str | None = None):
    """A file that only this user can read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".new")
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write(key or secrets.token_hex(32))
    os.replace(new, path)


def name_of(key: bytes) -> str:
    """The helper's id: says nothing about the key."""
    return hashlib.sha256(b"homebot helper" + key).hexdigest()[:8]


def announce(key, name, port):
    """Says in the home network that the helper is here, from a program of its own that ends with this one."""
    return subprocess.Popen([sys.executable, "-m", "homebot.app.network", SERVICE, name, str(port), f"id={name_of(key)}"], cwd=wire.ROOT, stdin=subprocess.PIPE)


def let_in(key: bytes, name: str, port: int, at="", seconds=OPEN_S, show=None) -> bool:
    """Shows a code and waits for a robot that has it. The door is the next port after the helper's own."""
    from homebot.app import network, pairing

    secret = secrets.token_urlsafe(24)
    with socket.create_server(("0.0.0.0", port + 1 if port else 0)) as s:
        door = s.getsockname()[1]
        where = [f"{x}:{door}" for x in ([at] if at else network.addresses())]
        uri = "homebot://helper?" + urlencode({"id": name_of(key), "n": name, "s": secret, "at": ",".join(where)})
        print(f"Scan this in the robot's phone app, under Helper, within {seconds / 60:.0f} minutes:", flush=True)
        (show or pairing.show)(uri)
        until = time.monotonic() + seconds
        while (left := until - time.monotonic()) > 0:
            s.settimeout(left)
            try:
                c, _ = s.accept()
            except TimeoutError:
                break
            try:
                ch = wire.Channel(c, secret.encode(), quiet=5.0)
                who = json.loads(ch.receive())
                ch.send(json.dumps({"key": key.decode(), "port": port, "id": name_of(key), "name": name}).encode())
                if ch.receive() == b"got it":
                    print(f"{who.get('name', 'The robot')} is linked", flush=True)
                    return True
            except (wire.Lost, PermissionError, ValueError) as e:
                print(f"somebody came without the right code: {e}", flush=True)
            finally:
                c.close()
    return False


def join(code: str, key_file: Path, name="The robot") -> dict:
    """Raises ValueError, PermissionError or ConnectionError with words for the person."""
    u = urlparse(code.strip())
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    if u.scheme != "homebot" or u.netloc != "helper" or not q.get("s") or not q.get("at"):
        raise ValueError("That isn't a helper's code")
    for at in q["at"].split(",")[:6]:
        host, _, door = at.rpartition(":")
        try:
            ch = wire.Channel(socket.create_connection((host, int(door)), timeout=3.0), q["s"].encode(), quiet=5.0)
        except PermissionError as e:
            raise PermissionError("The helper doesn't know that code. Make a new one") from e
        except OSError:
            continue
        ch.send(json.dumps({"name": name}).encode())
        got = json.loads(ch.receive())
        make_key(key_file, got["key"])
        ch.send(b"got it")
        ch.close()
        return {"id": got["id"], "name": got["name"], "at": f"{host}:{got['port']}"}
    raise ConnectionError("The robot can't reach that computer. Is it in the same network, and does its firewall let ports 7410 and 7411 through?")


def reach(at: str, key: bytes, test=False) -> dict:
    """{"ok", "why", "ms"}, and with test also how long small questions take and how fast pictures go. Raises OSError if nobody is there."""
    from .farm import _Named, echo
    from .helper import versions

    host, _, port = at.rpartition(":")
    t0 = time.perf_counter()
    ch = wire.Channel(socket.create_connection((host, int(port)), timeout=3.0), key, quiet=6.0)
    try:
        theirs = b""
        while not theirs:
            theirs = ch.receive()
        out = {"ok": True, "ms": round((time.perf_counter() - t0) * 1e3)}
        theirs, mine = pickle.loads(theirs), versions()
        if theirs != mine:
            odd = [k for k in mine if theirs.get(k) != mine[k]]
            names = {"python": "Python", "mujoco": "MuJoCo", "code": "the robot's code"}
            return {**out, "ok": False, "why": "Not the same version of " + " and ".join(names.get(k, k) for k in odd) + " on both", "theirs": theirs, "mine": mine}
        if not test:
            return out

        def ask(x):
            t = time.perf_counter()
            ch.send(pickle.dumps((1, wire.pack((_Named(echo), (x,), {}, []))[0], {}, None, []), 5))
            while not (got := ch.receive()):
                pass
            n, kind, body, *_ = pickle.loads(got)
            if kind != "ok" or wire.unpack(body, {})[0] != len(x):
                raise wire.Lost("a wrong answer")
            return time.perf_counter() - t

        small = sorted(ask(bytes(k)) * 1e3 for k in range(40))
        picture = os.urandom(4_000_000)  # as large as one picture, and can't be squeezed
        large = sorted(ask(picture) for _ in range(3))
        return {**out, "small_ms": round(small[20], 1), "worst_ms": round(small[-1], 1), "picture_s": round(large[1], 2), "mb_s": round(4 / large[1], 1)}
    finally:
        ch.close()
