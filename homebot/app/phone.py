"""A phone without a screen: pairs with a hub the way the app does, times the lines, and can watch them for a while. To try the network between the robot's
computer, the helper and a third computer, before or without the app.

    python -m homebot.app.phone 'homebot://robot?...'                                  # the code that the hub shows
    python -m homebot.app.phone 'homebot://robot?...' --helper 'homebot://helper?...'  # also links the helper
    python -m homebot.app.phone --watch 30                                             # comes back with the key it has, and watches for 30 minutes
"""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import statistics
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import aiohttp

from .files import read, write
from .pairing import b64, code, unb64


class Phone:
    def __init__(self, uri=None, name="Test phone"):
        self.code = {k: v[0] for k, v in parse_qs(urlparse(uri).query).items()} if uri else {}
        self.key, self.id, self.name = secrets.token_bytes(32), None, name

    async def connect(self, session, port=None, at=None):
        """The first words of the line. Returns (websocket, the hub's answer)."""
        fp = self.code["fp"]
        ws = await session.ws_connect(f"https://{at or f'127.0.0.1:{port}'}/ws", ssl=aiohttp.Fingerprint(unb64(fp)), max_msg_size=1 << 26)
        nonce = (await ws.receive_json())["hello"]["nonce"]
        if self.id:
            await ws.send_json({"login": {"phone": self.id, "code": code(self.key, "login", nonce, fp)}})
        else:
            k = b64(self.key)
            await ws.send_json({"pair": {"name": self.name, "key": k, "code": code(unb64(self.code["s"]), "pair", nonce, fp, self.name, k)}})
        got = await ws.receive_json()
        self.id = got.get("in", self.id)
        return ws, got


class Line:
    """Questions and answers over the connection."""

    def __init__(self, ws):
        self.ws, self.n, self.state = ws, 0, {}

    async def ask(self, do, seconds=8.0, **more):
        self.n += 1
        await self.ws.send_json({"id": self.n, "do": do, **more})
        async with asyncio.timeout(seconds):
            while True:
                m = await self.ws.receive()
                if m.type is not aiohttp.WSMsgType.TEXT:
                    raise ConnectionError("the line broke")
                m = json.loads(m.data)
                self.state.update(m.get("all") or ({m["set"]: m["v"]} if "set" in m else {}))
                if m.get("id") == self.n:
                    return m


async def times(line, n=30, pause=0.1):
    ms = []
    for _ in range(n):
        t = time.perf_counter()
        await line.ask("ping")
        ms.append((time.perf_counter() - t) * 1e3)
        await asyncio.sleep(pause)
    return f"{statistics.median(ms):.1f} ms usually, {max(ms):.1f} ms at worst"


async def watch(p, at, session, minutes):
    """Asks once a second, and says when nobody answers."""
    end, gone, line, slow = time.monotonic() + minutes * 60, [], None, 0
    lost = None
    while time.monotonic() < end:
        try:
            if line is None:
                async with asyncio.timeout(3):
                    line = Line((await p.connect(session, at=at))[0])
            t = time.perf_counter()
            await line.ask("ping", 2.0)
            slow += time.perf_counter() - t > 0.25
            if lost is not None:
                gone.append(time.monotonic() - lost)
                print(f"{time.strftime('%H:%M:%S')} back after {gone[-1]:.1f} s", flush=True)
                lost = None
        except (OSError, ConnectionError, TimeoutError, aiohttp.ClientError, TypeError):
            if lost is None:
                lost = time.monotonic()
                print(f"{time.strftime('%H:%M:%S')} no answer", flush=True)
            line = None
        await asyncio.sleep(1.0)
    print(f"In {minutes:g} minutes: {len(gone) + (lost is not None)} times gone" + (f", longest {max(gone):.1f} s" if gone else "") + f"; {slow} answers later than 0.25 s")


async def go(a):
    kept = read(a.keep)
    p = Phone(a.code)
    if a.code:
        at = None
    elif kept:
        p.code, p.key, p.id, at = {"fp": kept["fp"]}, unb64(kept["key"]), kept["id"], kept["at"]
    else:
        raise SystemExit("Give the code that the hub shows, in quotes")
    async with aiohttp.ClientSession() as s:
        ws = None
        for x in [at] if at else p.code["at"].split(","):
            try:
                ws, got = await p.connect(s, at=x)
                at = x
                break
            except (OSError, aiohttp.ClientError) as e:
                print(f"{x}: {type(e).__name__}: {e}")
        if ws is None:
            raise SystemExit("The robot can't be reached")
        if "out" in got:
            raise SystemExit(got["out"])
        write(a.keep, {"fp": p.code["fp"], "key": b64(p.key), "id": p.id, "at": at}, mode=0o600)
        line = Line(ws)
        print(f"Paired with {at}. To the robot and back: {await times(line)}", flush=True)
        if a.helper:
            m = await line.ask("helper", 30, code=a.helper)
            print("Helper linked" if m["ok"] else f"Helper: {m['why']}", flush=True)
        if line.state.get("helper"):
            t = (await line.ask("helper", 90, test=True)).get("test", {})
            print(f"Robot to helper and back: {t['small_ms']} ms usually, {t['worst_ms']} ms at worst. One picture, 4 MB: {t['picture_s']} s" if t.get("ok") else f"Helper: {t.get('why')}", flush=True)
            if not t.get("ok"):
                raise SystemExit(1)
        elif a.helper:
            raise SystemExit(1)
        await ws.close()
        if a.watch:
            await watch(p, at, s, a.watch)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("code", nargs="?")
    ap.add_argument("--helper")
    ap.add_argument("--watch", type=float, default=0, metavar="MINUTES")
    ap.add_argument("--keep", type=Path, default=Path.home() / ".config/home-robotics/phone.json", help="this phone's own key")
    asyncio.run(go(ap.parse_args()))


if __name__ == "__main__":
    main()
