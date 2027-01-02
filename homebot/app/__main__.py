"""The hub for the phone app, with a simulated robot.

    python -m homebot.app                 # http://127.0.0.1:8130, as a page on this computer only
    python -m homebot.app --pretend       # without the simulator: a dot drives round a made-up flat
    python -m homebot.app --lan           # also for phones in the same Wi-Fi: the app pairs by QR code and then may do everything, over an
                                          # encrypted line on port 8131. The plain page on port 8130 may watch, pause and abort
    python -m homebot.app pair            # a code for one more phone, for the hub that is running (or if every phone is lost)
    python -m homebot.app sticker         # the QR code for the robot itself
    python -m homebot.app wifi            # lets the app bring this computer into another Wi-Fi, over Bluetooth, within 10 minutes (wifi_setup.py)
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from aiohttp import web

from .hub import Hub
from .network import Announce, addresses
from .pairing import Pairing, show


async def by_bluetooth(pairing, a):
    """The way into the Wi-Fi for a robot without one."""
    from .wifi_setup import offer

    print("Scan this with the app and choose \"Set up its Wi-Fi\":", flush=True)
    show(pairing.sticker() if not pairing.phones else pairing.let_in())
    try:
        joined = await offer(pairing, lambda: [f"{h}:{a.port + 1}" for h in addresses()])
        print("It is in the Wi-Fi now." if joined else "Nobody came.", flush=True)
    except Exception as e:  # noqa: BLE001  (no Bluetooth, no dbus-fast: everything else works without)
        print(f"Can't be set up over Bluetooth: {e}", flush=True)


async def serve(hub, a):
    if hub.pairing is not None:
        from .wifi_setup import has_network

        if not has_network():
            await by_bluetooth(hub.pairing, a)
    runners = []
    runner = web.AppRunner(hub.app())
    await runner.setup()
    runners.append(runner)
    say = None
    if not hub.real_motors:
        await web.TCPSite(runner, "0.0.0.0" if a.lan else "127.0.0.1", a.port).start()
        for h in ["127.0.0.1", *(addresses() if a.lan else [])]:
            print(f"Page:  http://{h}:{a.port}/", flush=True)
    if hub.pairing is not None:
        await web.TCPSite(runner, "0.0.0.0", a.port + 1, ssl_context=hub.pairing.tls()).start()
        say = Announce("_homebot._tcp.local.", hub.pairing.name, a.port + 1, {"id": hub.pairing.id, "v": "1"})
        await say.start()
        hub.where = [f"{h}:{a.port + 1}" for h in addresses()]
        print(f"App:   port {a.port + 1}, robot {hub.pairing.id}", flush=True)
        if not hub.pairing.phones:
            print("Scan this with the app within 10 minutes:", flush=True)
            show(hub.pairing.sticker(hub.where))
    try:
        await asyncio.Event().wait()
    finally:
        if say:
            await say.stop()
        for r in runners:
            await r.cleanup()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=("run", "pair", "sticker", "wifi"), default="run")
    ap.add_argument("--lan", action="store_true")
    ap.add_argument("--port", type=int, default=8130, help="of the plain page; the app's own line has the next one")
    ap.add_argument("--folder", type=Path, default=Path.home() / ".local/share/homebot", help="maps, things, alerts, runs and keys")
    ap.add_argument("--name", default="Robot", help="what the app calls it")
    ap.add_argument("--seed", type=int, default=0, help="which simulated home")
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--page", help="the built app, if not app/build/web")
    ap.add_argument("--pretend", action="store_true")
    a = ap.parse_args()
    if a.what != "run":
        if a.what == "wifi":
            p = Pairing(a.folder, name=a.name)
            asyncio.run(by_bluetooth(p, a))
            return
        p, at = Pairing(a.folder, name=a.name), [f"{h}:{a.port + 1}" for h in addresses()]
        show(p.let_in(at) if a.what == "pair" else p.sticker(at))
        return
    hub = Hub(a.folder, a.robot, a.seed, a.page, pretend=a.pretend, pairing=Pairing(a.folder, name=a.name) if a.lan else None)
    try:
        asyncio.run(serve(hub, a))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
