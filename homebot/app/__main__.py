"""The hub for the phone app, with a simulated robot.

    python -m homebot.app                 # http://127.0.0.1:8130, this computer only
    python -m homebot.app --pretend       # without the simulator: a dot drives round a made-up flat. Needs only aiohttp, numpy and Pillow
    python -m homebot.app --lan           # also for phones in the same Wi-Fi. Anybody in it can then steer the simulated robot
"""

from __future__ import annotations

import argparse
import socket
from pathlib import Path

from aiohttp import web

from .hub import Hub


def addresses():
    """This computer's own addresses in the home network."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # sends nothing: only asks which way it would go
            return [s.getsockname()[0]]
        except OSError:
            return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lan", action="store_true")
    ap.add_argument("--port", type=int, default=8130)
    ap.add_argument("--folder", default=Path.home() / ".local/share/homebot", help="maps, things, alerts and runs")
    ap.add_argument("--seed", type=int, default=0, help="which simulated home")
    ap.add_argument("--robot", default="tall_onepost")
    ap.add_argument("--page", help="the built app, if not app/build/web")
    ap.add_argument("--pretend", action="store_true")
    a = ap.parse_args()
    hub = Hub(a.folder, a.robot, a.seed, a.page, pretend=a.pretend)
    for h in ["127.0.0.1", *(addresses() if a.lan else [])]:
        print(f"http://{h}:{a.port}/")
    web.run_app(hub.app(), host="0.0.0.0" if a.lan else "127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
