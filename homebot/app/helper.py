"""The hub's side of the helper, the computer in the home that does the heavy thinking (robot/compute): linked by a code from the app, found again when its address
changes, and looked after every few seconds so that the app can say whether it is there."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from .files import read, write
from .network import find

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "robot") not in sys.path:
    sys.path.insert(0, str(REPO / "robot"))
from compute import link  # noqa: E402

LOOK_S = 15.0  # s between looks


class Helper:
    def __init__(self, folder: Path, tell):
        """tell: called with the section for the phones whenever it changes."""
        self.file, self.key, self.tell = folder / "helper.json", folder / "keys" / "helper.key", tell
        self.is_, self.said, self.looked = read(self.file), None, asyncio.Event()

    def section(self):
        return None if self.is_ is None else {"name": self.is_["name"], "at": self.is_["at"], **(self.said or {"state": "looking"})}

    def env(self) -> dict:
        """For a chore's program. robot/compute/farm.py does the rest, and carries on alone whenever the helper is gone."""
        return {} if self.is_ is None else {"HOMEBOT_HELPER": self.is_["at"], "HOMEBOT_HELPER_KEY": str(self.key)}

    async def add(self, code: str, name: str):
        self.is_ = await asyncio.to_thread(link.join, code, self.key, name)
        write(self.file, self.is_)
        for _ in range(4):  # it starts its work only now
            if "ms" in await self.look():
                break
            await asyncio.sleep(1.0)

    def forget(self):
        self.is_ = self.said = None
        for f in (self.file, self.key):
            f.unlink(missing_ok=True)
        self.tell(None)

    async def look(self, test=False) -> dict:
        """Is it there? If not at its old address, then perhaps at another."""
        was = self.is_
        if was is None:
            return {}
        try:
            got = await asyncio.to_thread(link.reach, was["at"], self.key.read_bytes(), test)
        except PermissionError:
            got = {"ok": False, "why": "It has another key now: link it again"}
        except OSError:
            got = None
            try:
                new = next((h for h in await find(link.SERVICE, 2.0) if h.get("id") == was["id"]), None)
            except (ImportError, OSError):
                new = None
            if new and was["at"] not in new["at"] and self.is_ is was:
                self.is_ = {**was, "at": new["at"][0]}
                write(self.file, self.is_)
                return await self.look(test)
        if self.is_ is not was:
            return {}
        self.said = {"state": "away"} if got is None else {"state": "ready" if got["ok"] else "refused", **({"why": got["why"]} if "why" in got else {})}
        self.tell(self.section())
        return got or {"ok": False, "why": "The helper can't be reached. Is it switched on, and its program running?"}

    async def watch(self):
        while True:
            if self.is_ is not None:
                try:
                    await self.look()
                except Exception as e:  # never the hub's end
                    print(f"helper: {type(e).__name__}: {e}", flush=True)
            await asyncio.sleep(LOOK_S)

