"""The hub: one program on the robot that the phones talk to. It starts chores, passes on Pause and Resume, and keeps the map, the path and the alerts.

A chore is a program of its own (homebot.run). If the hub crashes, the chore goes on, and the hub picks it up again when it is back. If the chore
crashes, the phones are told. Nothing that keeps anyone safe runs here: that is the ESP32s' work (docs/safety.md).

Phones connect to /ws and speak JSON. The hub first sends everything, {"n": 7, "all": {section: value}}, then only changes, {"n": 8, "set": section,
"v": value} or {"n": 9, "add": "path", "v": [points]}; a phone that misses a number asks again. Commands are {"id": 3, "do": "pause", ...} and each
gets {"id": 3, "ok": true} or {"id": 3, "ok": false, "why": "..."}. What starts motion carries `at`, the hub's own time when the button was
pressed, and is refused once it is older than FRESH_S.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

from aiohttp import WSMsgType, web

from ..home_objects import ANSWERS, Home
from .files import read, write
from .helper import Helper
from .maps import Grid
from .push import Push
from .rooms import Rooms
from .vacuum import Trouble, Vacuum
from .zones import Zones

REPO = Path(__file__).resolve().parents[2]
CHORES = Path(__file__).with_name("chores.json")
FRESH_S = 3.0  # s: an order to move that is older than this is dropped
FULL_WH = 1280.0  # Wh of the battery in BUYING_GUIDE.md
CHARGE_W = 200.0
BUSY = ("starting", "working", "pausing", "paused", "resuming", "aborting", "putting down", "going home")
PICTURES = 8  # a second, at most
STEER_S = 0.6  # s: older words from a driving phone don't count
MOVES = ("start", "resume", "dock")  # what starts motion
OPEN = ("pause", "abort", "photo", "read")  # what a phone may do that isn't paired, on the plain page with a simulated robot


class Refused(Exception):
    """str(): what the phone shows."""


class Hub:
    def __init__(self, folder, robot="tall_onepost", seed=0, page=None, clock=time.monotonic, command=None, real_motors=False, pretend=False, pairing=None):
        self.folder, self.robot, self.seed, self.clock = Path(folder).resolve(), robot, seed, clock
        self.page = Path(page) if page else REPO / "app" / "build" / "web"
        self.command = command or (self._pretend if pretend else self._command)  # (chore, seed, run folder) -> what to run
        self.real_motors, self.pairing = real_motors, pairing  # pairing.Pairing, for the encrypted line
        self.helper = Helper(self.folder, lambda v: self.put("helper", v)) if pairing is not None else None
        self.vacuum = Vacuum(self.folder, lambda v: self.put("vacuum", v), lambda level, text: self.alert(level, text, key="vacuum"))
        self.push = Push(self.folder, lambda: pairing.phones if pairing else ())
        self.where = []  # addresses for the codes that let a phone in
        self.chores = {c["id"]: c for c in json.loads(CHORES.read_text())}
        if pretend:
            self.chores = {"pretend": {"id": "pretend", "title": "Clear a made-up floor", "icon": "floor", "task": "pretend", "minutes": 3, "wh": 5}}
        self.n, self.state, self.phones = 0, {}, {}
        self.watch, self.slot, self.drawn = {}, {}, asyncio.Event()  # connection -> the camera it watches; its next picture, as bytes
        self.pictures = collections.deque(maxlen=60)  # when, where and by which camera the last ones were taken, for whoever gets a place touched in one (cameras.line_of)
        self.driver = (None, -1e9)  # the connection that drives by hand, and since when it was last heard
        self.who = {}  # connection -> id of the paired phone, "here" or None
        self.proc = self.line = self.pid = None
        self.run = read(self.folder / "running.json")  # the chore that was going on when the hub stopped
        self.waiting = {}  # id of a command passed on -> future
        self._id = 0
        self._left = None  # since when the chore's line has been gone
        kept = read(self.folder / "hub.json", {})
        self.wh = float(kept.get("wh", 0.82 * FULL_WH))
        self.home = Path(kept["home"]) if kept.get("home") else None
        self._things_at = None
        self.put("hub", {"simulated": not real_motors, "stop": "The buttons here are not an emergency stop. Use the button on the robot."})
        self.put("robot", {"state": "docked", "at": None, "held": {}, "battery": self._percent(), "charging": True, "chore": None, "step": None})
        self.put("chores", [{k: c.get(k) for k in ("id", "title", "icon", "minutes", "wh", "by")} for c in self.chores.values()])
        self.put("alerts", read(self.folder / "alerts.json", []))
        self.put("path", kept.get("path") or {"points": [], "icons": []})
        self.put("map", None)
        self.put("things", [])
        self.put("dock", None)
        self.show_phones()
        self.put("helper", self.helper.section() if self.helper else None)
        self.put("vacuum", self.vacuum.section())
        self.put("rooms", None)
        self.put("zones", [])
        self.rooms = self.zones = None
        self.read_home()

    # ------------------------------------------------------------------ what the phones see
    def put(self, section, value):
        if section in self.state and self.state[section] == value:
            return
        self.state[section] = value
        self._tell({"set": section, "v": value})

    def _tell(self, msg):
        self.n += 1
        msg = json.dumps({"n": self.n, "now": round(self.clock(), 2), **msg})
        for out in self.phones.values():
            if out.qsize() < 500:
                out.put_nowait(msg)
            else:  # a phone that has gone quiet: it gets everything again when it is back
                while not out.empty():
                    out.get_nowait()
                out.put_nowait(self.everything())

    def everything(self) -> str:
        return json.dumps({"n": self.n, "now": round(self.clock(), 2), "all": self.state})

    def set_robot(self, **k):
        self.put("robot", {**self.state["robot"], **k})

    def _percent(self):
        return round(100 * max(0.0, min(1.0, self.wh / FULL_WH)))

    def read_home(self):
        """The map and the things, from the home's folder."""
        if self.home is None:
            return
        g = read(self.home / "map.json")
        if g is not None and (g != self.state["map"] or self.rooms is None):
            self.rooms, self.zones = Rooms.open(self.home), Zones.open(self.home)
            self.rooms.fit(Grid.of(g))
            self.put("map", g)
            self.show_edits()
        self.put("dock", (read(self.home / "dock.json") or {}).get("at"))  # where the base stands on it: x, y, yaw
        if not (self.home / "objects.json").exists():
            return
        home = Home.open(self.home)
        waiting = {t.id: fs for t, fs in home.to_review()}
        out = []
        for t in sorted(home, key=lambda t: t.id):
            out.append({"id": t.id, "name": t.name, "pos": t.pos, "size": t.size, "yaw": t.yaw, "photo": bool(t.picture), "seen": round(t.last_seen), "answer": t.answer,
                        "flags": [{"chore": f.chore, "why": f.reason} for f in waiting.get(t.id, [])]})
        self.put("things", out)

    def show_edits(self):
        self.put("rooms", {**self.rooms.packed(), "undo": bool(self.rooms.back)})
        self.put("zones", [dict(z) for z in self.zones.list])
        self.put("check", read(self.home / "check.json"))

    def alert(self, level, text, at=None, key=None):
        """level: "alarm", "needs you" or "note"."""
        old = [a for a in self.state["alerts"] if key is None or a.get("key") != key or a.get("over")]
        new = {"id": secrets.token_hex(4), "level": level, "text": text, "at": at, "time": round(time.time()), "key": key, "over": False, "read": False}
        self.put("alerts", [new, *old][:100])
        write(self.folder / "alerts.json", self.state["alerts"])
        self.push.send(level, text, key or new["id"])

    def keep(self):
        write(self.folder / "hub.json", {"wh": round(self.wh, 1), "home": str(self.home) if self.home else None, "path": self.state["path"]})

    # ------------------------------------------------------------------ what the phones ask
    async def do(self, msg: dict, phone="here") -> dict:
        """phone: the id of a paired one, "here" for a browser on the robot's own computer, None for anybody in the home network."""
        what = msg.get("do")
        try:
            if phone is None and what not in OPEN:
                raise Refused("This page can only watch, pause and abort. For the rest, pair this phone: that needs the app")
            f = getattr(self, f"do_{what}", None) if isinstance(what, str) else None
            if f is None:
                raise Refused(f"The robot doesn't know {what!r}")
            if what in MOVES:
                at = msg.get("at")
                if not isinstance(at, (int, float)) or not -1.0 < self.clock() - at < FRESH_S:
                    raise Refused("That took too long to reach the robot. Press again")
            return {"ok": True, **(await f({**msg, "from": phone}) or {})}
        except (Refused, Trouble) as why:
            return {"ok": False, "why": str(why)}
        except (KeyError, ValueError, TypeError) as e:
            return {"ok": False, "why": f"The robot didn't understand that ({type(e).__name__})"}

    async def do_start(self, msg):
        c = self.chores.get(msg.get("chore"))
        if c is None:
            raise Refused("The robot doesn't know this chore")
        if self.state["robot"]["state"] not in ("docked", "standing", "crashed"):
            raise Refused("It is still busy")
        if self.line is not None and self.run is not None:  # the last chore's program stands by
            await self.pass_on({"do": "quit"})
            for _ in range(100):
                if self.run is None:
                    break
                await asyncio.sleep(0.1)
            else:
                raise Refused("The last chore's program doesn't end")
        if self.state.get("check"):
            raise Refused(f"{self.state['check']['why']}. Look at the map, and then press \"The map is right\"")
        need = c.get("wh", 50) * 1.2 + 63
        if self.wh < need:
            raise Refused(f"The battery is too low for this: {self._percent()}%, and it takes about {100 * need / FULL_WH:.0f}%")
        await self.start(c)

    async def do_pause(self, msg):
        if self.state["robot"]["state"] not in BUSY:
            return  # a late Pause does no harm
        if self.line is None:
            self.pause_early = True
            return
        await self.pass_on({"do": "pause"})

    async def do_resume(self, msg):
        self.pause_early = False
        if self.line is not None:
            await self.pass_on({"do": "resume"})

    async def do_abort(self, msg):
        r = self.state["robot"]["state"]
        if r not in BUSY or r in ("putting down", "aborting"):
            return
        if r == "going home":
            raise Refused("It is on its way to the dock with empty hands. Press Pause to stop it")
        if self.line is None:
            raise Refused("The chore is still starting. Press again in a moment")
        await self.pass_on({"do": "abort"})

    async def do_wake(self, msg):
        """The robot's program without any chore, to look through its cameras and drive it by hand. A real robot has it running all the time."""
        if self.state["robot"]["state"] not in ("docked", "standing", "crashed") or self.line is not None:
            return
        c = next(c for c in self.chores.values() if "task" in c)
        await self.start({**c, "home": c.get("home", c["task"]), "id": "by hand", "args": []}, stand_by=True)

    def steer(self, msg, ws, phone):
        """One word from a phone that drives by hand. They come ten times a second while a button is held, and the robot stops when they don't (drive.py)."""
        ahead, turn, now = float(msg.get("ahead", 0)), float(msg.get("turn", 0)), self.clock()
        if phone is None:
            raise Refused("Only a paired phone can drive the robot")
        who, heard = self.driver
        mine = who is ws or who is None or now - heard > 1.0
        if ahead or turn:
            if not isinstance(msg.get("at"), (int, float)) or not -1.0 < now - msg["at"] < STEER_S:
                raise Refused("The connection is too slow to drive")  # held up on the way
            if not mine:
                raise Refused("Another phone is driving")
            if self.line is None or not self.state["robot"].get("can_drive"):
                raise Refused("It can't be driven now. Let it finish its way first" if self.state["robot"]["state"] == "paused" else "Pause the chore first" if self.state["robot"]["state"] in BUSY else "The robot isn't switched on for driving")
            self.driver = ws, now
        elif not mine or self.line is None:
            return
        self.line.write(json.dumps({"do": "drive", "ahead": ahead, "turn": turn}).encode() + b"\n")

    async def see(self):
        """Fetches pictures for the phones that watch: one at a time, and no faster than the quickest of them takes them."""
        k = 0
        while True:
            cams = sorted(set(self.watch.values()))
            if not cams or self.line is None:
                await asyncio.sleep(0.1)
                continue
            began, k = self.clock(), k + 1
            self.drawn.clear()
            self.line.write(json.dumps({"do": "picture", "cam": cams[k % len(cams)]}).encode() + b"\n")
            with contextlib.suppress(asyncio.TimeoutError, TimeoutError):
                await asyncio.wait_for(self.drawn.wait(), 1.5)
            while self.watch and len(self.slot) >= len(self.watch) and self.clock() - began < 2.0:
                await asyncio.sleep(0.01)
            await asyncio.sleep(max(0.01, 1 / PICTURES - (self.clock() - began)))

    async def do_dock(self, msg):
        if self.state["robot"]["state"] == "docked":
            return
        if self.line is None:
            raise Refused("It can't drive to the dock by itself now. Look at the robot first")
        await self.pass_on({"do": "dock"})
        if self.state["robot"]["state"] in ("working", "paused", "pausing", "resuming"):
            return {"note": "It finishes what is in its hand and then goes home"}

    async def do_answer(self, msg):
        if msg["answer"] not in ANSWERS or self.home is None:
            raise Refused("The robot doesn't know this answer")
        Home.open(self.home).answer(msg["thing"], msg["answer"])
        self.read_home()

    async def do_rename(self, msg):
        Home.open(self.home).rename(msg["thing"], str(msg["name"]))
        self.read_home()

    async def do_room(self, msg):
        """edit: rename, merge, split, give or undo (rooms.py)."""
        if self.rooms is None:
            raise Refused("There is no map yet")
        r, what = self.rooms, msg["edit"]
        out = {"rename": lambda: r.rename(msg["room"], msg["name"]), "merge": lambda: r.merge(*msg["rooms"]), "split": lambda: r.split(msg["room"], msg["line"]),
               "give": lambda: r.give(msg["room"], msg["outline"]), "undo": r.undo}[what]
        try:
            new = out()
        except ValueError as e:
            raise Refused(str(e)) from None
        self.show_edits()
        return {"room": new}

    async def do_zone(self, msg):
        """edit: add, change or remove (zones.py)."""
        if self.zones is None:
            raise Refused("There is no map yet")
        z, what = self.zones, msg["edit"]
        out = {"add": lambda: z.add(msg["shape"], msg["kind"], msg.get("name")), "change": lambda: z.change(msg["zone"], msg.get("shape"), msg.get("kind"), msg.get("name")),
               "remove": lambda: z.remove(msg["zone"]), "checked": lambda: (self.home / "check.json").unlink(missing_ok=True)}[what]
        try:
            new = out()
        except ValueError as e:
            raise Refused(str(e)) from None
        self.show_edits()
        return {"zone": new["id"] if new else None}

    async def do_vacuum(self, msg):
        """press: a button of the round that goes on. Or edit: link, choose, set or forget (vacuum.py)."""
        v, what = self.vacuum, msg.get("edit")
        if "press" in msg:
            v.press(msg["press"])
        elif what == "link":
            return {"found": [{k: f[k] for k in ("entity", "name", "rooms")} for f in await v.link(msg["url"], msg["token"])]}
        elif what == "choose":
            await v.choose(msg["entity"])
        elif what == "set":
            v.set(msg.get("by_itself"), msg.get("quiet"))
        elif what == "forget":
            v.forget()
        else:
            raise ValueError(what)

    def start_vacuum(self, left):
        """The floor chore is out of the way and asks for it. left: [[name, x, y]] of what it had to leave on the floor."""
        where = {q["id"] for _, x, y in left if (q := self.rooms.at(x, y))} if self.rooms else set()
        clear = [q for i, q in self.rooms.list.items() if i not in where and (self.rooms.of == i).any()] if self.rooms else []
        names = [q["name"] for q in clear if q.get("named")]
        whole = not left

        def over(came):
            if self.line is not None and self.run is not None:
                self.line.write(json.dumps({"do": "vacuum over", "came": came}).encode() + b"\n")
            self.alert("needs you" if came["result"] == "stuck" else "note", came["words"], key="vacuum")

        self.vacuum.begin(over, clear=whole, left=[n for n, *_ in left], rooms=names if len(names) == len(clear) else [], everywhere=whole)

    async def do_photo(self, msg):
        t = Home.open(self.home)[msg["thing"]]
        if not t.picture:
            raise Refused("There is no photo of it")
        return {"jpeg": base64.b64encode((self.home / t.picture).read_bytes()).decode()}

    async def do_push(self, msg):
        """A paired phone asks how it can be reached while the app is shut, and tells its address once it has one (push.py)."""
        if "token" in msg and self.push.google:
            self.push.add(msg["from"], msg["token"])
        return {"app": self.push.app if self.push.google else None}

    async def do_read(self, msg):
        self.push.read([a["key"] or a["id"] for a in self.state["alerts"] if not a["read"]])
        self.put("alerts", [{**a, "read": True} for a in self.state["alerts"]])
        write(self.folder / "alerts.json", self.state["alerts"])

    async def pass_on(self, msg, seconds=3.0):
        """To the chore, and wait for its answer."""
        self._id += 1
        msg = {**msg, "id": self._id}
        self.waiting[self._id] = f = asyncio.get_running_loop().create_future()
        try:
            self.line.write(json.dumps(msg).encode() + b"\n")
            ack = await asyncio.wait_for(f, seconds)
        except (asyncio.TimeoutError, OSError):
            raise Refused("The chore's program doesn't answer. Use the button on the robot") from None
        finally:
            self.waiting.pop(msg["id"], None)
        if not ack["ok"]:
            raise Refused(ack["why"][:1].upper() + ack["why"][1:])
        return ack

    # ------------------------------------------------------------------ the chore's program
    def _command(self, chore, seed, out):
        if "script" in chore:  # one of the older chores, see scripts.py
            return [sys.executable, "-m", "homebot.app.scripts", chore["script"], "--seed", str(seed), "--out", str(out)]
        return [sys.executable, "-m", "homebot.run", chore["task"], "--robot", self.robot, "--seeds", str(seed), "--out", str(out), *chore.get("args", [])]

    def _pretend(self, chore, seed, out):
        return [sys.executable, "-m", "homebot.app.pretend"]

    @property
    def socket(self):
        return self.folder / "chore.sock"

    async def start(self, chore, stand_by=False):
        id = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        out = self.folder / "runs" / id
        out.mkdir(parents=True)
        self.home = self.folder / "homes" / (f"{chore.get('home') or chore.get('task') or chore['script']}-{self.seed}" if not self.real_motors else "home")
        self.home.mkdir(parents=True, exist_ok=True)
        self.run = {"run": id, "chore": chore["id"], "out": str(out), "home": str(self.home), "started": time.time()}
        self.pause_early = False
        env = {**os.environ, "HOMEBOT_LINK": json.dumps({"socket": str(self.socket), "home": str(self.home), "wh": self.wh, "run": id, "stand by": stand_by}), "PYTHONUNBUFFERED": "1"}
        env.setdefault("HOMEBOT_VIDEO", "0")
        env.setdefault("HOMEBOT_REAR_CAM", "1")  # the robot that is planned has one (docs/safety.md); simulated chores elsewhere leave it out
        env.update(self.helper.env() if self.helper else {})
        log = open(out / "log.txt", "wb")
        # a session of its own, and not asyncio's subprocess, which ends its children with itself: the chore outlives the hub
        self.proc = subprocess.Popen(self.command(chore, self.seed, out), env=env, cwd=REPO, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        log.close()
        self.run["pid"] = self.pid = self.proc.pid
        write(self.folder / "running.json", self.run)
        self.put("path", {"points": [], "icons": [], "since": round(time.time())})
        self.set_robot(state="starting", chore=chore["id"], step=None, held={}, charging=False, why=None)
        self.keep()

    async def chore_calls(self, reader, writer):
        """A chore's program has connected to the socket."""
        try:
            hello = json.loads(await reader.readline())["hello"]
            if not self.run or hello.get("run") != self.run["run"]:
                return
            self.line, self.pid, self._left = writer, hello["pid"], None
            if self.state["robot"]["state"] not in BUSY:  # the hub was away
                self.set_robot(state="working", chore=self.run["chore"], charging=False)
                self.home = Path(self.run["home"])
                self.read_home()
            if getattr(self, "pause_early", False):
                writer.write(json.dumps({"do": "pause", "id": 0}).encode() + b"\n")
            while line := await reader.readline():
                try:
                    self.heard(json.loads(line))
                except (KeyError, ValueError, TypeError) as e:
                    print(f"hub: from the chore: {e!r}", file=sys.stderr)
        except (OSError, ValueError, KeyError):
            pass
        finally:
            if self.line is writer:
                self.line, self._left = None, self.clock()
            writer.close()

    def heard(self, msg):
        if "picture" in msg:
            p = msg["picture"]
            self.pictures.append(p)
            b = json.dumps(p).encode() + b"\n" + base64.b64decode(msg["jpeg"])
            for ws, cam in self.watch.items():
                if cam == p["cam"]:
                    if ws not in self.slot:
                        self.phones[ws].put_nowait(None)
                    self.slot[ws] = b  # a slow phone gets the newest, not all
            self.drawn.set()
        elif "robot" in msg:
            r = msg["robot"]
            self.wh = r["wh"]
            self.set_robot(**{k: r[k] for k in ("at", "state", "step", "held", "why", "views", "driving", "blocked", "can_drive", "cameras")}, battery=self._percent(), charging=r["state"] == "docked", stands_by=True)
        elif "path" in msg:
            p = self.state["path"]
            p["points"].append([*msg["path"], self.run["chore"]])
            self._tell({"add": "path", "v": [p["points"][-1]]})
        elif "ack" in msg:
            f = self.waiting.get(msg["ack"])
            if f and not f.done():
                f.set_result(msg)
        elif msg.get("event") == "hands":
            p = self.state["path"]
            self.put("path", {**p, "icons": [*p["icons"], {"chore": self.run["chore"], "at": msg["at"], "started": self.run["started"]}]})
        elif msg.get("home"):
            self.read_home()
        elif "vacuum" in msg:
            self.start_vacuum(msg["vacuum"]["left"])
        elif "alert" in msg:
            self.alert(**msg["alert"])
        elif "done" in msg:
            self.over(msg["done"])
        elif "bye" in msg:
            self.ended()

    def over(self, result):
        """The chore's program has ended, or is about to."""
        if self.run is None or self.run.get("over"):
            return
        self.vacuum.stop()
        chore = self.chores.get(self.run["chore"], {"title": self.run["chore"]})
        ok = result.get("success")
        how = "done" if ok else "crashed" if result.get("crashed") else "aborted" if result.get("ended") else "partly"
        text = f"{chore['title']}: " + {"done": "finished", "crashed": "stopped, its program crashed", "aborted": "", "partly": "finished, but not everything worked"}[how]
        r = self.state["robot"]
        if how != "aborted":  # the chore itself has said what lies where
            self.alert("note" if ok else "needs you", text, at=r["at"])
        icons = [{**i, "result": how, "minutes": round((time.time() - self.run["started"]) / 60)}
                 if i.get("started") == self.run["started"] else i for i in self.state["path"]["icons"]]
        self.put("path", {**self.state["path"], "icons": icons})
        self.run["over"] = True
        write(self.folder / "running.json", self.run)
        if how == "crashed":
            self.ended("crashed")
        self.keep()

    def ended(self, state=None):
        """The chore's program is gone: after it stood by or got home, or because it crashed."""
        r = self.state["robot"]
        self.run = self.pid = None
        (self.folder / "running.json").unlink(missing_ok=True)
        state = state or ("docked" if r["state"] == "docked" else "standing")
        self.set_robot(state=state, chore=None, step=None, held=r["held"] if state == "crashed" else {}, charging=state == "docked", stands_by=False, driving=False, blocked=None, can_drive=False, cameras={})
        self.keep()

    def _alive(self):
        if self.proc is not None and self.proc.pid == self.pid:
            return self.proc.poll() is None
        try:
            os.kill(self.pid, 0)
            stat = Path(f"/proc/{self.pid}/stat")  # one that has ended and that nobody has asked after is still listed, as Z
            return not stat.exists() or stat.read_text().rsplit(")", 1)[-1].split()[0] != "Z"
        except (OSError, TypeError):
            return False

    async def look_after(self):
        """Once a second: the battery, a chore whose program has died, changes that others made to the home."""
        if self.run and self.pid is None:
            self.pid = self.run.get("pid")
            if self._alive():
                self.set_robot(state="starting", chore=self.run["chore"], charging=False)
        k = 0
        while True:
            await asyncio.sleep(1.0)
            k += 1
            if self.run and self.line is None and not self._alive():
                self.ended("crashed" if self.state["robot"]["held"] else None) if self.run.get("over") else self.over({"crashed": True})
            if self.state["robot"]["charging"]:
                self.wh = min(FULL_WH, self.wh + CHARGE_W / 3600)
                self.set_robot(battery=self._percent())
            if k % 30 == 0:
                self.keep()

    # ------------------------------------------------------------------ the network
    def own(self, request) -> bool:
        """Another website open in the same browser can't act in the person's place, nor can one that gives its own name this address."""
        import ipaddress

        host = (request.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            if not (host == "localhost" or host.endswith((".local", ".lan", ".home.arpa")) or "." not in host):
                return False
        origin = request.headers.get("Origin")
        return origin is None or origin.split("://", 1)[-1] == request.headers.get("Host")

    async def enter(self, ws):
        """The encrypted line: who is it? Nothing is told before that. Returns the phone's id, or None."""
        nonce = secrets.token_hex(16)
        await ws.send_str(json.dumps({"hello": {"id": self.pairing.id, "nonce": nonce}}))
        try:
            m = await ws.receive(timeout=10.0)
            msg = json.loads(m.data) if m.type == WSMsgType.TEXT else {}
            id = self.pairing.enter(nonce, msg)
        except (asyncio.TimeoutError, ValueError, AttributeError, TypeError, KeyError):
            return None
        except PermissionError as why:
            await asyncio.sleep(0.5)
            await ws.send_str(json.dumps({"out": str(why)}))
            return None
        await ws.send_str(json.dumps({"in": id}))
        if "pair" in msg:
            self.show_phones()
            self.alert("note", f"{self.pairing.phones[id]['name']} can steer the robot now")
        return id

    def show_phones(self):
        self.put("phones", self.pairing.listed() if self.pairing else [])

    async def do_let_in(self, msg):
        """A code for one more phone, for the asking phone to show."""
        if self.pairing is None:
            raise Refused("This only works on the encrypted line")
        return {"code": self.pairing.let_in(self.where)}

    async def do_remove_phone(self, msg):
        self.pairing.remove(msg["phone"])
        for ws in [w for w, p in self.who.items() if p == msg["phone"]]:
            await ws.close()
        self.show_phones()

    async def do_helper(self, msg):
        """Link a helper, forget it, or time the line to it."""
        if self.helper is None:
            raise Refused("This only works on the encrypted line")
        if "code" in msg:
            try:
                await self.helper.add(str(msg["code"]), self.pairing.name)
            except (ValueError, PermissionError, OSError) as e:
                raise Refused(str(e)) from e
        elif msg.get("forget"):
            self.helper.forget()
        elif msg.get("test"):
            return {"test": await self.helper.look(test=True)}

    async def ws(self, request):
        secure = request.secure
        if not secure and not self.own(request):
            raise web.HTTPForbidden()
        if not secure and self.real_motors:
            raise web.HTTPForbidden(text="With real motors only paired phones get in")
        ws = web.WebSocketResponse(heartbeat=5.0, max_msg_size=1 << 20)
        await ws.prepare(request)
        phone = await self.enter(ws) if secure else "here" if request.remote in ("127.0.0.1", "::1") else None
        if secure and phone is None:
            await ws.close()
            return ws
        self.who[ws] = phone
        out = self.phones[ws] = asyncio.Queue()
        out.put_nowait(self.everything())

        async def send():
            while True:
                if (msg := await out.get()) is not None:
                    await ws.send_str(msg)
                elif b := self.slot.pop(ws, None):
                    await ws.send_bytes(b)

        sender, busy = asyncio.create_task(send()), set()

        async def answer(msg):
            out.put_nowait(json.dumps({"id": msg.get("id"), **(await self.do(msg, phone))}))

        try:
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    break
                try:
                    msg = json.loads(m.data)
                    assert isinstance(msg, dict)
                except (ValueError, AssertionError):
                    continue
                if msg.get("do") == "everything":
                    out.put_nowait(self.everything())
                elif msg.get("do") == "ping":
                    out.put_nowait(json.dumps({"id": msg.get("id"), "ok": True, "now": round(self.clock(), 2)}))
                elif msg.get("do") in ("drive", "watch"):
                    try:
                        if msg["do"] == "drive":
                            self.steer(msg, ws, phone)
                            continue
                        if phone is None:
                            raise Refused("Only a paired phone can look through the cameras")
                        self.watch.pop(ws, None)
                        if msg.get("cam"):
                            self.watch[ws] = str(msg["cam"])
                        out.put_nowait(json.dumps({"id": msg.get("id"), "ok": True}))
                    except (Refused, ValueError, TypeError) as e:
                        out.put_nowait(json.dumps({"id": msg.get("id"), "ok": False, "why": str(e)}))
                else:
                    t = asyncio.create_task(answer(msg))  # not one after the other: a Pause mustn't wait for a photo
                    busy.add(t)
                    t.add_done_callback(busy.discard)
        finally:
            del self.phones[ws]
            for x in (self.who, self.watch, self.slot):
                x.pop(ws, None)
            sender.cancel()
        return ws

    async def files(self, request):
        """The app as a page. Not with real motors: it isn't encrypted, and anybody could open it."""
        if not self.own(request) or self.real_motors or request.secure:
            raise web.HTTPForbidden()
        name = request.match_info["name"] or "index.html"
        path = (self.page / name).resolve()
        if not self.page.is_dir():
            return web.Response(text="The hub runs, but the app's page isn't built yet: see app/README.md\n")
        if not path.is_relative_to(self.page.resolve()) or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache"})

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/ws", self.ws)
        app.router.add_get("/{name:.*}", self.files)

        async def life(app):
            self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.socket.unlink(missing_ok=True)
            server = await asyncio.start_unix_server(self.chore_calls, path=str(self.socket), limit=1 << 22)
            os.chmod(self.socket, 0o600)
            tasks = [asyncio.create_task(self.look_after()), asyncio.create_task(self.see())]
            if self.helper is not None:
                tasks.append(asyncio.create_task(self.helper.watch()))
            yield
            for t in tasks:
                t.cancel()
            server.close()
            if self.line:
                self.line.close()  # the chore looks for the next hub
            self.keep()
            await asyncio.gather(*tasks, return_exceptions=True)

        app.cleanup_ctx.append(life)
        return app
