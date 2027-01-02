"""After the floor is clear: the robot vacuum. Either the person starts it and says when it is done, or Home Assistant does both (https://www.home-assistant.io).

    r = Round(vacuum, show, settings)                       # vacuum: HomeAssistant(...), or None to ask the person
    await r.run(clear=True, left=[], rooms=["Kitchen"], everywhere=False)
    # -> {"result": "done", "skipped" or "stuck", "words"}. The robot waits outside the room meanwhile, and then puts things back

`show` gets what the phones show: {"state", "words", "buttons": [[id, text]], "loud"}. The person's press comes in through `press`. Every step that waits for the
vacuum can also be ended by the person, because what real vacuums report varies.

A start is never repeated by itself, and the vacuum only starts without a question if the person has allowed that, the floor is clear, all it will drive over was
looked at, and it isn't quiet time.
"""

from __future__ import annotations

import asyncio
import json
import time

import aiohttp

from .files import read, write

BEGIN_S = 120.0  # s in which it has to begin
STUCK_S = 180.0  # s that it may stand still away from its dock
REST_S = 60.0  # s on the dock until it counts as finished
LOW = 30  # % of battery below which a visit to the dock is only for charging
REFILLED = 80  # % at which it drives on
REFILLED_S = 600.0  # s that it then has for that
NO_BATTERY_S = 900.0  # s on the dock until it counts as finished, if its battery isn't known
LONGEST_S = 5 * 3600.0
READY = 20  # % it needs to begin


class Trouble(Exception):
    """str(): for the person."""


class HomeAssistant:
    """One vacuum, through Home Assistant's REST interface. The token is a "long-lived access token" from the person's profile page there."""

    def __init__(self, url, token, entity, battery=None, areas=None, name=None, seconds=8.0):
        self.url, self.token, self.entity, self.battery, self.areas, self.name, self.seconds = url.rstrip("/"), token, entity, battery, areas or {}, name or entity, seconds

    async def _call(self, method, path, body=None):
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.seconds), headers={"Authorization": f"Bearer {self.token}"}) as s:
                async with s.request(method, self.url + path, json=body, allow_redirects=False) as r:
                    text = await r.text()
                    if r.status == 401:
                        raise Trouble("Home Assistant doesn't accept the token")
                    if r.status >= 300:
                        try:
                            text = json.loads(text)["message"]
                        except (ValueError, KeyError, TypeError):
                            text = text[:100]
                        raise Trouble(f"Home Assistant says: {text or r.status}")
                    return text
        except (aiohttp.ClientError, TimeoutError, ValueError) as e:
            raise Trouble("Home Assistant can't be reached") from e

    async def _ask(self, template):
        return json.loads(await self._call("POST", "/api/template", {"template": template}))

    async def find(self) -> list:
        """The vacuums it knows: [{"entity", "name", "battery", "rooms"}]."""
        return await self._ask("""{% set out = namespace(x=[]) %}{% for s in states.vacuum %}{% set d = device_id(s.entity_id) %}
            {% set b = (device_entities(d) if d else []) | select('is_state_attr', 'device_class', 'battery') | select('match', 'sensor[.]') | list %}
            {% set out.x = out.x + [{'entity': s.entity_id, 'name': s.name, 'battery': b[0] if b else none, 'rooms': ((state_attr(s.entity_id, 'supported_features') or 0) | int) // 16384 % 2 == 1}] %}
            {% endfor %}{{ out.x | tojson }}""")

    async def find_areas(self) -> dict:
        """{name in small letters: id} of the rooms that the person has made there."""
        return await self._ask("{% set out = namespace(x={}) %}{% for a in areas() %}{% set out.x = dict(out.x, **{area_name(a) | lower: a}) %}{% endfor %}{{ out.x | tojson }}")

    async def look(self) -> dict:
        s = json.loads(await self._call("GET", f"/api/states/{self.entity}"))
        level = s["attributes"].get("battery_level")
        if self.battery:
            try:
                level = float(json.loads(await self._call("GET", f"/api/states/{self.battery}"))["state"])
            except (ValueError, Trouble):
                level = None
        return {"state": s["state"], "battery": level}

    async def start(self, rooms=None):
        if rooms:
            await self._call("POST", "/api/services/vacuum/clean_area", {"entity_id": self.entity, "cleaning_area_id": [self.areas[r.lower()] for r in rooms]})
        else:
            await self._call("POST", "/api/services/vacuum/start", {"entity_id": self.entity})

    def knows(self, rooms) -> bool:
        return bool(rooms) and all(r.lower() in self.areas for r in rooms)


def quiet(hours, now=None) -> bool:
    """hours: (21, 8) means from 21:00 to 8:00."""
    if not hours:
        return False
    h = (now or time.localtime()).tm_hour
    a, b = hours
    return a <= h < b if a <= b else h >= a or h < b


def listed(names) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


class Round:
    """Once from a clear floor to a vacuumed one."""

    def __init__(self, vacuum, show, by_itself=False, hours=(21, 8), poll=5.0, fast=1.0, clock=time.monotonic):
        """fast: how many times as fast the limits above run, for tests."""
        self.v, self.show, self.by_itself, self.hours, self.poll, self.fast, self.clock = vacuum, show, by_itself, hours, poll / fast, fast, clock
        self.pressed = asyncio.Event()
        self.button, self.offered = None, []

    def press(self, button) -> bool:
        if button not in self.offered:
            return False
        self.button = button
        self.pressed.set()
        return True

    def _show(self, state, words, buttons=(), loud=False):
        self.offered = [b for b, _ in buttons]
        self.show({"state": state, "words": words, "buttons": [list(b) for b in buttons], "loud": loud})

    async def _wait(self, seconds=None):
        """A button, or None after so many seconds."""
        try:
            await asyncio.wait_for(self.pressed.wait(), seconds)
        except (asyncio.TimeoutError, TimeoutError):
            return None
        self.pressed.clear()
        return self.button

    async def ask(self, words, *buttons):
        self._show("asks", words, buttons, loud=True)
        return await self._wait()

    def _past(self, since, limit):
        return since is not None and (self.clock() - since) * self.fast > limit

    async def run(self, clear=True, left=(), rooms=(), everywhere=False) -> dict:
        START, DONE, SKIP = ("start", "Start the vacuum"), ("done", "The vacuum is done"), ("skip", "Skip the vacuum")
        name = f"Vacuum the {listed(list(rooms))}" if rooms else "Start the vacuum"
        words = "The floor is clear." if clear else f"Still on the floor: {listed(list(left)) if left else 'something it could not move'}."
        over = {"done": {"result": "done", "words": "Vacuumed"}, "skip": {"result": "skipped", "words": "Not vacuumed"}}
        if self.v is None:
            got = await self.ask(f"{words} {name}{'' if clear else ' all the same'}, and tap here when it is done.", DONE, SKIP)
            return over[got]
        single = self.v.knows(rooms)  # only these rooms; else it drives through the whole home
        try:
            now = await self.v.look()
        except Trouble:
            now = {"state": None}
        under_way = now["state"] in ("cleaning", "returning")  # somebody has started it already, or the hub was away for a while
        sure = self.by_itself and clear and (single or everywhere) and not quiet(self.hours)
        while not under_way:
            if not sure:
                where = f"in the {listed(list(rooms))}" if single else "through the whole home"
                got = await self.ask(f"{words} Should the vacuum drive {where} now?", START, DONE, SKIP)
                if got != "start":
                    return over[got]
            sure = False  # whatever goes wrong now, the person decides on the next try
            try:
                now = await self.v.look()
                why = ("it can't be reached" if now["state"] in ("unavailable", "unknown") else "it isn't on its dock" if now["state"] != "docked"
                       else f"its battery is at {now['battery']:.0f}%" if now["battery"] is not None and now["battery"] < READY else None)
                if why:
                    raise Trouble(f"The vacuum isn't ready: {why}")
                try:
                    await self.v.start(list(rooms) if single else None)
                except Trouble as e:
                    if single:  # its rooms aren't matched to those in Home Assistant yet
                        single = False
                        raise Trouble(f"It can't do single rooms. {e}") from e
                    raise
                self._show("starting", "Starting the vacuum", [SKIP])
                since = self.clock()
                while not self._past(since, BEGIN_S):
                    if await self._wait(self.poll) == "skip":
                        return over["skip"]
                    if (now := await self.v.look())["state"] in ("cleaning", "returning"):
                        under_way = True
                        break
                else:
                    raise Trouble("The vacuum was told to start, but it didn't")
            except Trouble as e:
                words = f"{e}."
        return await self._follow(over, DONE, SKIP)

    async def _follow(self, over, DONE, SKIP):
        began, still, docked, low, shown, silent = self.clock(), None, None, None, None, None
        while True:
            try:
                now, silent = await self.v.look(), None
            except Trouble as e:
                silent = silent or self.clock()
                now = {"state": "unavailable" if self._past(silent, STUCK_S) else "?", "battery": None, "why": str(e)}
            s, level = now["state"], now["battery"]
            if s == "docked":
                if docked is None:
                    docked, low = self.clock(), level is not None and level < LOW
                    full = None
                if low and level is not None and level >= REFILLED:
                    full = full or self.clock()
                rested = self._past(full, REFILLED_S) if low else self._past(docked, REST_S if level is not None else NO_BATTERY_S)
                if rested:
                    return over["done"]
                say = ("charging", "The vacuum is charging and then goes on") if low else ("back", "The vacuum is back on its dock")
            else:
                docked = full = None
                say = ("cleaning", "The vacuum is at work") if s in ("cleaning", "returning") else None
            if s in ("idle", "paused"):
                still = still or self.clock()
            elif s != "?":
                still = None
            if s in ("error", "unavailable") or self._past(still, STUCK_S):
                say = ("stuck", "The vacuum needs help: " + ("it reports an error" if s == "error" else "it can't be reached" if s == "unavailable" else "it has stopped on its way"))
            elif self._past(began, LONGEST_S):
                say = ("stuck", "The vacuum has been under way for 5 hours")
            if say and say != shown:
                shown = say
                self._show(*say, [DONE, SKIP] if say[0] == "stuck" else [DONE], loud=say[0] == "stuck")
            got = await self._wait(self.poll)
            if got == "done":
                return over["done"]
            if got == "skip":
                return {"result": "stuck", "words": "The vacuum didn't finish"}


class Vacuum:
    """The hub's side: which vacuum it is, what the person has allowed, and the round that is going on."""

    def __init__(self, folder, tell, alert):
        """tell(section): for the phones. alert(level, text): a message for the person."""
        self.file, self.tell, self.alert = folder / "vacuum.json", tell, alert
        self.is_ = read(self.file, {})
        self.found = None  # (HomeAssistant, what it knows), until one is chosen
        self.round = self.task = self.shown = None

    def section(self) -> dict:
        s = self.is_
        return {"name": s.get("name"), "by_itself": bool(s.get("by_itself")), "quiet": s.get("quiet", [21, 8]), "now": self.shown}

    def _keep(self):
        write(self.file, self.is_, mode=0o600)
        self.tell(self.section())

    async def link(self, url, token) -> list:
        """The vacuums that this Home Assistant knows."""
        url = str(url).strip()
        url = url if "://" in url else f"http://{url}"
        if not url.startswith(("http://", "https://")):
            raise Trouble("That isn't an address")
        if url.startswith("http://") and url.count(":") == 1:
            url = url.rstrip("/") + ":8123"
        ha = HomeAssistant(url, str(token).strip(), "")
        got = await ha.find()
        if not got:
            raise Trouble("Home Assistant doesn't know a vacuum yet. Add it there first")
        self.found = ha, got
        return got

    async def choose(self, entity):
        if self.found is None:
            raise Trouble("Link Home Assistant first")
        ha, got = self.found
        v = next((v for v in got if v["entity"] == entity), None)
        if v is None:
            raise Trouble("Home Assistant doesn't know this vacuum")
        self.is_ = {**{k: self.is_[k] for k in ("by_itself", "quiet") if k in self.is_}, "url": ha.url, "token": ha.token, **v, "areas": await ha.find_areas() if v["rooms"] else {}}
        self.found = None
        self._keep()

    def set(self, by_itself=None, quiet=None):
        if by_itself is not None:
            self.is_["by_itself"] = bool(by_itself)
        if quiet is not None:
            a, b = (int(h) for h in quiet)
            if not (0 <= a < 24 and 0 <= b < 24):
                raise ValueError("hours")
            self.is_["quiet"] = [a, b]
        self._keep()

    def forget(self):
        self.is_ = {k: self.is_[k] for k in ("quiet",) if k in self.is_}
        self._keep()

    def _show(self, v):
        if v["loud"] and (self.shown is None or self.shown["words"] != v["words"]):
            self.alert("needs you", v["words"])
        self.shown = v
        self.tell(self.section())

    def begin(self, over, **how):
        """Starts a round, unless one goes on. over(result) is called at its end."""
        if self.task is not None:
            return
        s = self.is_
        v = HomeAssistant(s["url"], s["token"], s["entity"], s.get("battery"), s.get("areas"), s["name"]) if s.get("entity") else None
        self.round = Round(v, self._show, bool(s.get("by_itself")), s.get("quiet", (21, 8)))

        async def go():
            try:
                came = await self.round.run(**how)
            except Exception as e:  # noqa: BLE001  (the robot mustn't wait for ever)
                came = {"result": "stuck", "words": f"The vacuum's program failed ({type(e).__name__})"}
            self.stop()
            over(came)

        self.task = asyncio.create_task(go())

    def press(self, button):
        if self.round is None or not self.round.press(button):
            raise Trouble("That question is over")

    def stop(self):
        """The chore has ended, or the round has. The vacuum itself isn't told anything: it goes on and finds its dock by itself."""
        t, self.task, self.round, self.shown = self.task, None, None, None
        if t is not None and t is not asyncio.current_task():
            t.cancel()
        self.tell(self.section())
