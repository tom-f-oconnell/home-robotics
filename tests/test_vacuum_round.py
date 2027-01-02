"""From a clear floor to a vacuumed one (homebot/app/vacuum.py), against a made-up Home Assistant."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
web = pytest.importorskip("aiohttp.web")

from homebot.app.vacuum import HomeAssistant, Round, Trouble, Vacuum, quiet  # noqa: E402

FAST = 200.0  # times as fast as in a home


class Home:
    """Answers like Home Assistant for one vacuum, which goes through `script`: [(seconds, state, battery)] after a start."""

    def __init__(self, script, rooms=True, state="docked", battery=100.0):
        self.script, self.rooms, self.now, self.calls, self.down, self.unmatched = script, rooms, (state, battery), [], False, False

    async def __aenter__(self):
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", self.answer)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *a):
        await self.runner.cleanup()

    async def answer(self, req):
        if self.down:
            raise web.HTTPBadGateway()
        if req.headers.get("Authorization") != "Bearer secret":
            raise web.HTTPUnauthorized()
        path, body = req.path, await req.json() if req.can_read_body else None
        if path == "/api/template":
            return web.Response(text=json.dumps({"kitchen": "kitchen_1", "hall": "hall"} if "areas()" in body["template"] else
                                                [{"entity": "vacuum.v", "name": "Dusty", "battery": "sensor.b", "rooms": self.rooms}]))
        if path.startswith("/api/states/"):
            return web.json_response({"state": str(self.now[1]) if "sensor" in path else self.now[0], "attributes": {}})
        if path.endswith("clean_area") and self.unmatched:
            return web.json_response({"message": "Area mapping is not configured"}, status=400)
        self.calls.append((path.rsplit("/", 1)[-1], body))
        asyncio.get_running_loop().create_task(self.play())
        return web.json_response([])

    async def play(self):
        for s, state, battery in self.script:
            await asyncio.sleep(s / FAST)
            self.now = state, battery


def go(f):
    asyncio.run(asyncio.wait_for(f, 20))


def round_of(home, seen, **k):
    v = HomeAssistant(home.url, "secret", "vacuum.v", "sensor.b", {"kitchen": "kitchen_1", "hall": "hall"}, "Dusty") if home else None
    return Round(v, seen.append, hours=None, fast=FAST, **k)


NORMAL = [(20, "cleaning", 90), (1200, "returning", 60), (60, "docked", 59)]


def test_by_hand():
    async def f():
        seen = []
        r = round_of(None, seen)
        t = asyncio.create_task(r.run(clear=False, left=["sock", "toy brick"], rooms=["Kitchen"]))
        await asyncio.sleep(0.05)
        assert seen[0]["words"].startswith("Still on the floor: sock and toy brick. Vacuum the Kitchen all the same") and seen[0]["loud"]
        assert not r.press("start") and r.press("done")
        assert (await t)["result"] == "done"

    go(f())


def test_by_itself_in_the_clear_rooms():
    async def f():
        async with Home(NORMAL) as h:
            seen = []
            assert (await round_of(h, seen, by_itself=True).run(rooms=["Kitchen", "Hall"])) == {"result": "done", "words": "Vacuumed"}
            assert h.calls == [("clean_area", {"entity_id": "vacuum.v", "cleaning_area_id": ["kitchen_1", "hall"]})]
            assert [s["state"] for s in seen] == ["starting", "cleaning", "back"] and not any(s["loud"] for s in seen)

    go(f())


def test_asks_first():
    """Unless it may start by itself, the floor is clear, the vacuum stays where the robot has looked, and it isn't night."""
    async def f():
        for may, clear, rooms, everywhere, hours in ((False, True, ["Hall"], True, None), (True, False, ["Hall"], True, None), (True, True, ["Attic"], False, None), (True, True, ["Hall"], True, (0, 24))):
            async with Home(NORMAL) as h:
                seen = []
                r = round_of(h, seen, by_itself=may)
                r.hours = hours
                t = asyncio.create_task(r.run(clear=clear, rooms=rooms, everywhere=everywhere))
                await asyncio.sleep(0.15)
                assert seen[0]["state"] == "asks" and not h.calls
                r.press("skip")
                assert (await t)["result"] == "skipped" and not h.calls

    go(f())


def test_rooms_that_arent_matched_in_home_assistant():
    """It doesn't send the vacuum through the whole home instead without asking."""
    async def f():
        async with Home(NORMAL) as h:
            h.unmatched, seen = True, []
            r = round_of(h, seen, by_itself=True)
            t = asyncio.create_task(r.run(rooms=["Hall"]))
            await asyncio.sleep(0.15)
            assert seen[-1]["state"] == "asks" and "single rooms" in seen[-1]["words"] and "whole home" in seen[-1]["words"] and not h.calls
            r.press("start")
            assert (await t)["result"] == "done" and [c[0] for c in h.calls] == ["start"]

    go(f())


def test_charges_halfway_and_goes_on():
    async def f():
        async with Home([(20, "cleaning", 90), (400, "returning", 19), (60, "docked", 18), (900, "docked", 82), (60, "cleaning", 80), (900, "returning", 40), (60, "docked", 39)]) as h:
            seen = []
            assert (await round_of(h, seen, by_itself=True).run(rooms=["Hall"]))["result"] == "done"
            assert [s["state"] for s in seen] == ["starting", "cleaning", "charging", "cleaning", "back"] and len(h.calls) == 1

    go(f())


def test_gets_stuck_and_is_helped():
    async def f():
        async with Home([(20, "cleaning", 90), (600, "error", 80), (600, "cleaning", 78), (600, "returning", 60), (30, "docked", 60)]) as h:
            seen = []
            assert (await round_of(h, seen, by_itself=True).run(rooms=["Hall"]))["result"] == "done"
            assert [s["state"] for s in seen] == ["starting", "cleaning", "stuck", "cleaning", "back"]
            assert [s["loud"] for s in seen] == [False, False, True, False, False]

    go(f())


def test_never_starts_twice_by_itself():
    async def f():
        async with Home([]) as h:  # it takes the command and does nothing
            seen = []
            r = round_of(h, seen, by_itself=True)
            t = asyncio.create_task(r.run(rooms=["Hall"]))
            await asyncio.sleep(120 / FAST + 0.4)
            assert seen[-1]["state"] == "asks" and "didn't" in seen[-1]["words"] and len(h.calls) == 1
            r.press("done")
            assert (await t)["result"] == "done" and len(h.calls) == 1

    go(f())


def test_not_ready():
    async def f():
        for state, battery, word in (("docked", 12.0, "12%"), ("idle", 90.0, "isn't on its dock"), ("unavailable", 0.0, "can't be reached")):
            async with Home(NORMAL, state=state, battery=battery) as h:
                seen = []
                r = round_of(h, seen, by_itself=True)
                t = asyncio.create_task(r.run(rooms=["Hall"]))
                await asyncio.sleep(0.1)
                assert word in seen[-1]["words"] and not h.calls
                r.press("skip")
                await t

    go(f())


def test_home_assistant_goes_away_for_a_moment():
    async def f():
        async with Home([(20, "cleaning", 90), (1500, "returning", 60), (60, "docked", 59)]) as h:
            seen = []
            t = asyncio.create_task(round_of(h, seen, by_itself=True).run(rooms=["Hall"]))
            await asyncio.sleep(200 / FAST)
            h.down = True
            await asyncio.sleep(100 / FAST)
            h.down = False
            assert (await t)["result"] == "done" and "stuck" not in [s["state"] for s in seen]

    go(f())


def test_linking(tmp_path):
    async def f():
        async with Home(NORMAL) as h:
            said, alerts = [], []
            v = Vacuum(tmp_path, said.append, lambda *a: alerts.append(a))
            with pytest.raises(Trouble, match="token"):
                await v.link(h.url, "wrong")
            with pytest.raises(Trouble, match="reached"):
                await v.link("http://127.0.0.1:9", "secret")
            with pytest.raises(Trouble, match="address"):
                await v.link("file:///etc/passwd", "secret")
            assert (await v.link(h.url, " secret "))[0]["name"] == "Dusty"
            await v.choose("vacuum.v")
            v.set(by_itself=True, quiet=[22, 7])
            assert said[-1] == {"name": "Dusty", "by_itself": True, "quiet": [22, 7], "now": None}
            assert "secret" not in json.dumps(said) and (tmp_path / "vacuum.json").stat().st_mode & 0o77 == 0
            again = Vacuum(tmp_path, said.append, None)
            assert again.is_["areas"] == {"kitchen": "kitchen_1", "hall": "hall"}
            again.forget()
            assert "secret" not in (tmp_path / "vacuum.json").read_text()

    go(f())


def test_quiet():
    import time

    at = lambda h: time.struct_time((2026, 1, 1, h, 0, 0, 3, 1, 0))  # noqa: E731
    assert [quiet((21, 8), at(h)) for h in (20, 21, 3, 8)] == [False, True, True, False] and quiet((1, 5), at(2)) and not quiet(None)
