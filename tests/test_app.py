"""The phone app's hub and its link to a chore, without the app itself (that has its own tests in app/test)."""
import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest

aiohttp = pytest.importorskip("aiohttp")
from aiohttp import web  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "robot" / "aharobot")]

from homebot import control  # noqa: E402
from homebot.app import hub as hubs  # noqa: E402
from homebot.app.maps import FLOOR, TAKEN, UNSEEN, WALL, Grid, pack, unpack  # noqa: E402


# ---------------------------------------------------------------- the link, with the real robot model
@pytest.fixture(scope="module")
def robot_model():
    import mujoco
    import variants

    xml = "<mujoco><option timestep='0.002' integrator='implicitfast' cone='elliptic' impratio='10'/><worldbody><geom name='floor' type='plane' size='5 5 .1'/></worldbody></mujoco>"
    child = variants.make_spec("tall_onepost")
    parent = mujoco.MjSpec.from_string(xml)
    parent.worldbody.add_frame().attach_body(child.body("base_link"), "", "")
    return parent.compile()


def chore(m, link, hook=None):
    """A bit of driving with an arm moving. Returns everything that moves, at the end, and the speeds on the way."""
    import mujoco
    import variants
    from aharobot_utils import Controller

    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost", (0.0, 0.0, 0.0))
    mujoco.mj_forward(m, d)
    speeds = []

    def each(m_, d_):
        speeds.append((float(d_.time), float(np.hypot(*d_.qvel[[m.joint(j).dofadr[0] for j in ("base_x", "base_y")]])), float(np.abs(d_.qvel[c.dadr["r"]]).max())))
        if hook:
            hook(d_)

    c = Controller(m, d, on_step=each)
    c.link = link
    q = np.array([d.ctrl[a] for a in c.aids["r"]])
    c.set("base_x", 0.2)
    c.move_joints("r", q + [0.1, 0.3, -0.3, 0.2, 0, 0], 1.0)
    c.set("base_x", 0.0)
    c.move_joints("r", q, 1.0)
    c.run(0.5)
    return d.qpos.copy(), np.array(speeds)


def test_an_idle_link_changes_nothing(robot_model):
    """Not a bit: with no hub, and with a hub that nobody has pressed Pause on."""
    a, _ = chore(robot_model, None)
    b, _ = chore(robot_model, control.Link(real_time=False))
    assert np.array_equal(a, b)


def test_pause_stops_within_half_a_second_and_resume_finishes(robot_model):
    link = control.Link(real_time=False)
    told = []
    link.send = told.append
    at = {0.5: {"do": "pause", "id": 1}, 3.0: {"do": "resume", "id": 2}}

    def press(d):
        for t in [t for t in at if d.time >= t]:
            link.tell(at.pop(t))

    a, _ = chore(robot_model, None)
    b, v = chore(robot_model, link, press)
    still = v[(v[:, 0] > 1.0) & (v[:, 0] < 3.0)]
    assert still[:, 1].max() < 0.005 and still[:, 2].max() < 0.02  # 0.5 s after the press
    assert np.abs(a - b).max() < 0.02  # it got to the same place
    assert [m for m in told if "ack" in m] == [{"ack": 1, "ok": True, "why": ""}, {"ack": 2, "ok": True, "why": ""}]
    assert [m["robot"]["state"] for m in told if "robot" in m and 1.2 < m["robot"]["t"] < 2.9] == ["paused"] * len([m for m in told if "robot" in m and 1.2 < m["robot"]["t"] < 2.9])


def test_no_resume_without_the_thing_it_held():
    link = control.Link(real_time=False)
    now = {"right": "mug"}
    link.held = lambda ctrl: dict(now)
    link.pose = lambda ctrl: np.zeros(3)
    assert link._do("pause", None) == (True, "")
    now.clear()
    ok, why = link._do("resume", None)
    assert not ok and "mug" in why and link.pause
    now["right"] = "mug"  # somebody has given it back
    assert link._do("resume", None) == (True, "")


# ---------------------------------------------------------------- the map
def test_maps_pack_and_unpack():
    a = np.random.default_rng(0).integers(0, 4, (13, 29)).astype(np.uint8)
    assert np.array_equal(unpack(pack(a), 29, 13), a)


def test_a_scene_becomes_a_map():
    import mujoco

    xml = """<mujoco><worldbody><geom type="plane" size="5 5 .1"/>
      <geom name="wall_a" type="box" size="2 .05 1" pos="0 1.5 1"/><geom name="wall_b" type="box" size="2 .05 1" pos="0 -1.5 1"/>
      <geom name="wall_c" type="box" size=".05 1.5 1" pos="2 0 1"/>
      <geom name="table" type="box" size=".4 .3 .02" pos=".8 0 .7"/><geom name="lamp" type="box" size=".2 .2 .05" pos="-.5 .8 2.3"/>
      <body name="base_link"><geom type="box" size=".2 .2 .2" pos="0 0 .3"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = Grid.of_scene(m, d, (-1.0, 0.0))
    at = lambda x, y: g.a[tuple(g.cell_of((x, y))[::-1])]  # noqa: E731
    assert at(0, 0) == FLOOR and at(0.8, 0) == TAKEN and at(0, 1.5) == WALL and at(0, 1.8) == UNSEEN
    assert at(-0.5, 0.8) == FLOOR  # a lamp at 2.3 m is passed under
    h = Grid.of(json.loads(json.dumps(g.packed())))
    assert np.array_equal(h.a, g.a) and h.x0 == pytest.approx(g.x0, abs=1e-4)


# ---------------------------------------------------------------- the hub, with a made-up robot
class Phone:
    def __init__(self, ws):
        self.ws, self.state, self.n, self._id, self.now = ws, {}, None, 0, 0.0
        self.answers = {}

    async def hear(self, seconds=0.05):
        try:
            j = json.loads((await self.ws.receive(timeout=seconds)).data)
        except (asyncio.TimeoutError, TypeError):
            return
        self.now = j.get("now", self.now)
        self.heard = time.monotonic()
        if "all" in j:
            self.state, self.n = j["all"], j["n"]
        elif "n" in j:
            assert j["n"] == self.n + 1, "a change got lost"
            self.n = j["n"]
            if "set" in j:
                self.state[j["set"]] = j["v"]
            elif j["add"] == "path":
                self.state["path"]["points"] += j["v"]
        elif "id" in j:
            self.answers[j["id"]] = j

    async def until(self, ok, seconds=10):
        end = time.monotonic() + seconds
        while not ok(self.state):
            assert time.monotonic() < end, self.state["robot"]
            await self.hear()

    async def ask(self, do, late=0.0, **more):
        self._id += 1
        id = self._id
        await self.ws.send_json({"id": id, "do": do, "at": self.now + time.monotonic() - self.heard - late, **more})
        end = time.monotonic() + 8
        while id not in self.answers:
            assert time.monotonic() < end
            await self.hear()
        return self.answers.pop(id)


class Running:
    """A hub on a free port, and phones."""

    def __init__(self, folder, **k):
        self.hub = hubs.Hub(folder, pretend=True, **k)

    async def __aenter__(self):
        self.runner = web.AppRunner(self.hub.app())
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        self.web = aiohttp.ClientSession()
        return self

    async def phone(self, **k):
        p = Phone(await self.web.ws_connect(f"http://127.0.0.1:{self.port}/ws", **k))
        while not p.state:
            await p.hear(1.0)
        return p

    async def __aexit__(self, *a):
        await self.web.close()
        await self.runner.cleanup()


def end(pid):
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("PRETEND_SPEED", "4")
    yield tmp_path / "hub"
    run = hubs.read(tmp_path / "hub" / "running.json")
    if run:
        end(run["pid"])


def test_start_pause_resume_from_a_phone(folder):
    async def go():
        async with Running(folder) as r:
            p, q = await r.phone(), await r.phone()
            assert p.state["robot"]["state"] == "docked" and p.state["hub"]["simulated"]
            assert (await p.ask("start", chore="pretend"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "working" and s["map"] and len(s["path"]["points"]) > 3)
            assert len(p.state["things"]) == 6
            assert not (await p.ask("start", chore="pretend"))["ok"]  # busy
            t0 = time.monotonic()
            assert (await p.ask("pause"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "paused")
            assert time.monotonic() - t0 < 1.0
            await q.until(lambda s: s["robot"]["state"] == "paused")  # the other phone sees it too
            at = p.state["robot"]["at"]
            for _ in range(10):
                await p.hear(0.05)
            assert p.state["robot"]["at"] == at
            late = await p.ask("resume", late=5.0)
            assert not late["ok"] and p.state["robot"]["state"] == "paused"
            assert (await q.ask("resume"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "working" and s["robot"]["at"] != at)
            assert (await p.ask("pause", late=60.0))["ok"]  # a late Pause always counts
            await p.until(lambda s: s["robot"]["state"] == "paused")

    asyncio.run(go())


def test_abort_and_dock(folder):
    async def go():
        async with Running(folder) as r:
            p = await r.phone()
            assert not (await p.ask("dock", late=9.0))["ok"]
            await p.ask("start", chore="pretend")
            await p.until(lambda s: s["robot"]["held"], 20)
            assert (await p.ask("abort"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "standing")
            assert p.state["robot"]["held"] == {} and p.state["path"]["icons"][0]["result"] == "aborted"
            assert "on the floor" in p.state["alerts"][0]["text"]
            at = p.state["robot"]["at"]
            for _ in range(10):
                await p.hear(0.05)
            assert p.state["robot"]["at"] == at  # it stays where it is until somebody says so
            assert not (await p.ask("resume"))["ok"] or p.state["robot"]["state"] == "standing"
            assert (await p.ask("dock"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "going home")
            assert (await p.ask("pause"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "paused")
            assert (await p.ask("resume"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "docked", 40)
            assert p.state["robot"]["charging"]
            await p.until(lambda s: not r.hub.run)
            assert (await p.ask("start", chore="pretend"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "working")

    asyncio.run(go())


def test_a_new_chore_after_an_abort(folder):
    async def go():
        async with Running(folder) as r:
            p = await r.phone()
            await p.ask("start", chore="pretend")
            await p.until(lambda s: s["robot"]["state"] == "working")
            await p.ask("abort")
            await p.until(lambda s: s["robot"]["state"] == "standing")
            first = r.hub.pid
            assert (await p.ask("start", chore="pretend"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "working" and r.hub.pid != first)

    asyncio.run(go())


def test_the_chore_outlives_the_hub(folder):
    async def go():
        async with Running(folder) as r:
            p = await r.phone()
            await p.ask("start", chore="pretend")
            await p.until(lambda s: s["robot"]["state"] == "working" and s["robot"]["at"])
            x = p.state["robot"]["at"]
        pid = hubs.read(folder / "running.json")["pid"]
        os.kill(pid, 0)  # still there
        async with Running(folder) as r:
            p = await r.phone()
            await p.until(lambda s: s["robot"]["state"] == "working" and s["robot"]["at"])
            assert p.state["robot"]["at"] != x and len(p.state["things"]) == 6
            end(pid)  # now the chore's program dies
            await p.until(lambda s: s["robot"]["state"] == "crashed")
            assert p.state["alerts"][0]["level"] == "needs you" and "crashed" in p.state["alerts"][0]["text"]

    asyncio.run(go())


def test_answers_and_names(folder):
    async def go():
        async with Running(folder) as r:
            p = await r.phone()
            await p.ask("start", chore="pretend")
            await p.until(lambda s: len(s["things"]) == 6)
            id = next(t["id"] for t in p.state["things"] if t["name"] == "towel")
            assert (await p.ask("answer", thing=id, answer="work_around"))["ok"] and (await p.ask("rename", thing=id, name="Bath towel"))["ok"]
            t = next(t for t in p.state["things"] if t["id"] == id)
            assert (t["answer"], t["name"]) == ("work_around", "bath towel")
            for bad in ({"thing": id, "answer": "burn it"}, {"thing": "nothing-7", "answer": "ask"}, {}):
                assert not (await p.ask("answer", **bad))["ok"]
            assert not (await p.ask("__init__"))["ok"] and not (await p.ask("photo", thing=id))["ok"]

    asyncio.run(go())


def test_other_websites_are_turned_away(folder):
    async def go():
        async with Running(folder) as r:
            for head in ({"Origin": "https://example.com"}, {"Host": "example.com"}, {"Host": "robot.example.com", "Origin": "http://robot.example.com"}):
                with pytest.raises(aiohttp.WSServerHandshakeError):
                    await r.phone(headers=head)
            await r.phone(headers={"Origin": f"http://127.0.0.1:{r.port}"})
            async with r.web.get(f"http://127.0.0.1:{r.port}/../../etc/passwd") as a:
                assert a.status in (200, 404) and "root:" not in await a.text()

    asyncio.run(go())


def test_low_battery_starts_nothing(folder):
    async def go():
        async with Running(folder) as r:
            r.hub.wh = 40
            a = await (await r.phone()).ask("start", chore="pretend")
            assert not a["ok"] and "battery" in a["why"]

    asyncio.run(go())
