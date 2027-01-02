"""The phone app's hub and its link to a chore, without the app itself (that has its own tests in app/test)."""
import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

aiohttp = pytest.importorskip("aiohttp")
from aiohttp import web  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "robot" / "aharobot")]

from homebot import control  # noqa: E402
from homebot.app import hub as hubs  # noqa: E402
from homebot.app.phone import Phone as AppPhone  # noqa: E402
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


@pytest.mark.parametrize("first", [None, "pouring it out first"])
def test_an_older_script_can_be_ended_from_the_phone(robot_model, tmp_path, monkeypatch, first):
    """It is wrapped (homebot/app/scripts.py): Abort reaches it in the middle of any move, or at the end of what has to be finished, and the arms are folded."""
    from homebot.app import scripts

    at, done, went = {1.0: {"do": "abort", "id": 1}}, [], []

    def script(seed):
        for _ in range(3):
            with control.finish_first(first) if first else contextlib.nullcontext():
                chore(robot_model, control._link, lambda d: [control._link.tell(at.pop(t)) for t in list(at) if d.time >= t])
                done.append(1)
            went.append(1)
        return True, {}

    monkeypatch.setitem(scripts.CHORES, "detergent", script)
    monkeypatch.setattr(sys, "argv", ["scripts", "detergent", "--out", str(tmp_path)])
    try:
        scripts.main()
    finally:
        control.use(None)
    r = json.loads((tmp_path / "report.json").read_text())
    assert r["ended"] == "asked" and r["ended_early"] == [] and not r["success"]
    assert len(done) == (1 if first else 0) and not went  # nothing after the stretch


@pytest.mark.parametrize("how", ["back", "finish", "lift"])
def test_what_has_to_happen_before_it_may_hold_still(robot_model, how):
    """A jug is levelled the way it was tilted, a tap is shut first, a mop is lifted: and after Resume the motion ends where it would have."""
    import mujoco
    import variants
    from aharobot_utils import Controller

    def run(press):
        m = robot_model
        d = mujoco.MjData(m)
        variants.set_home(m, d, "tall_onepost", (0.0, 0.0, 0.0))
        mujoco.mj_forward(m, d)
        link, told, seen = control.Link(real_time=False), [], []
        link.send = told.append
        control._link = link
        c = Controller(m, d, on_step=lambda m_, d_: seen.append((d_.time, *d_.qpos[c.qadr["r"]])) or [link.tell(at.pop(t)) for t in list(at) if d_.time >= t])
        c.link, at = link, dict(press)
        q = np.array([d.ctrl[a] for a in c.aids["r"]])
        c.run(0.2)
        try:
            with control.section("levelling the jug", back=how == "back", lift=0.06 if how == "lift" else 0.0, hands=("right",)):
                c.move_joints("r", q + [0, 0, 0, 0, 0, 1.2], 2.0)
                mid = d.time
                c.move_joints("r", q, 1.0)
            c.run(0.5)
        finally:
            control._link = None
        return d.qpos.copy(), np.array(seen), told, mid, q

    a, _, _, _, _ = run({})
    b, seen, told, mid, q = run({1.5: {"do": "pause", "id": 1}, 8.0: {"do": "resume", "id": 2}})
    assert np.abs(a - b).max() < 0.02
    held = seen[(seen[:, 0] > 7.0) & (seen[:, 0] < 7.9)]
    assert np.ptp(held[:, 1:], 0).max() < 0.02  # it holds still
    states = [m["robot"]["state"] for m in told if "robot" in m and 7.0 < m["robot"]["t"] < 7.9]
    assert states and set(states) == {"paused"}
    if how in ("back", "finish"):
        assert abs(held[0, 6] - q[5]) < 0.03  # level
    else:
        assert abs(held[0, 1] - q[0] - 0.06) < 0.01 and abs(held[0, 6] - q[5]) > 0.3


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
        self.pictures = []
        self.ws, self.state, self.n, self._id, self.now = ws, {}, None, 0, 0.0
        self.answers = {}

    async def hear(self, seconds=0.05):
        try:
            m = await self.ws.receive(timeout=seconds)
            if m.type is aiohttp.WSMsgType.BINARY:
                self.pictures.append(m.data)
                return
            j = json.loads(m.data)
        except (asyncio.TimeoutError, TypeError):
            return
        if "now" in j:
            self.now, self.heard = j["now"], time.monotonic()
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

    async def drive(self, ahead, turn, seconds, late=0.0):
        """Holds the button: a word every 0.1 s. Returns the refusals."""
        before, end = set(self.answers), time.monotonic() + seconds
        while time.monotonic() < end:
            self._id += 1
            await self.ws.send_json({"id": self._id, "do": "drive", "ahead": ahead, "turn": turn, "at": self.now + time.monotonic() - self.heard - late})
            t = time.monotonic() + 0.1
            while time.monotonic() < t:
                await self.hear(0.02)
        return [a["why"] for i, a in self.answers.items() if i not in before]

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


def test_every_chore_in_the_list_can_be_started(tmp_path):
    from homebot.app import scripts
    from homebot.tasks import load_task

    h = hubs.Hub.__new__(hubs.Hub)
    h.robot = "tall_onepost"
    for c in json.loads(hubs.CHORES.read_text()):
        assert {"id", "title", "icon", "minutes", "wh"} <= set(c)
        cmd = h._command(c, 0, tmp_path)
        if "script" in c:
            assert cmd[2] == "homebot.app.scripts" and c["script"] in scripts.CHORES
        else:
            assert load_task(c["task"])["steps"]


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
            assert np.allclose(p.state["robot"]["at"], p.state["dock"], atol=0.05), "home is the charging dock, and the map shows where that is"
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


# ---------------------------------------------------------------- rooms and zones
def made_up_home(seed):
    sys.path[:0] = [p for p in (str(REPO / "robot" / "mapping"),) if p not in sys.path]
    import made_up

    free, walls, true, _ = made_up.plan(seed)
    from scipy.ndimage import binary_dilation

    a = np.where(free, FLOOR, np.where(walls, WALL, TAKEN)).astype(np.uint8)
    a[~binary_dilation(free | ~walls, iterations=3)] = UNSEEN  # nobody sees what is behind a wall
    return Grid(-1.0, -1.0, a), true


def test_most_rooms_are_found():
    """479 of 514 in 75 homes that nothing was tuned on. These 15 are among the harder ones: 89 of 99."""
    sys.path[:0] = [p for p in (str(REPO / "robot" / "mapping"),) if p not in sys.path]
    import made_up
    import rooms

    right = np.zeros(2, int)
    for s in range(200, 215):
        free, walls, true, _ = made_up.plan(s)
        right += made_up.score(rooms.split(free, walls), true)
    assert right[1] > 70 and right[0] / right[1] >= 0.85


def test_rooms_are_named_split_merged_and_kept(tmp_path):
    from homebot.app.rooms import Rooms

    g, _ = made_up_home(3)
    r = Rooms.open(tmp_path)
    r.fit(g)
    n = len(r.list)
    big = max(r.packed()["rooms"], key=lambda q: q["m2"])
    r.rename(big["id"], "  Living   room ")
    with pytest.raises(ValueError, match="already"):
        r.rename(next(i for i in r.list if i != big["id"]), "living room")
    x, y = big["at"]
    new = r.split(big["id"], [[x, y - 0.3], [x, y + 0.3]])
    assert len(r.list) == n + 1 and r.at(x - 0.5, y)["id"] != r.at(x + 0.5, y)["id"]
    parts = {q["id"]: q["m2"] for q in r.packed()["rooms"]}
    assert abs(parts[big["id"]] + parts[new] - big["m2"]) < 0.2
    r.give(big["id"], [[x - 0.4, y - 0.4], [x + 0.4, y - 0.4], [x + 0.4, y + 0.4], [x - 0.4, y + 0.4]])  # the boundary moves
    assert r.at(x + 0.3, y)["id"] == r.at(x - 0.3, y)["id"] == big["id"]
    assert r.merge(new, big["id"]) == big["id"] and r.list[big["id"]]["name"] == "Living room"  # the named one stays
    r.undo()
    assert new in r.list
    with pytest.raises(ValueError):
        r.split(big["id"], [[x + 50, y], [x + 51, y]])

    # mapped once more: other noise, a bit more floor, the same frame
    again = Rooms.open(tmp_path)
    before = {q["id"]: (q["name"], q["at"]) for q in again.packed()["rooms"]}
    b = g.a.copy()
    b[np.random.default_rng(1).random(b.shape) < 0.01] = TAKEN
    again.fit(Grid(g.x0 - 0.5, g.y0 - 0.25, np.pad(b, ((5, 3), (10, 2)))))
    after = {q["id"]: (q["name"], q["at"]) for q in again.packed()["rooms"]}
    assert before.keys() == after.keys()
    assert all(before[i][0] == after[i][0] and again.at(*before[i][1])["id"] == i for i in before)


def test_a_new_map_is_laid_on_the_old_one():
    from homebot.app.align import match, moved

    old, _ = made_up_home(1)
    a = old.a.copy()
    a[60:75, 60:80] = np.where(a[60:75, 60:80] == FLOOR, TAKEN, a[60:75, 60:80])  # furniture has moved
    a[:, -40:] = UNSEEN  # and a part wasn't seen
    new = moved(Grid(old.x0, old.y0, a), (1.3, -0.7, 2.1))
    x, y, t = match(old, new)
    p = np.array([3.0, 2.0])
    turn = lambda v, a: np.array([np.cos(a) * v[0] - np.sin(a) * v[1], np.sin(a) * v[0] + np.cos(a) * v[1]])  # noqa: E731
    there = turn(p, 2.1) + [1.3, -0.7]
    assert np.hypot(*(turn(there, t) + [x, y] - p)) < 0.05
    assert match(old, made_up_home(2)[0]) is None  # another home


def test_zones_keep_their_distance(tmp_path):
    from homebot.app.zones import Zones, distance

    square = [[0, 0], [1, 0], [1, 1], [0, 1]]
    assert np.allclose(distance(square, np.array([[0.5, 0.5], [2, 0], [1.5, 1.5]])), [0, 1, np.sqrt(0.5)])
    z = Zones.open(tmp_path)
    assert z.guard((-0.585, 0.07, 0.277)) is None
    z.add(square, "drop")
    front = z.add([[3, -1], [3, 2]], "keep_out", "Front door")
    z.add([[5, 5], [6, 5], [6, 6]], "keep_dry")
    no = Zones.open(tmp_path).guard((-0.585, 0.07, 0.277))
    assert no(1.95, 0.5, 0.0) is None and no(1.85, 0.5, 0.0)["name"] == "Stairs"  # its back is 30 cm from the edge at 1.885
    assert no(2.82, 0.5, 0.0) is None and no(2.85, 0.5, 0.0)["name"] == "Front door"
    assert no(5.5, 5.2, 0.0) is None and z.dry(np.array([[5.8, 5.3], [5.1, 5.8]])).tolist() == [True, False]
    z.remove(front["id"])
    assert z.guard((-0.585, 0.07, 0.277))(2.95, 0.5, 0.0) is None
    assert z.suggest([[0.9, 0.2], [1.2, 0.2], [1.2, 0.8], [0.9, 0.8]]) is None  # known already
    found = z.suggest([[8, 8], [9, 8], [9, 9]])
    assert found["by"] == "robot" and not found["sure"] and z.change(found["id"], name="Cellar stairs")["sure"]
    for bad in ([[0, 0]], [[0, 0], [0.01, 0]], [[0, 0], [float("nan"), 1]], "x"):
        with pytest.raises(ValueError):
            z.add(bad, "drop")


def test_the_base_brakes_before_a_zone(robot_model):
    """The second look, when a route is wrong: it drives straight at the stairs."""
    import mujoco
    import variants
    from aharobot_utils import Controller
    from homebot.app.zones import Zones, distance, outline_of

    m = robot_model
    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost", (0.0, 0.0, 0.0))
    mujoco.mj_forward(m, d)
    edge = outline_of(m, d, (0.0, 0.0, 0.0))
    stairs = [[1.0, -1], [2, -1], [2, 1], [1.0, 1]]
    link, told = control.Link(real_time=False), []
    link.send = told.append
    link.zones = Zones(zones=[{"id": "a", "kind": "drop", "name": "Stairs", "shape": stairs}]).guard(edge)
    c = Controller(m, d)
    c.link = link

    class Enough(Exception):
        pass

    def each(m_, d_):
        if d_.time > 6:
            raise Enough

    c.on_step = each
    with pytest.raises(Enough):
        for k in range(3000):
            c.set("base_x", 0.3 * m.opt.timestep * k)
            c.step()
    x = link.pose(c)[0]
    room = distance(stairs, edge + [x, 0]).min()
    assert link.state == "paused" and "Stairs" in link.why and 0.1 < room < 0.35
    assert any("alert" in t for t in told)


def test_rooms_and_zones_from_a_phone(folder):
    async def go():
        h = hubs.Hub(folder, pretend=True)
        h.home = folder / "homes" / "pretend-0"
        from homebot.app.pretend import flat

        h.home.mkdir(parents=True)
        flat().save(h.home / "map.json")
        h.read_home()
        rooms = h.state["rooms"]["rooms"]
        assert len(rooms) == 4
        i = rooms[0]["id"]
        assert (await h.do({"do": "room", "edit": "rename", "room": i, "name": "Den"}))["ok"]
        assert h.state["rooms"]["rooms"][0]["name"] == "Den" and h.state["rooms"]["undo"]
        assert "two" in (await h.do({"do": "room", "edit": "split", "room": i, "line": [[-5, -5], [-5, -6]]}))["why"]
        z = (await h.do({"do": "zone", "edit": "add", "shape": [[1, 1], [2, 1], [2, 2]], "kind": "drop"}))["zone"]
        assert h.state["zones"][0]["id"] == z
        assert (await h.do({"do": "zone", "edit": "remove", "zone": z}))["ok"] and not h.state["zones"]
        assert not (await h.do({"do": "zone", "edit": "add", "shape": "x", "kind": "drop"}))["ok"]
        assert not (await h.do({"do": "room", "edit": "__init__"}))["ok"]

    asyncio.run(go())


def test_mapped_again(folder):
    """Edits survive another mapping run, and a map that doesn't fit stops the robot until the person has looked."""
    from homebot.app.align import moved
    from homebot.app.new_map import take
    from homebot.app.rooms import Rooms
    from homebot.app.zones import Zones

    home = folder / "homes" / "pretend-0"
    first, _ = made_up_home(4)
    stairs = np.array([[2.0, 2.0], [3.0, 2.0], [3.0, 2.6], [2.0, 2.6]])
    assert len(take(home, first, [stairs])["drops"]) == 1
    r = Rooms.open(home)
    i = r.packed()["rooms"][1]["id"]
    r.rename(i, "Kitchen")
    at = next(q["at"] for q in r.packed()["rooms"] if q["id"] == i)
    q = (0.8, -1.1, 0.7)
    turn = np.array([[np.cos(0.7), np.sin(0.7)], [-np.sin(0.7), np.cos(0.7)]])
    got = take(home, moved(first, q), [stairs @ turn + q[:2]])
    assert got["frame"] is not None and got["drops"] == []  # the same stairs
    assert Rooms.open(home).at(*at)["name"] == "Kitchen"
    assert not (home / "check.json").exists()
    assert take(home, made_up_home(6)[0])["frame"] is None
    assert len(Zones.open(home).list) == 1

    async def go():
        h = hubs.Hub(folder, pretend=True)
        h.home = home
        h.read_home()
        why = await h.do({"do": "start", "chore": "pretend", "at": h.clock()})
        assert not why["ok"] and "doesn't fit" in why["why"]
        assert (await h.do({"do": "zone", "edit": "checked"}))["ok"] and h.state["check"] is None

    asyncio.run(go())


# ---------------------------------------------------------------- pairing
async def serving(h):
    runner = web.AppRunner(h.app())
    await runner.setup()
    sites = [web.TCPSite(runner, "127.0.0.1", 0, ssl_context=h.pairing.tls()), web.TCPSite(runner, "127.0.0.1", 0)]
    for s in sites:
        await s.start()
    return runner, [s._server.sockets[0].getsockname()[1] for s in sites]


# ---------------------------------------------------------------- looking through its cameras, and driving by hand
def test_the_driver_keeps_off_everything(robot_model):
    """Random driving among blocks with the real robot model: nothing is ever touched, no zone entered, and silence stops it."""
    from homebot.app.drive import AHEAD, ROOM, SILENT_S, Driver
    from homebot.app.zones import Zones

    boxes = [(1.2, 0.0), (-0.3, 1.5), (-1.6, -0.2), (0.4, -1.4)]
    edge, half = np.array([[x, y] for x in np.linspace(-0.585, 0.07, 9) for y in np.linspace(-0.277, 0.277, 9)]), 0.15

    def room(p):
        q = edge @ np.array([[np.cos(p[2]), np.sin(p[2])], [-np.sin(p[2]), np.cos(p[2])]]) + np.asarray(p)[:2]
        return {f"box {k}": float(np.hypot(*np.maximum(np.abs(q - b) - half, 0).T).min()) for k, b in enumerate(boxes)}

    now = [0.0]
    z = Zones()
    z.add([[0.8, 0.9], [2.0, 0.9], [2.0, 2.0], [0.8, 2.0]], "drop", "stairs")
    guard = z.guard(edge)
    d = Driver(None, near=lambda p: {k: v for k, v in room(p).items() if v < ROOM}, edge=lambda p: bool(np.abs(p[:2]).max() > 1.9), clock=lambda: now[0])
    p, dt, rng, why = np.zeros(3), 0.01, np.random.default_rng(1), set()
    for n in range(400):
        if n % 20 == 0:  # elsewhere, in the clear
            d.v = d.w = 0.0
            while True:
                p = np.r_[rng.uniform(-1.8, 1.8, 2), rng.uniform(-3, 3)]
                if min(room(p).values()) > 0.05 and guard.room(*p)[0] > 0.05:
                    break
        a, w = rng.uniform(-1, 1, 2) * rng.integers(0, 2, 2)
        for k in range(150):
            now[0] += dt
            if k % 10 == 0:
                d.tell(a, w)
            v = d.speed(p, now[0], dt, guard)
            assert np.hypot(*v[:2]) <= AHEAD + 1e-9
            p = p + np.array(v) * dt
            assert min(room(p).values()) > 0.005 and guard.room(*p)[0] > -0.005 and np.abs(p[:2]).max() < 1.91
            why.add(d.why)
    assert {"\"stairs\"", "the edge of the room"} <= why and any("box" in str(x) for x in why)
    d.near, d.edge = lambda p: {}, lambda p: False
    for k in range(100):  # at full speed, and then the phone is gone
        now[0] += dt
        d.tell(1, 0)
        p = p + np.array(d.speed(p, now[0], dt)) * dt
    t, at = now[0], p
    while d.moving:
        now[0] += dt
        p = p + np.array(d.speed(p, now[0], dt)) * dt
    assert now[0] - t < SILENT_S + 0.3 and np.hypot(*(p - at)[:2]) < 0.09
    d.tell(float("nan"), 5)
    assert d.want == (0.0, 1.0)


def test_what_is_near_the_lens_is_drawn():
    """In a big room MuJoCo leaves out what is nearer than 1 percent of it: the robot's own arms came out torn. The chore's pictures stay as they are."""
    import mujoco

    from homebot.app.cameras import see_near

    m = mujoco.MjModel.from_xml_string("""<mujoco><statistic extent="18"/><worldbody><light pos="0 0 3"/><camera name="c" pos="0 0 1"/>
        <geom type="box" size=".02 .02 .01" pos="0 0 .9" rgba="1 0 0 1"/><geom type="plane" size="9 9 .1" rgba="0 0 1 1"/></worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, 60, 80) as r:
        r.update_scene(d, "c")
        before = r.render().copy()
        see_near(r.scene)
        near = r.render().copy()
        r.update_scene(d, "c")
        assert (r.render() == before).all()
    (r0, _, b0), (r1, _, b1) = before[30, 40].astype(int), near[30, 40].astype(int)
    assert b0 > r0 and r1 > b1 and (before[2, 2] == near[2, 2]).all()


def test_every_picture_shows_the_robots_own_arms():
    """Whatever size the room has: nothing that is more than 2 cm from a lens is left out."""
    import variants

    for half in (3, 15):
        m = variants.attach(f"<mujoco><worldbody><geom type='plane' size='{half} {half} .1'/><geom type='box' size='.1 .1 1' pos='{half} 0 1'/></worldbody></mujoco>", "tall_onepost").compile()
        assert m.vis.map.znear * m.stat.extent < 0.02


def test_the_floor_chore_waits_for_the_vacuum(folder, monkeypatch):
    """It asks the phones, waits, and only then goes on. An abort while it waits ends the question too."""
    monkeypatch.setenv("PRETEND_SPEED", "15")

    async def go():
        async with Running(folder) as r:
            p = await r.phone()
            await p.ask("start", chore="pretend")
            await p.until(lambda s: (p.state["vacuum"]["now"] or {}).get("state") == "asks", 90)
            await p.until(lambda s: p.state["robot"]["step"] == "Waiting for the vacuum")
            assert p.state["alerts"][0]["level"] == "needs you"
            assert not (await p.ask("vacuum", press="start"))["ok"]  # nobody knows how to
            assert (await p.ask("vacuum", press="done"))["ok"]
            await p.until(lambda s: p.state["robot"]["state"] in ("going home", "docked"), 30)
            assert p.state["vacuum"]["now"] is None and [a for a in p.state["alerts"] if a["text"] == "Vacuumed"]

            await p.until(lambda s: p.state["robot"]["state"] == "docked", 60)
            await p.ask("start", chore="pretend")
            await p.until(lambda s: p.state["vacuum"]["now"], 90)
            await p.ask("abort")
            await p.until(lambda s: p.state["vacuum"]["now"] is None, 20)

    asyncio.run(go())


def test_look_and_drive(folder):
    async def go():
        async with Running(folder) as r:
            p, q = await r.phone(), await r.phone()
            assert "switched on" in (await p.drive(1, 0, 0.2))[0]  # nothing runs yet
            assert (await p.ask("wake"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "standing")
            # pictures come only to the phone that watches
            assert (await p.ask("watch", cam="head_cam"))["ok"]
            await p.hear(1.0), await p.drive(0, 0, 1.0)
            assert len(p.pictures) >= 4 and not q.pictures
            head, jpg = p.pictures[-1].split(b"\n", 1)
            head = json.loads(head)
            assert jpg[:2] == b"\xff\xd8" and head["cam"] == "head_cam" and head["n"] == r.hub.pictures[-1]["n"] and "picture" not in json.dumps(r.hub.state)
            await p.ask("watch", cam=None)
            await p.drive(0, 0, 0.3)
            n = len(p.pictures)
            await p.drive(0, 0, 0.5)
            assert len(p.pictures) == n

            # it drives while the button is held, and not after
            x = p.state["robot"]["at"][0]
            assert await p.drive(1, 0, 1.0) == [] and p.state["robot"]["at"][0] > x + 0.1 and p.state["robot"]["driving"]
            assert "Another phone" in (await q.drive(-1, 0, 0.3))[0]
            await p.until(lambda s: not s["robot"]["driving"], 2)
            at = p.state["robot"]["at"]
            await p.drive(0, 0, 0.5)
            assert p.state["robot"]["at"] == at
            assert "too slow" in (await p.drive(1, 0, 0.5, late=2.0))[0]  # words that were held up on the way
            assert p.state["robot"]["at"] == at
            await p.drive(1, 0, 6.0)
            assert p.state["robot"]["blocked"] == "a wall"

            # a chore that moves can't be steered, one that is paused can, and goes on only from where it was
            assert (await p.ask("start", chore="pretend"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "working")
            assert "Pause the chore first" in (await p.drive(1, 0, 0.3))[0]
            await p.ask("pause")
            await p.until(lambda s: s["robot"]["state"] == "paused")
            at = np.array(p.state["robot"]["at"])
            while (e := np.abs(np.array(p.state["robot"]["at"]) - at).max()) < 0.06:
                await p.drive(-1, 0, 0.2)
                await p.drive(0, 1, 0.1)
            await p.until(lambda s: not s["robot"]["driving"], 2)
            no = await p.ask("resume")
            assert e > 0.05 and not no["ok"] and "You drove it away" in no["why"]
            assert (await p.ask("abort"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "standing")
            assert (await p.ask("dock"))["ok"]
            await p.until(lambda s: s["robot"]["state"] == "docked", 40)

    asyncio.run(go())


def test_strangers_neither_look_nor_drive(folder):
    """The open page in the Wi-Fi, which anybody there can load."""
    async def go():
        h = hubs.Hub(folder, pretend=True)
        assert not (await h.do({"do": "wake"}, None))["ok"]
        with pytest.raises(hubs.Refused, match="paired"):
            h.steer({"ahead": 1, "turn": 0, "at": h.clock()}, object(), None)
        assert "watch" not in hubs.OPEN and "drive" not in hubs.OPEN

    asyncio.run(go())


def test_a_touched_point_is_a_line_in_the_home(robot_model):
    import mujoco

    from homebot.app.cameras import Cameras, line_of

    m, d = robot_model, mujoco.MjData(robot_model)
    mujoco.mj_forward(m, d)
    out = []
    c = Cameras(m, d, out.append)
    assert {"head_cam", "base_cam", "r_wrist_cam", "l_wrist_cam"} <= set(c.names)
    c.ask("head_cam"), c.look()
    for _ in range(200):
        if out:
            break
        time.sleep(0.05)
    pic = out[0]["picture"]
    lens, way = line_of(pic, 0.5, 0.5)
    assert np.allclose(lens, d.camera("head_cam").xpos, atol=1e-3) and np.allclose(way, -d.camera("head_cam").xmat.reshape(3, 3)[:, 2], atol=1e-3)
    assert pic["w"] == 640 and line_of(pic, 0.5, 0.0)[1][2] > way[2]  # the upper edge looks higher


def test_camera_lines_follow_the_head(monkeypatch):
    """The edges that the app draws start at the camera and turn with the head and the base. Only a robot with a rear camera gets the dashed ones."""
    import mujoco
    import variants

    monkeypatch.delenv("HOMEBOT_HEAD", raising=False)
    link = control.Link(real_time=False)
    for rear in ("0", "1"):
        monkeypatch.setenv("HOMEBOT_REAR_CAM", rear)
        m = variants.make_spec("tall_onepost").compile()
        d = mujoco.MjData(m)
        x, y, yaw = 0.3, -0.2, 1.0
        d.qpos[[int(m.joint(j).qposadr[0]) for j in ("base_x", "base_y", "base_yaw")]] = x, y, yaw
        for pan in (0.0, 0.5):
            d.qpos[int(m.joint("joint_head_pan").qposadr[0])] = pan
            mujoco.mj_forward(m, d)
            views = link.views(SimpleNamespace(m=m, d=d))
            assert [v[4] for v in views].count(False) == int(rear) and len(views) == 1 + int(rear)
            front = next(v for v in views if v[4])
            way = np.sign(d.xaxis[m.joint("joint_head_pan").id][2])  # of the joint: this one turns to the right
            assert abs(front[2] - way * pan) < 0.02 and abs(np.degrees(front[3]) * 2 - 102.5) < 0.5
            p = d.cam_xpos[m.camera("head_cam").id][:2] - [x, y]
            assert np.allclose(front[:2], [np.cos(yaw) * p[0] + np.sin(yaw) * p[1], np.cos(yaw) * p[1] - np.sin(yaw) * p[0]], atol=0.01)
            assert all(abs(abs(v[2]) - np.pi) < 0.02 for v in views if not v[4])


def test_pairing(folder):
    from homebot.app.pairing import OPEN_S, Pairing

    now = [1e9]
    p = Pairing(folder, clock=lambda: now[0])
    assert all((f.stat().st_mode & 0o077) == 0 for f in (folder / "keys").iterdir())

    async def go():
        h = hubs.Hub(folder, pretend=True, pairing=p)
        runner, (tls, plain) = await serving(h)
        async with aiohttp.ClientSession() as s:
            a = AppPhone(p.sticker())
            ws, got = await a.connect(s, tls)
            assert "in" in got and (await ws.receive_json())["all"]["phones"][0]["name"] == "Test phone"
            from homebot.app.pairing import b64

            assert b64(a.key) not in json.dumps(h.state)

            # the sticker is worth nothing now, neither to a visitor nor after another start
            _, got = await AppPhone(p.sticker()).connect(s, tls)
            assert "isn't letting anybody in" in got["out"]
            assert Pairing(folder, clock=lambda: now[0]).secrets_now() == []

            # the paired phone comes back with its own key, and lets in another
            ws2, got = await a.connect(s, tls)
            assert got == {"in": a.id}
            await ws2.receive_json()
            await ws2.send_json({"id": 1, "do": "let_in"})
            m = await ws2.receive_json()
            while m.get("id") != 1:
                m = await ws2.receive_json()
            b = AppPhone(m["code"])
            wrong = AppPhone(m["code"])
            wrong.code["s"] = "x" * 32
            assert "isn't right" in (await wrong.connect(s, tls))[1]["out"]
            assert "in" in (await b.connect(s, tls))[1]
            assert "isn't letting" in (await AppPhone(m["code"]).connect(s, tls))[1]["out"]  # each code once

            # a phone that is removed is thrown out at once and can't come back
            await ws2.send_json({"id": 2, "do": "remove_phone", "phone": b.id})
            await asyncio.sleep(0.2)
            assert "isn't paired" in (await b.connect(s, tls))[1]["out"]

            # a code that nobody used in time
            late = AppPhone(p.let_in())
            now[0] += OPEN_S + 1
            assert "isn't letting" in (await late.connect(s, tls))[1]["out"]
        await runner.cleanup()

    asyncio.run(go())


def test_who_may_do_what(folder):
    """Nothing is told before the phone has shown who it is; somebody else's certificate is refused; with real motors there is no page at all."""
    from homebot.app.pairing import Pairing

    async def go():
        h = hubs.Hub(folder, pretend=True, pairing=Pairing(folder))
        runner, (tls, plain) = await serving(h)
        async with aiohttp.ClientSession() as s:
            ws = await s.ws_connect(f"https://127.0.0.1:{tls}/ws", ssl=False)
            assert set(await ws.receive_json()) == {"hello"}
            await ws.send_json({"id": 1, "do": "start", "chore": "pretend", "at": h.clock()})
            assert set(await ws.receive_json()) == {"out"}
            assert (await ws.receive()).type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED) and h.run is None

            other = AppPhone(Pairing(folder / "other").sticker())
            with pytest.raises(aiohttp.ServerFingerprintMismatch):
                await other.connect(s, tls)
            for what in ("start", "zone", "room", "let_in", "answer"):
                assert "pair this phone" in (await h.do({"do": what, "at": h.clock()}, None))["why"]
            assert (await h.do({"do": "pause"}, None))["ok"]
            h.real_motors = True
            for path in ("/", "/ws"):
                assert (await s.get(f"http://127.0.0.1:{plain}{path}")).status == 403
        await runner.cleanup()

    asyncio.run(go())


def test_helper_from_the_app(folder, tmp_path, monkeypatch):
    """A phone scans the code that the helper shows: the robot is linked, times the line, notices when the helper goes, and hands it to the chores."""
    pytest.importorskip("cloudpickle")
    import re
    import socket

    from homebot.app.pairing import Pairing

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, "-u", "robot/compute/helper.py", "--pair", "--port", str(port), "--at", "127.0.0.1", "--name", "desk"], cwd=REPO,
                         env=os.environ | {"HOMEBOT_HELPER_KEY": str(tmp_path / "key")}, stdout=subprocess.PIPE, text=True)
    try:
        code = next(line for line in p.stdout if line.startswith("homebot://helper")).strip()

        async def go():
            h = hubs.Hub(folder, pretend=True, pairing=Pairing(folder))
            assert h.helper.env() == {} and h.state["helper"] is None
            bad = await h.do({"do": "helper", "code": re.sub("&s=.", "&s=_", code)})
            assert not bad["ok"] and "doesn't know that code" in bad["why"]
            assert (await h.do({"do": "helper", "code": code}))["ok"]
            await asyncio.to_thread(lambda: next(line for line in p.stdout if line.startswith("listening")))
            got = (await h.do({"do": "helper", "test": True}))["test"]
            assert got["ok"] and got["mb_s"] > 1 and (h.state["helper"]["name"], h.state["helper"]["state"]) == ("desk", "ready")
            assert h.helper.env()["HOMEBOT_HELPER"].endswith(f":{port}")
            assert (tmp_path / "key").read_text() not in json.dumps(h.state)
            again = hubs.Hub(folder, pretend=True, pairing=Pairing(folder))  # the robot was switched off and on
            assert again.helper.env() == h.helper.env()
            p.kill(), p.wait()
            assert not (await h.do({"do": "helper", "test": True}))["test"]["ok"] and h.state["helper"]["state"] == "away"
            assert (await h.do({"do": "helper", "forget": True}))["ok"] and h.state["helper"] is None and h.helper.env() == {}

        asyncio.run(go())
    finally:
        p.kill()


def test_alerts_reach_a_locked_phone_through_google(tmp_path):
    """Against a stand-in for Google's servers, which checks the signature as they do."""
    import base64
    import threading
    import urllib.parse
    from functools import partial
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa

    from homebot.app.push import Google, Push

    key = rsa.generate_private_key(65537, 2048)
    got, asked = [], []

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/token":
                head, claims, sign = urllib.parse.parse_qs(body.decode())["assertion"][0].split(".")
                un = lambda t: base64.urlsafe_b64decode(t + "=" * (-len(t) % 4))  # noqa: E731
                key.public_key().verify(un(sign), f"{head}.{claims}".encode(), padding.PKCS1v15(), hashes.SHA256())
                asked.append(json.loads(un(claims)))
                code, out = 200, {"access_token": "pass", "expires_in": 3600}
            else:
                m = json.loads(body)["message"]
                assert self.path == "/v1/projects/p1/messages:send" and self.headers["Authorization"] == "Bearer pass"
                code, out = (404, {"error": {"details": [{"errorCode": "UNREGISTERED"}]}}) if m["token"].startswith("gone") else (200, {})
                got.append(m)
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())

        def log_message(self, *a):
            pass

    web_ = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=web_.serve_forever, daemon=True).start()
    at = f"http://127.0.0.1:{web_.server_port}"
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
    hubs.write(tmp_path / "c" / "server.json", {"project_id": "p1", "client_email": "r@x", "private_key": pem, "token_uri": "http://elsewhere.example"})
    hubs.write(tmp_path / "c" / "app.json", {"projectId": "p1"})
    phones = {"a": 1, "b": 1, "c": 1}
    p = Push(tmp_path, lambda: phones, config=tmp_path / "c", google=partial(Google, sign_in=at + "/token", send=at))
    for id, token in (("a", "a" * 30), ("b", "gone" + "b" * 30), ("c", "c" * 30)):
        p.add(id, token)
    del phones["c"]  # no longer paired
    p.send("note", "Finished", "n")
    p.send("alarm", "There is no clear place for the knife", "k")
    assert p.alerts.flush(5)
    assert [m["token"][0] for m in got] == ["a", "g"] and got[0]["notification"]["body"].startswith("There is no") and got[0]["android"]["priority"] == "HIGH"
    assert asked[0]["iss"] == "r@x" and asked[0]["aud"].startswith("https://oauth2.googleapis.com")
    p.read(["k"])
    assert p.alerts.flush(5) and [m["token"][0] for m in got[2:]] == ["a"]  # the all-clear; the phone without the app is forgotten
    assert len(asked) == 1 and (tmp_path / "push.json").stat().st_mode & 0o077 == 0
    web_.shutdown()
    assert Push(tmp_path, lambda: phones, config=tmp_path / "none").google is None
