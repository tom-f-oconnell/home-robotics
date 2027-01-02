"""The link between a running chore and the phone app's hub: pause and resume, and what the robot is doing now.

    HOMEBOT_LINK='{"socket": "/run/.../chore.sock", "home": "FOLDER", "wh": 900}' python -m homebot.run clear_floor ...

The hub (homebot/app) starts a chore as a program of its own with that setting. Without it nothing here runs, and `Controller.step` does exactly
what it did before. With it, every step of the script asks the Link first:

- Pause slows the script's own clock to a stop within DOWN_S, arms and wheels alike, and holds the pose with the hands shut. The chore doesn't
  notice: its next step just comes later. Resume speeds it up again.
- Abort slows down the same way and then raises StopChore out of Controller.step. The chore's program puts down what the hands hold (put_down.py), folds
  the arms and stays where it is until somebody sends it home.
- Where holding still would do harm, the chore says so beforehand (`section`): a tap that runs is shut first, a jug that pours is levelled first and a mop is
  lifted off the floor. Then it holds still.
- About 5 times a second the hub hears where the robot is and what it holds, from what the robot itself believes.

If the hub goes away the chore carries on and looks for it again every second. The app's buttons are NOT an emergency stop: they need this program,
the hub and the Wi-Fi to work. The real stop button goes to the ESP32s (docs/safety.md).
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import socket
import threading
import time

import numpy as np

from .safe_state import HOLD_W, MOVE_W, RESERVE_WH, StopChore

DOWN_S, UP_S = 0.25, 0.5  # s to slow to a stop, and back to full speed
TELL_S = 0.2  # s (simulated) between reports
STEP_M, STEP_RAD = 0.05, np.radians(5)  # a new point of the path
PUSHED_M = 0.10  # m: shoved further than this while paused, it has to look where it is before it goes on
DRIVEN_M, DRIVEN_RAD = 0.03, 0.05  # m, rad: how near it has to be driven back before a paused chore can go on
LONG_PAUSE_S = 600.0  # s with something in the hand, after which the person is told
AWAY_LIFT, AWAY_ARM = 0.10, 0.8  # m/s and rad/s, for getting to where it may hold still
CALL_S = 1.0  # s between tries to reach the hub
AHEAD_S, LOOK_S = 0.3, 0.05  # s: if the base would be too near to a zone this long from now, it brakes; and how often it looks


class Link:
    """One per program. `send` takes a dict for the hub; commands come in through `tell`, from any thread."""

    def __init__(self, send=lambda msg: None, wh: float = 1000.0, real_time: float = 1, chore=None):
        self.send, self.wh, self.real_time, self.chore = send, float(wh), real_time, chore
        self.inbox = queue.SimpleQueue()
        self.pause, self.scale, self.credit = False, 1.0, 0.0
        self.why = None  # why it is paused, if nobody pressed the button
        self.ending = None  # "asked" or "battery": the chore is to end early
        self.phase = None  # "putting down", "standing", "going home", "docked": after the chore itself
        self.go_home = self.quit = False
        self.dock = None  # (x, y, yaw) of the base on its dock
        self._paused_s, self._told_long = 0.0, False
        self.task_step = None  # the step of the task, by its id
        self.names = {}  # root body id -> what a person calls it
        self.ctrl = None
        self._told = -1e9
        self._path_at = None
        self._held_at_pause = self._at_pause = None
        self._lately = []  # what it held at the last few reports: one finger can lose touch for a moment
        self._wall = None
        self.finish = None  # what an Abort lets the chore finish first, in words. See finish_first()
        self.watchers = []  # called with (link, ctrl) at every report
        self.used_hands = False
        self.home = None  # the folder of the home, for app/feed.py
        self.only_stand_by = False  # no chore: the robot is to be driven by hand
        self.called = None  # item of the task -> what a person calls it
        self.zones = None  # app/zones.py, Guard: where the base may never be. Routes keep away from it; this is the second look, just before the wheels
        self._looked = -1e9
        self.drive, self.driven = None, False  # app/drive.py, Driver; whether it was driven by hand since it paused
        self.cameras = None  # app/cameras.py
        self._rolled = 0.0
        self.vacuum, self.asked_vacuum = None, None  # what the hub said of the vacuum's round, and what it was asked
        self.section = None  # Section: what has to happen before it may hold still

    # ------------------------------------------------------------------ from the hub
    def tell(self, msg: dict):
        self.inbox.put(msg)

    def _commands(self, ctrl):
        while True:
            try:
                msg = self.inbox.get_nowait()
            except queue.Empty:
                return
            if msg.get("do") == "vacuum over":
                self.vacuum, self.asked_vacuum = msg["came"], None
                continue
            if msg.get("do") == "drive":  # many a second, so without an answer
                if self.drive is not None and self.may_drive:
                    self.drive.tell(msg["ahead"], msg["turn"])
                continue
            if msg.get("do") == "picture":
                if self.cameras is not None:
                    self.cameras.ask(msg["cam"])
                continue
            ok, why = self._do(msg.get("do"), ctrl)
            self.send({"ack": msg.get("id"), "ok": ok, "why": why})
            self._told = -1e9  # the phone wants to see it at once

    @property
    def may_drive(self) -> bool:
        """By hand, from the phone: only while the chore holds still or is over."""
        return self.phase == "standing" or (self.phase is None and self.pause and self.scale == 0.0 and not (self.section is not None and self.section.moving))

    def _roll(self, ctrl):
        """Drives by hand for one step. Returns whether there was anything to do: afterwards the base has half a second to come to rest."""
        r, d, dt = self.drive, ctrl.d, ctrl.m.opt.timestep
        if r is None or not (r.moving or self._rolled > 0):
            return False
        self._rolled = 0.5 if r.moving else self._rolled - dt
        d.ctrl[self._wheels(ctrl)] = r.speed(self.pose(ctrl), float(d.time), dt, self.zones if hasattr(self.zones, "room") else None) if r.moving else 0.0
        self.driven = True
        self.wh -= (MOVE_W - HOLD_W) * dt / 3600
        ctrl._step(True)
        return True

    def _do(self, what, ctrl):
        if self.drive is not None:
            self.drive.stop()  # whatever was pressed now, it isn't the button for driving
        if what == "pause":
            if not self.pause:
                self.pause, self._held_at_pause, self._at_pause = True, self.held(ctrl), None
                self._paused_s, self._told_long = 0.0, False
                self.driven = False
            return True, ""
        if what == "resume":
            if not self.pause:
                return True, ""
            why = self.may_resume(ctrl)
            if why:
                return False, why
            self.pause, self.why = False, None
            return True, ""
        if what == "abort":
            if self.phase is None and self.ending is None:
                self.end("asked", ctrl)
            self.pause, self.why = False, self.finish and f"{self.finish} first"
            return True, ""
        if what == "dock":
            if self.phase == "putting down":
                return False, "it is still putting things down"
            self.go_home, self.pause, self.why = True, False, None
            return True, ""
        if what == "quit":  # another chore is to start
            self.quit = True
            return True, ""
        if what == "hello":  # the hub has (re)started and wants everything
            self._path_at = None
            for w in self.watchers:
                getattr(w, "again", lambda: None)()
            if self.asked_vacuum:
                self.send({"vacuum": self.asked_vacuum})
            return True, ""
        return False, f"this chore doesn't know how to {what}"

    def end(self, why, ctrl):
        """The chore is to end early. One that looks after itself with a SafeStop is asked, because it knows when stopping would be worse than going on."""
        self.ending = why
        if getattr(ctrl, "safety", None) is not None:
            ctrl.safety.ask = True

    def may_resume(self, ctrl) -> str:
        """Why it shouldn't just go on, or ""."""
        now = [self.held(ctrl), *self._lately[-4:]]
        lost = [s for s, x in (self._held_at_pause or {}).items() if all(h.get(s) != x for h in now)]
        if lost:
            return f"it no longer holds the {self._held_at_pause[lost[0]]}"
        if self._at_pause is not None:
            e = self.pose(ctrl) - self._at_pause
            if self.driven and (np.hypot(*e[:2]) > DRIVEN_M or abs((e[2] + np.pi) % (2 * np.pi) - np.pi) > DRIVEN_RAD):
                return "you drove it away from where it paused. Drive it back there, or end the chore"
            if np.hypot(*e[:2]) > PUSHED_M:
                return "it was pushed while it was paused"
        return ""

    # ------------------------------------------------------------------ inside Controller.step
    def step(self, ctrl, last=True):
        """One step of the script: as many of the simulation as that takes at the speed wanted now."""
        d, dt = ctrl.d, ctrl.m.opt.timestep
        self.ctrl = ctrl
        while True:
            self._commands(ctrl)
            self._report(ctrl)
            if self.cameras is not None:
                self.cameras.look()
            stop = self.ending and not self.finish and self.phase is None and getattr(ctrl, "safety", None) is None
            if self.scale == 0.0 and self.section is not None and (self.section.away is None) == bool(self.pause or stop):
                self.section.step_away(self, ctrl, bool(self.pause or stop))
                continue
            if stop and self.scale == 0.0:
                self.phase, self.pause, self.why, self._told = "putting down", False, None, -1e9
                d.ctrl[self._wheels(ctrl)] = 0.0
                raise StopChore(self.ending)
            if self.zones is not None and not self.pause and not 0 <= d.time - self._looked < LOOK_S:
                self._looked = d.time
                self._look_out(ctrl)
            first = self.section is not None and not self.section.back and not self.section.lift and (self.pause or stop)
            if first and self.why is None:
                self.why = self.section.words
            want = 0.0 if (self.pause or stop) and not first else 1.0
            if self.wh < RESERVE_WH and self.ending is None and self.phase is None and getattr(ctrl, "safety", None) is None:
                self.end("battery", ctrl)  # what is left is for putting things down and driving home
                continue
            if self.scale == want == 1.0:
                self.wh -= MOVE_W * dt / 3600
                if self.section is not None:
                    self.section.note(ctrl)
                return ctrl._step(last)
            self.scale = max(want, self.scale - dt / DOWN_S) if want < self.scale else min(want, self.scale + dt / UP_S)
            if self.scale == 0.0 and self._at_pause is None:
                self._at_pause = self.pose(ctrl)
            wheels = self._wheels(ctrl)
            v = d.ctrl[wheels].copy()
            d.ctrl[wheels] = v * self.scale
            if not (self.may_drive and self._roll(ctrl)):
                ctrl._step(last)
            d.ctrl[wheels] = v
            self.wh -= (MOVE_W if self.scale > 0.05 else HOLD_W) * dt / 3600
            self.credit += self.scale
            if self.scale == 0.0:
                self._wait_for_the_clock(d.time)
                self._long_pause(dt)
            if self.credit >= 1.0:
                self.credit -= 1.0
                if self.section is not None:
                    self.section.note(ctrl)
                return

    def _look_out(self, ctrl):
        """Brakes if the base is on its way into a zone. Half of the zone's margin counts here, so that a route along its edge is left in peace."""
        from .app.zones import MARGIN

        p = self.pose(ctrl)
        v = self.speed(ctrl)
        if np.abs(v).max() < 0.02:
            return
        now = self.zones.room(*p)[0]
        for t in (AHEAD_S / 2, AHEAD_S):
            room, zone = self.zones.room(*(p + v * t))
            if room < -MARGIN[zone["kind"]] / 2 and room < now:  # on its way out of one it may go on
                self._do("pause", ctrl)
                self.why = f"at the edge of \"{zone['name']}\""
                self.alert("needs you", f"Stopped {self.why}", "zone")
                return

    def _long_pause(self, dt):
        """Somebody has forgotten it, perhaps, with a mug in its hand."""
        self._paused_s += dt
        if not self._held_at_pause or self.phase:
            return
        if self._paused_s > LONG_PAUSE_S and not self._told_long:
            self._told_long = True
            self.alert("needs you", f"Paused for {LONG_PAUSE_S / 60:.0f} minutes, and holding the {next(iter(self._held_at_pause.values()))}", "pause")
        if self.wh < RESERVE_WH and not self.ending:
            self.alert("needs you", "The battery is running out while it is paused: it puts down what it holds", "pause")
            self.pause = False
            self.end("battery", self.ctrl)

    def alert_at(self, ctrl, *alert):
        """alert(), for when the chore hasn't moved yet."""
        self.ctrl = ctrl
        self.alert(*alert)

    def alert(self, level, text, key=None):
        p = self._at_pause if self._at_pause is not None else self.pose(self.ctrl)
        self.send({"alert": {"level": level, "text": text, "at": [round(float(v), 2) for v in p[:2]], "key": key}})

    def _wait_for_the_clock(self, t):
        """A paused simulation would otherwise race through hours."""
        now = time.monotonic()
        if self._wall is None or not 0 <= t - self._wall[1] < 1.0:
            self._wall = now, t
        ahead = (t - self._wall[1]) / (self.real_time or 1) - (now - self._wall[0])
        if self.real_time and ahead > 0.005:
            time.sleep(ahead)
        if t - self._wall[1] > 0.5:
            self._wall = None

    @property
    def state(self):
        if self.scale == 0.0:
            if self.section is not None and self.section.moving:
                return "pausing" if self.pause else "aborting" if self.ending else "resuming"
            return "paused" if self.pause else "aborting"
        if self.ending and self.phase is None:
            return "aborting"
        if self.phase and not self.pause and self.scale == 1.0:
            return self.phase
        return "pausing" if self.pause else "resuming" if self.scale < 1.0 else "working"

    def rest(self, ctrl, home):
        """After the chore: stand still, with nothing moving, until somebody sends the robot home (`home()` drives there and says whether it
        arrived) or wants another chore. Only then does the program end."""
        self._told = -1e9
        while not self.quit:
            self._commands(ctrl)
            self._report(ctrl)
            if self.cameras is not None:
                self.cameras.look()
            if self._roll(ctrl):
                self._wait_for_the_clock(ctrl.d.time)
                continue
            if self.go_home:
                self.go_home, self.phase = False, "going home"
                self.phase = "docked" if home() else "standing"
                self._told = -1e9
                self._report(ctrl)
                if self.phase == "docked":
                    return
            if not (_call and _call.is_alive()):
                return
            time.sleep(0.05)

    # ------------------------------------------------------------------ what the robot knows of itself
    def _wheels(self, ctrl):
        if getattr(self, "_w", (None,))[0] is not ctrl.m:
            self._w = ctrl.m, [ctrl.m.actuator(j).id for j in ("base_x", "base_y", "base_yaw")], [int(ctrl.m.joint(j).qposadr[0]) for j in ("base_x", "base_y", "base_yaw")]
        return self._w[1]

    def pose(self, ctrl) -> np.ndarray:
        self._wheels(ctrl)
        return ctrl.d.qpos[self._w[2]].copy()

    def speed(self, ctrl) -> np.ndarray:
        """Of the base, in the home's frame: m/s, m/s, rad/s."""
        return ctrl.d.qvel[[int(ctrl.m.joint(j).dofadr[0]) for j in ("base_x", "base_y", "base_yaw")]]

    def held(self, ctrl) -> dict:
        """{"left": "mug"}: by which fingers touch what."""
        import hands

        H, out = hands.of(ctrl.m), {}
        d, m = ctrl.d, ctrl.m
        loose = H.held(d)
        if loose:
            b = m.geom_bodyid[d.contact.geom[:d.ncon]]
            for side, fingers in H.fingers.items():
                mine = {int(m.body_rootid[y]) for x, y in np.r_[b, b[:, ::-1]].tolist() if x in fingers} & loose
                if mine:
                    out["right" if side == "r" else "left"] = self.name(m, min(mine))
        return out

    def views(self, ctrl) -> list:
        """Which way the cameras for driving look, in the base's own frame: [[x, y, direction, half the angle across, facing forward?], ...], m and rad. The
        head's turns with the head. A rear camera is there only on robots that have one."""
        m, d, out = ctrl.m, ctrl.d, []
        x, y, yaw = self.pose(ctrl)
        c, s = np.cos(yaw), np.sin(yaw)
        wide = {"head_cam": 4 / 3 if os.environ.get("HOMEBOT_HEAD") == "oakd" else 16 / 9, "rear_cam": None}  # width of their pictures (robot/vision/camera.py)
        for i in range(m.ncam):
            n = m.camera(i).name
            if n in wide:
                f, p = -d.cam_xmat[i].reshape(3, 3)[:, 2], d.cam_xpos[i] - [x, y, 0.0]
                half = np.arctan(np.tan(np.radians(m.cam_fovy[i]) / 2) * wide[n]) if wide[n] else np.radians(103) / 2  # the one in docs/safety.md
                a = (np.arctan2(f[1], f[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
                out.append([round(float(c * p[0] + s * p[1]), 2), round(float(c * p[1] - s * p[0]), 2), round(float(a), 2), round(float(half), 3), n != "rear_cam"])
        return out

    def name(self, m, root) -> str:
        return self.names.get(root) or " ".join(w for w in m.body(root).name.split("_") if not w.isdigit())

    def _report(self, ctrl):
        t = float(ctrl.d.time)
        if 0 <= t - self._told < TELL_S:
            return
        self._told = t
        p, held = self.pose(ctrl), self.held(ctrl)
        self._lately = [*self._lately[-9:], held]
        point = [round(float(v), 3) for v in p]
        if held and not self.used_hands:
            self.used_hands = True
            self.send({"event": "hands", "at": point, "t": round(t, 1)})
        if self._path_at is None or np.hypot(*(p[:2] - self._path_at[:2])) > STEP_M or abs((p[2] - self._path_at[2] + np.pi) % (2 * np.pi) - np.pi) > STEP_RAD:
            self._path_at = p
            self.send({"path": [*point, round(t, 1)]})
        self.send({"robot": {"at": point, "state": self.state, "step": self.task_step, "held": held, "wh": round(self.wh, 1), "t": round(t, 1), "why": self.why, "finish": self.finish,
                             "views": self.views(ctrl), "driving": bool(self.drive is not None and self.drive.moving), "blocked": self.drive.why if self.drive is not None and self.drive.asked else None,
                             "can_drive": self.drive is not None and self.may_drive, "cameras": self.cameras.names if self.cameras is not None else {}}})
        for w in self.watchers:
            w(self, ctrl)


class Section:
    """A stretch of a chore in which holding still would do harm. See section()."""

    def __init__(self, words, back=False, lift=0.0, hands=("right", "left")):
        self.words, self.back, self.lift, self.hands = words, back, lift, hands
        self.trace = []  # the arms' targets since it began, for the way back
        self.away = None  # the targets it left, while it holds still somewhere safer
        self.moving = False

    @staticmethod
    def arms(ctrl):
        return [*ctrl.aids["r"], *ctrl.aids["l"]]

    def note(self, ctrl):
        if self.back:
            self.trace.append(ctrl.d.ctrl[self.arms(ctrl)].copy())

    def step_away(self, link, ctrl, away):
        """To where it may hold still, or from there back to where it was."""
        ids, d = self.arms(ctrl), ctrl.d
        if away:
            self.away = d.ctrl[ids].copy()
            if self.back:
                self.way = [self.away, *self.trace[::-1]]
            else:
                up = self.away.copy()
                for h, k in (("right", 0), ("left", len(ctrl.aids["r"]))):
                    if h in self.hands:
                        j = ctrl.jids[h[0]][0]
                        up[k] = max(up[k], min(up[k] + self.lift, ctrl.m.jnt_range[j][1] - 0.005))
                self.way = [self.away + (up - self.away) * t for t in np.linspace(0, 1, 80)]
            way = self.way
        else:
            way = self.way[::-1]
        wheels, dt = link._wheels(ctrl), ctrl.m.opt.timestep
        fast = np.tile(np.r_[AWAY_LIFT, np.full(len(ctrl.aids["r"]) - 1, AWAY_ARM)], 2) * dt  # lift first, on both sides
        self.moving, at = True, d.ctrl[ids].copy()
        link._told = -1e9
        for q in way:
            n = int(np.floor((np.abs(q - at) / fast).max()))
            for k in range(1, n + 1):
                d.ctrl[ids] = at + (q - at) * k / n
                d.ctrl[wheels] = 0.0
                link._commands(ctrl)
                link._report(ctrl)
                ctrl._step(True)
            if n:
                at = q
        d.ctrl[ids] = way[-1]
        self.moving = False
        if not away:
            self.away = None


@contextlib.contextmanager
def section(words, back=False, lift=0.0, hands=("right", "left")):
    """Around a stretch of a skill in which the robot mustn't just stop. On Pause or Abort it first
      - goes on to the end of the stretch, which has to be short: `with section("turning the tap off"):`
      - or with back=True moves the arms back the way they came since it began, as for a jug that pours. The base must stand still in it
      - or with lift=0.06 raises these hands by so much (m), as for a mop on a wet floor.
    After Resume it goes back to where it was. Nothing happens without the phone app."""
    if _link is None or _link.section is not None:
        yield
        return
    _link.section = s = Section(words, back, lift, hands)
    try:
        yield
    finally:
        if _link is not None and _link.section is s:
            _link.section = None
            if _link.why == words:
                _link.why = None


@contextlib.contextmanager
def finish_first(words):
    """Around a stretch that an Abort doesn't cut short, because what the hand holds has one good place to go, like detergent for the washer. Pause holds still
    in it as anywhere. words: "pouring the detergent into the washer"."""
    if _link is None:
        yield
        return
    was, _link.finish = _link.finish, words
    try:
        yield
    finally:
        if _link.why == f"{words} first":
            _link.why = None
        _link.finish = was
    if _link.ending and was is None and _link.phase is None:
        raise StopChore(_link.ending)


class Call(threading.Thread):
    """Keeps the line to the hub open, and never lets the chore wait for it."""

    def __init__(self, link: Link, path: str, hello: dict):
        super().__init__(name="hub", daemon=True)
        self.link, self.path, self.hello = link, path, hello
        self.out = queue.Queue(maxsize=2000)
        self.ended = threading.Event()
        link.send = self.send

    def send(self, msg):
        try:
            self.out.put_nowait(msg)
        except queue.Full:  # nobody is listening: the newest counts
            try:
                self.out.get_nowait()
                self.out.put_nowait(msg)
            except (queue.Empty, queue.Full):
                pass

    def run(self):
        while not self.ended.is_set():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.connect(self.path)
                    s.sendall(json.dumps({"hello": self.hello}).encode() + b"\n")
                    self.link.tell({"do": "hello"})
                    gone = threading.Event()
                    threading.Thread(target=self._listen, args=(s, gone), daemon=True).start()
                    while not gone.is_set():
                        try:
                            msg = self.out.get(timeout=0.2)
                        except queue.Empty:
                            if self.ended.is_set():
                                return
                            continue
                        s.sendall(json.dumps(msg).encode() + b"\n")
            except OSError:
                pass
            self.ended.wait(CALL_S)

    def _listen(self, s, gone):
        try:
            for line in s.makefile("rb"):
                self.link.tell(json.loads(line))
        except (OSError, ValueError):
            pass
        gone.set()

    def finish(self, msg, seconds=3.0):
        """The last word, for a program about to end."""
        self.send(msg)
        end = time.monotonic() + seconds
        while time.monotonic() < end and not self.out.empty():
            time.sleep(0.02)
        self.ended.set()
        self.join(1.0)


_link: Link | None = None
_call: Call | None = None


def current() -> Link | None:
    return _link


def use(link: Link | None):
    """From now on every Controller asks this link; None: no more."""
    global _link
    from . import robot  # noqa: F401  (puts robot/aharobot on the path)
    from aharobot_utils import Controller

    _link = Controller.link = link
    return link


def from_environment(chore: str, **hello) -> Link | None:
    """The link the hub asked for when it started this program, or None."""
    global _call
    asked = os.environ.get("HOMEBOT_LINK")
    if not asked or _link is not None:
        return _link
    asked = json.loads(asked)
    link = use(Link(wh=asked.get("wh", 1000.0), chore=chore))
    link.home, link.only_stand_by = asked.get("home"), bool(asked.get("stand by"))
    _call = Call(link, asked["socket"], {"chore": chore, "pid": os.getpid(), "run": asked.get("run"), **hello})
    _call.start()
    return link


# What the phone shows while a skill runs; others show their own name
WORDS = {"survey_loose": "Looking round", "pick_up": "Picking up the {item}", "put_away": "Putting away the {item}", "restore": "Putting the {item} back",
         "go_to": "Driving to the {place}", "run_vacuum": "Waiting for the vacuum", "plan_put_back": "Planning", "tuck_arms": "Folding its arms",
         "back_away": "Driving back", "look_around": "Looking round", "look_over_room": "Looking round"}


def step(name, skill=None, args=None, count=None):
    """The task's step that begins now. count: (which, of how many), in a loop."""
    if _link is None or skill is None:
        return
    a = {k: str(v).replace("_", " ") for k, v in (args or {}).items()}
    if "item" in a and _link.called:
        a["item"] = _link.called(args["item"]) or a["item"]
    try:
        text = WORDS[skill].format(**a)
    except KeyError:
        text = skill.replace("_", " ").capitalize()
    _link.task_step = text + (f", {count[0]} of {count[1]}" if count else "")


def vacuum(wait, left=tuple) -> dict | None:
    """Has the hub look after the vacuum (app/vacuum.py), and returns what came of it when that is over. None without a hub.
    wait(seconds): has the robot stand there. left() -> [(thing, x, y)] of what still lies on the floor."""
    if _link is None or _call is None:
        return None
    _link.vacuum = None
    _link.asked_vacuum = {"left": [[_link.called and _link.called(n) or n.replace("_", " "), round(float(x), 2), round(float(y), 2)] for n, x, y in left()]}
    _link.send({"vacuum": _link.asked_vacuum})
    while _link.vacuum is None:
        wait(0.5)
    return _link.vacuum


def say(text):
    """What the phone shows as the step."""
    if _link is not None:
        _link.task_step = text


def done(**result):
    """The chore is over. The program may go on, to stand by or drive home."""
    if _link is not None:
        _link.send({"done": result})


def hang_up():
    """The program is about to end."""
    if _call is not None:
        _call.finish({"bye": True})
