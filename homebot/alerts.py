"""Messages to the user's phone, through ntfy (https://ntfy.sh, or a server of one's own). Every alert goes through here.

    from homebot import alerts
    alerts.send("alarm", "Holding a knife and can't put it down", key="held_knife")
    alerts.clear("held_knife", "The knife is in the rack")
    alerts.send("needs you", "Wipe the left head camera", key="lens_head_left")
    alerts.delivered("held_knife")      # True once the server has taken the last message with this key

    python -m homebot.alerts new        # make up a topic nobody can guess, and say how to set it
    python -m homebot.alerts test       # send one message to the phone

Two levels. "alarm" (highest priority) is repeated every 5 minutes until it is cleared, and then one message says that it is over. "needs you"
(normal priority) is sent once. The same key again changes that alert instead of adding one; the same text again does nothing.

`send` and `clear` return at once and never raise, so a control loop may call them. A thread sends, and keeps trying without internet. An
alarm that was cleared before it got out is dropped.

NOTHING LEAVES THE COMPUTER unless HOMEBOT_ALERTS=1: until then messages are only kept in `alerts.default().log`, as in simulation and tests.

    HOMEBOT_ALERTS=1                    send for real
    HOMEBOT_NTFY_TOPIC=...              required. On the public server anyone who knows the topic can read along, so it is a password
    HOMEBOT_NTFY_URL=https://...        a server of one's own; default https://ntfy.sh
    HOMEBOT_NTFY_TOKEN=tk_...           its access token, if it wants one

They can also stand in ~/.config/homebot/alerts.env, one per line, and never belong in the repository. Keep texts free of names, addresses and
pictures of the home.
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

PRIORITY = {"alarm": 5, "needs you": 3}
TITLE = {"alarm": "Robot: alarm", "needs you": "Robot: needs you"}
TAG = {"alarm": "rotating_light", "needs you": "wave"}
REPEAT = 300.0  # s between repeats of an alarm
RETRY = (5.0, 60.0)  # s between tries without internet: first, and at most
LONGEST = 1000  # characters; ntfy makes a file of what is much longer
LOG = 1000  # messages remembered
PUBLIC = "ntfy.sh"
CONFIG = Path.home() / ".config/homebot/alerts.env"


def _settings() -> dict:
    out = {}
    try:
        for line in CONFIG.read_text().splitlines():
            k, eq, v = line.partition("=")
            if eq and not k.strip().startswith("#"):
                out[k.strip()] = v.strip().strip("'\"")
    except OSError:
        pass
    return out | {k: v for k, v in os.environ.items() if k.startswith(("HOMEBOT_NTFY", "HOMEBOT_ALERTS"))}


def problem(url: str, topic: str, token: str) -> str | None:
    """Why these settings can't be used, if they can't."""
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        return f"HOMEBOT_NTFY_URL is no web address: {url!r}"
    if not topic:
        return "HOMEBOT_NTFY_TOPIC isn't set (python -m homebot.alerts new)"
    if len(topic) > 64 or not all(c.isascii() and (c.isalnum() or c in "-_") for c in topic):
        return "a topic has at most 64 letters, digits, - and _"
    if u.hostname == PUBLIC and not token and (len(topic) < 20 or len(set(topic)) < 8):
        return "this topic is easy to guess, and on the public server anyone could read along (python -m homebot.alerts new)"
    if token and u.scheme == "http" and not _at_home(u.hostname):
        return "the token would cross the internet unencrypted: use https"
    return None


def _at_home(host: str) -> bool:
    import ipaddress

    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return host == "localhost" or host.endswith((".local", ".lan", ".home.arpa"))


@dataclass
class _Alert:
    level: str
    text: str
    due: float  # when to send it (next)
    version: int = 0  # goes up with every change
    sent: int = -1  # the version the server has last taken
    told: bool = False  # the phone has had any message about this
    over: bool = False
    tries: int = 0


@dataclass
class Alerts:
    """What is going on, and the thread that tells the phone. `post` is what sends one message: (dict) -> None, or raises."""

    post: object = None  # None: only keep a log
    clock: object = time.monotonic
    repeat: float = REPEAT
    log: list = field(default_factory=list)  # (level or "over", key, text), what was sent or would have been
    error: str | None = None  # why the last try failed

    def __post_init__(self):
        self._all: dict[str, _Alert] = {}
        self._more, self._thread = threading.Condition(), None

    # ------------------------------------------------------------------ what the robot calls
    def send(self, level: str, text: str, key: str | None = None) -> None:
        try:
            text = str(text).strip()[:LONGEST]
            if level not in PRIORITY:  # a misspelt level must not lose the message, nor stop the robot
                level = "alarm"
            key = str(key or text)
            with self._more:
                a = self._all.get(key)
                if a and not a.over and (a.level, a.text) == (level, text):
                    return
                new = _Alert(level, text, self.clock())
                if a:
                    new.version, new.told = a.version + 1, a.told and not a.over
                self._all[key] = new
                if len(self._all) > LOG:  # forget the oldest that are done with
                    for k in [k for k, x in self._all.items() if x.due == float("inf")][: LOG // 2]:
                        del self._all[k]
                self._wake()
        except Exception as e:  # noqa: BLE001  (never into the control loop)
            self.error = repr(e)

    def clear(self, key: str, text: str = "It's over") -> None:
        try:
            with self._more:
                a = self._all.get(str(key))
                if a is None or a.over:
                    return
                a.over, a.version, a.tries = True, a.version + 1, 0
                if a.level == "alarm" and a.told:
                    a.text, a.due = str(text).strip()[:LONGEST], self.clock()
                else:  # never got out, or nothing that needs an all-clear
                    a.due, a.sent = float("inf"), a.version
                self._wake()
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)

    def delivered(self, key: str) -> bool:
        a = self._all.get(str(key))
        return a is not None and a.told and a.sent == a.version

    def active(self) -> dict:
        """{key: (level, text)} of what hasn't been cleared."""
        with self._more:
            return {k: (a.level, a.text) for k, a in self._all.items() if not a.over}

    def flush(self, seconds: float = 10.0) -> bool:
        """Wait until everything is out, for a program about to end. Not for the control loop."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            with self._more:
                if all(a.sent == a.version for a in self._all.values()):
                    return True
            time.sleep(0.02)
        return False

    # ------------------------------------------------------------------ the thread
    def _wake(self):
        if self.post is None:  # nothing to wait for
            while self.step() is not None:
                pass
            return
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="alerts", daemon=True)
            self._thread.start()
        self._more.notify_all()

    def _run(self):
        while True:
            try:
                if self.step() is not None:
                    continue
            except Exception as e:  # noqa: BLE001  (the thread has to live)
                self.error = repr(e)
            with self._more:
                due = min((a.due for a in self._all.values()), default=float("inf"))
                self._more.wait(min(max(due - self.clock(), 0.05), 1.0))

    def step(self):
        """Send the most urgent message that is due. Returns its key, or None if nothing was sent."""
        with self._more:
            now = self.clock()
            due = [(-PRIORITY[a.level], a.due, k) for k, a in self._all.items() if a.due <= now]
            if not due:
                return None
            key = min(due)[2]
            a = self._all[key]
            version, kind, text = a.version, "over" if a.over else a.level, a.text
        msg = dict(message=text, title="Robot: all clear" if kind == "over" else TITLE[kind], priority=3 if kind == "over" else PRIORITY[kind],
                   tags=["white_check_mark" if kind == "over" else TAG[kind]])
        ok = True
        if self.post is not None:
            try:
                self.post(msg)
                self.error = None
            except Exception as e:  # noqa: BLE001  (no internet, server down, refused: all the same to the robot)
                ok, self.error = False, f"{type(e).__name__}: {e}"
        with self._more:
            if ok:
                self.log.append((kind, key, text))
                del self.log[:-LOG]
            cur = self._all.get(key)
            if cur is not a:  # replaced while it was being sent
                if ok and cur is not None and not a.over:
                    cur.told = True
                return key if ok else None
            if not ok:
                a.tries += 1
                a.due = self.clock() + min(RETRY[0] * 2 ** min(a.tries - 1, 8), RETRY[1])
                return None
            a.tries = 0
            a.told = True
            if a.version != version:  # cleared while it was being sent: now the phone has to hear that it is over
                if a.over and a.level == "alarm":
                    a.text, a.due, a.sent = "It's over", self.clock(), version
                return key
            a.sent = version
            a.due = self.clock() + self.repeat if kind == "alarm" and self.post is not None else float("inf")
        return key


class _StaysHere(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the token to another server."""

    def redirect_request(self, *a):
        return None


def ntfy(url: str, topic: str, token: str = "", timeout: float = 10.0):
    """A `post` for Alerts that publishes to an ntfy server."""
    head = {"Content-Type": "application/json", "User-Agent": "homebot"} | ({"Authorization": f"Bearer {token}"} if token else {})
    web = urllib.request.build_opener(_StaysHere)

    def post(msg):
        req = urllib.request.Request(url.rstrip("/") + "/", json.dumps({"topic": topic} | msg).encode(), head, method="POST")
        with web.open(req, timeout=timeout) as r:
            r.read(65536)

    return post


_default, _lock = None, threading.Lock()


def default() -> Alerts:
    """The robot's one Alerts, made from the settings when first needed."""
    global _default
    with _lock:
        if _default is None:
            s = _settings()
            _default = Alerts()
            if s.get("HOMEBOT_ALERTS", "0") not in ("", "0"):
                url, topic, token = s.get("HOMEBOT_NTFY_URL") or f"https://{PUBLIC}", s.get("HOMEBOT_NTFY_TOPIC", ""), s.get("HOMEBOT_NTFY_TOKEN", "")
                why = problem(url, topic, token)
                if why:
                    _default.error = why
                    print(f"homebot.alerts: NOT sending to the phone: {why}", file=sys.stderr)
                else:
                    _default.post = ntfy(url, topic, token)
        return _default


def _safely(name, otherwise=None):
    def call(*a, **k):
        try:
            return getattr(default(), name)(*a, **k)
        except Exception as e:  # noqa: BLE001
            print(f"homebot.alerts: {e!r}", file=sys.stderr)
            return otherwise

    call.__doc__ = getattr(Alerts, name).__doc__
    return call


send, clear, delivered, active, flush = (_safely("send"), _safely("clear"), _safely("delivered", False), _safely("active", {}), _safely("flush", False))


def main(argv) -> int:
    if argv[:1] == ["new"]:
        print(f"""HOMEBOT_NTFY_TOPIC=robot-{secrets.token_urlsafe(24)}

Put this line and HOMEBOT_ALERTS=1 in {CONFIG}, outside the repository. In the ntfy app on the phone,
subscribe to the same topic. Anyone who knows it can read the messages and send some of their own.""")
        return 0
    if argv[:1] == ["test"]:
        a = default()
        if a.post is None:
            print(a.error or "Switched off: set HOMEBOT_ALERTS=1")
            return 1
        send("needs you", "This is a test", key="test")
        ok = flush(15)
        print("The server has taken it: look at the phone" if ok else f"It didn't get out: {a.error}")
        return 0 if ok else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
