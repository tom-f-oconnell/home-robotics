"""homebot/alerts.py against a stand-in for an ntfy server on this computer. Nothing goes out."""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from homebot import alerts  # noqa: E402
from homebot.alerts import Alerts, ntfy, problem  # noqa: E402


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture
def server():
    got = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append((self.path, self.headers.get("Authorization"), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass

    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", got
    s.shutdown()


def by_hand(post):
    """Alerts whose thread never runs: the test calls step()."""
    a = Alerts(post, Clock())
    a._wake = lambda: None
    return a


def test_reaches_an_ntfy_server(server):
    url, got = server
    a = Alerts(ntfy(url, "a-topic", "tk_secret"))
    a.send("alarm", "Holding a knife", key="k")
    assert a.flush(5) and a.delivered("k")
    a.clear("k")
    assert a.flush(5)
    (path, auth, first), (_, _, last) = got
    assert path == "/" and auth == "Bearer tk_secret"
    assert first["topic"] == "a-topic" and first["priority"] == 5 and first["message"] == "Holding a knife"
    assert last["priority"] == 3 and "over" in last["message"]


def test_an_alarm_repeats_until_cleared_and_a_plain_message_does_not():
    out = []
    a = by_hand(out.append)
    a.send("alarm", "stuck", key="s")
    a.send("needs you", "one plate left out", key="p")
    for t in (0, 0, 299, 301, 302, 602):
        a.clock.t = t
        a.step()
    assert [m["message"] for m in out] == ["stuck", "one plate left out", "stuck", "stuck"]
    a.clear("s", "free again")
    a.clear("p")
    while a.step():
        pass
    a.clock.t = 5000
    assert a.step() is None
    assert [m["message"] for m in out][4:] == ["free again"]


def test_same_key_changes_the_alert():
    out = []
    a = by_hand(out.append)
    for text in ("a", "a", "b"):
        a.send("alarm", text, key="k")
        a.step()
    assert [m["message"] for m in out] == ["a", "b"] and len(a.active()) == 1


def test_without_internet_it_tries_again_and_drops_what_was_cleared():
    out, up = [], [False]

    def post(m):
        if not up[0]:
            raise OSError("no internet")
        out.append(m["message"])

    a = by_hand(post)
    a.send("alarm", "gone before the net is back", key="x")
    a.send("needs you", "still true", key="y")
    for t in range(0, 300, 5):
        a.clock.t = t
        a.step()
    assert not a.delivered("x") and "no internet" in a.error
    a.clear("x")
    up[0] = True
    for t in range(300, 500, 5):
        a.clock.t = t
        a.step()
    assert out == ["still true"] and a.delivered("y") and not a.delivered("x")


def test_cleared_while_it_was_being_sent():
    out = []
    a = by_hand(None)

    def post(m):
        out.append(m["message"])
        if len(out) == 1:
            a.clear("k")

    a.post = post
    a.send("alarm", "stuck", key="k")
    while a.step():
        pass
    assert out == ["stuck", "It's over"]


def test_send_returns_at_once_and_never_raises():
    a = Alerts(lambda m: time.sleep(2))
    t = time.monotonic()
    a.send("alarm", "x")
    a.send("nonsense", None)
    a.clear("never sent")
    assert time.monotonic() - t < 0.5
    assert all(level == "alarm" for level, _ in a.active().values())


def test_off_unless_switched_on(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(alerts, "CONFIG", tmp_path / "none")
    monkeypatch.setattr(alerts, "_default", None)
    monkeypatch.delenv("HOMEBOT_ALERTS", raising=False)
    monkeypatch.setenv("HOMEBOT_NTFY_TOPIC", "robot-abcdefghijklmnopqrst")
    alerts.send("alarm", "only noted", key="k")
    assert alerts.default().post is None and alerts.default().log == [("alarm", "k", "only noted")]
    # switched on with a topic anyone could guess: says so and doesn't send
    monkeypatch.setattr(alerts, "_default", None)
    monkeypatch.setenv("HOMEBOT_ALERTS", "1")
    monkeypatch.setenv("HOMEBOT_NTFY_TOPIC", "robot")
    alerts.send("alarm", "x")
    assert alerts.default().post is None and "easy to guess" in capsys.readouterr().err


def test_settings_are_checked():
    good = "robot-Zk3v9QpL0aXw7TnB2cYd"
    assert problem("https://ntfy.sh", good, "") is None
    assert problem("https://ntfy.sh", "robot", "") and problem("https://ntfy.sh", "", "")
    assert problem("https://alerts.example", "robot", "tk_x") is None
    assert problem("http://alerts.example", good, "tk_x")  # the token in the clear
    assert problem("http://192.168.1.5", "robot", "tk_x") is None
