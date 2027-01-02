"""The register of things in the home (homebot/home_objects.py)."""

import threading
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pytest

from homebot.home_objects import Home, main, server


class Clock:
    t = 1000.0

    def __call__(self):
        self.t += 1
        return self.t


@pytest.fixture
def home(tmp_path):
    h = Home.open(tmp_path / "home", clock=Clock())
    h.see("counter", (0, 0, 0.45), (2.0, 0.6, 0.9))
    return h


def toaster(h, x=0.5, **k):
    return h.see("toaster", (x, 0.1, 1.0), (0.3, 0.2, 0.2), on="counter-1", **k)


def test_the_same_thing_keeps_its_id_and_another_gets_a_new_one(home):
    a = toaster(home)
    assert a.id == "toaster-1"
    assert toaster(home, 0.6).id == "toaster-1" and home["toaster-1"].sightings == 2
    assert toaster(home, -0.7).id == "toaster-2"
    home.forget("toaster-2")
    assert toaster(home, -0.7).id == "toaster-3"  # an id isn't given out twice
    assert [t.id for t in Home.open(home.folder).on("counter-1")] == ["toaster-1", "toaster-3"]


def test_cups_side_by_side_are_two(home):
    ids = {home.see("cup", (x, 0, 0.95), (0.08, 0.08, 0.1)).id for x in (0, 0.2, 0.4)}
    assert len(ids) == 3
    assert home.see("cup", (0.21, 0.0, 0.95), (0.08, 0.08, 0.1)).id == "cup-2"  # the nearest


def test_one_above_the_other_are_two(home):
    a, b = (home.see("box", (0, 0, z), (0.4, 0.3, 0.2)).id for z in (0.5, 0.9))
    assert a != b


def test_a_new_name_keeps_the_id_and_the_old_name_still_finds_it(home):
    toaster(home)
    home.rename("toaster-1", "  Grill ")
    assert home["toaster-1"].name == "grill" and toaster(home).id == "toaster-1" and len(home) == 2
    assert home.find("toaster") == home.find("grill") == [home["toaster-1"]]


def test_answers_and_what_is_listed(home):
    toaster(home)
    flag = lambda: home.flag("toaster-1", "wipe_counters", "too heavy", "counter-1", 0.05)  # noqa: E731
    assert home.may_move("toaster-1", default="yes") == "yes" and home.may_move("toaster-1") == "ask"
    flag(), flag()
    assert len(home.flags) == 1 and home.flags[0].times == 2
    assert [t.id for t, _ in home.to_review()] == ["toaster-1"]
    home.answer("toaster-1", "may_move")
    assert home.may_move("toaster-1") == "yes" and not home.to_review()
    flag()  # it still couldn't
    assert home.to_review()
    home.answer("toaster-1", "work_around"), flag()
    assert home.may_move("toaster-1", default="yes") == "no" and not home.to_review() and home.summary("wipe_counters") == ""
    home.answer("toaster-1", "this_time")
    assert home.may_move("toaster-1") == "yes"
    home.moved("toaster-1", (0.2, 0.1, 1.0))
    assert home.may_move("toaster-1") == "ask"
    with pytest.raises(ValueError):
        home.answer("toaster-1", "maybe")


def test_a_chore_tells_once(home):
    toaster(home)
    home.flag("toaster-1", "wipe_counters", "2.9 kg", "counter-1", 0.05, code="too_heavy")
    assert home.flagged("toaster-1")[0].code == "too_heavy"
    text = home.summary("wipe_counters")
    assert "toaster-1 on counter-1: too heavy, 2.9 kg" in text and "1 thing." in text
    assert home.summary("wipe_counters") == "" and home.summary("dust_shelves") == ""
    home.flag("toaster-1", "wipe_counters", "too heavy", "counter-1", 0.05)
    assert home.summary("wipe_counters")  # the next time it is in the way


def test_two_chores_at_once_lose_nothing(tmp_path):
    def chore(k):
        h = Home.open(tmp_path)
        for i in range(15):
            h.see("cup", (k, i, 0.5), (0.1, 0.1, 0.1))

    ts = [threading.Thread(target=chore, args=(k,)) for k in range(4)]
    [t.start() for t in ts], [t.join() for t in ts]
    assert len(Home.open(tmp_path)) == 60


def test_what_goes_wrong_changes_nothing(home):
    with pytest.raises(KeyError):
        home.flag("piano-1", "wipe_counters", "too heavy")
    with pytest.raises(ValueError):
        home.see("cup", (0, float("nan"), 0), (1, 1, 1))
    with pytest.raises(Exception):  # noqa: B017, PT011
        home.see("cup", (0, 0, 0), (1, 1, 1), picture="no such file.jpg")
    assert len(home) == len(Home.open(home.folder)) == 1 and not home.flags


def test_page_and_buttons(home, capsys):
    toaster(home, picture=np.zeros((60, 80, 3), np.uint8))
    home.rename("toaster-1", "<script>bad</script>")
    home.set_plan(np.full((40, 60, 3), 255, np.uint8), -1.5, -1, 0.05)
    home.flag("toaster-1", "wipe_counters", "too heavy", "counter-1", 0.05)
    text = home.page(home.folder / "map.html")
    assert "<script>bad" not in text and "data:image/jpeg" in text and "500 cm² not done" in text and "<button" not in text
    s = server(home.folder, 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}/"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        token = opener.open(url).read().decode().split('name="token" value="')[1].split('"')[0]
        post = lambda **k: opener.open(url, urllib.parse.urlencode(k).encode())  # noqa: E731
        for bad in (dict(id="toaster-1", answer="ask"), dict(id="toaster-1", answer="ask", token="x"), dict(id="no-1", answer="ask", token=token)):
            with pytest.raises(urllib.error.HTTPError):
                post(**bad)
        with pytest.raises(urllib.error.HTTPError):
            opener.open(urllib.request.Request(url, headers={"Host": "evil.example"}))
        post(id="toaster-1", answer="work_around", token=token)
    finally:
        s.shutdown(), s.server_close()
    assert Home.open(home.folder)["toaster-1"].answer == "work_around"
    assert main(["list", str(home.folder)]) == 0 and "work_around" in capsys.readouterr().out
    assert main(["answer", str(home.folder), "toaster-1", "ask"]) == 0 and main(["answer", str(home.folder), "no-1", "ask"]) == 1


def test_a_home_saved_under_an_earlier_name(tmp_path):
    """Bowls saved as "cat bowls" are found as "pet bowls", and seeing them again doesn't make a second set."""
    import json

    home = Home.open(tmp_path)
    old = home.see("cat bowls", (1, 2, 0.05), (0.3, 0.2, 0.1)).id
    assert json.loads((tmp_path / "objects.json").read_text())["things"][0]["name"] == "cat bowls"
    home = Home.open(tmp_path)
    assert [t.id for t in home.find("pet bowls")] == [old]
    assert home.see("pet bowls", (1.02, 2, 0.05), (0.3, 0.2, 0.1)).id == old and len(home) == 1
