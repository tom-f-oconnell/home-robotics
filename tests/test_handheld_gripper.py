"""The handheld gripper's program against a simulated pair of servos that speaks the real protocol."""
import csv

import pytest

from robot.handheld import gripper as g
from robot.handheld import servo as sv


class FakeServos:
    """Serial port with two STS servos behind it. The gripper's closes on a thing `thick` mm wide."""

    def __init__(self, ids=(1, 2), thick=0.0, sign=1, noise=b""):
        self.mem = {i: bytearray(80) for i in ids}
        self.out, self.thick, self.sign, self.noise, self.lose = b"", thick, sign, noise, 0
        self.pos = {i: 300.0 for i in ids}
        self.zero = {i: 0.0 for i in ids}
        for m in self.mem.values():
            m[62], m[63] = 120, 30
        self.max_push = 0.0

    def reset_input_buffer(self):
        self.out = b""

    def read(self, n):
        got, self.out = self.out[:n], self.out[n:]
        return got

    def write(self, p):
        assert p[:2] == b"\xff\xff" and ~sum(p[2:-1]) & 0xFF == p[-1] and p[3] == len(p) - 4
        i, op, body = p[2], p[4], p[5:-1]
        if self.lose:
            self.lose -= 1
            return
        if i not in self.mem:
            return
        m, data = self.mem[i], b""
        if op == sv.READ:
            self.refresh(i)
            data = bytes(m[body[0]:body[0] + body[1]])
        elif op == sv.WRITE:
            m[body[0]:body[0] + len(body) - 1] = body[1:]
            if body[0] == sv.TORQUE_ON and body[1] == 128:
                self.zero[i] = 2048 - self.pos[i]
            if body[0] == sv.ID:
                self.mem[body[1]] = self.mem.pop(i)
                self.pos[body[1]], self.zero[body[1]] = self.pos.pop(i), self.zero.pop(i)
        rest = [i, len(data) + 2, 0, *data]
        self.out += self.noise + bytes([0xFF, 0xFF, *rest, ~sum(rest) & 0xFF])

    def word(self, i, a):
        return self.mem[i][a] | self.mem[i][a + 1] << 8

    def set_mm(self, mm):           # the fingers' real opening; closed is step 100 of the motor
        self.pos[1] = 100 + self.sign * mm / g.mm_per_step("stock")

    def mm(self):
        return self.sign * (self.pos[1] - 100) * g.mm_per_step("stock")

    def refresh(self, i):
        m, load = self.mem[i], 0
        if i == 1 and m[sv.TORQUE_ON] == 1:
            want = sv.signed(self.word(1, sv.GOAL)) - self.zero[1]
            self.pos[1] += max(-60, min(60, want - self.pos[1]))
            if self.mm() < self.thick:                      # pushed against the thing
                self.set_mm(self.thick)
                short = (want - self.pos[1])
                load = min(abs(short) * 4, self.word(1, sv.TORQUE_LIMIT))
                self.max_push = max(self.max_push, load / 1000)
                load |= 1024 if short < 0 else 0
        m[56:58] = sv.coded(round(self.pos[i] + self.zero[i])).to_bytes(2, "little")
        m[60:62] = int(load).to_bytes(2, "little")


def made(**k):
    """A pair of servos after set-up, and its settings."""
    f = FakeServos(**k)
    hands = iter([lambda: (f.set_mm(60), f.pos.update({2: 3900})), lambda: f.set_mm(0), lambda: f.set_mm(120),
                  lambda: None, lambda: f.pos.update({2: 3900 + 330})])
    s = g.set_up(sv.Bus(f), "stock", ask=lambda _: next(hands)(), say=lambda *_: None)
    f.pos[2] = 3900
    return f, s


class Clock:
    t = 100.0

    def __call__(self):
        self.t += 0.02
        return self.t


@pytest.mark.parametrize("sign", (1, -1))
def test_set_up_keeps_clear_of_zero(sign):
    _, s = made(sign=sign)
    assert abs(s["open"] - s["closed"]) == pytest.approx(120 / g.mm_per_step("stock"), abs=2)
    assert s["squeezed"] - s["released"] == 330
    assert all(0 < s[k] < 4095 for k in ("open", "closed", "released", "squeezed"))


@pytest.mark.parametrize("sign", (1, -1))
def test_trigger_closes_and_grips_no_harder_than_asked(sign):
    f, s = made(thick=5.0, sign=sign)
    grip = g.Gripper(sv.Bus(f), s, force=20, clock=Clock())
    grip.start()
    for _ in range(50):
        row = grip.step()
    assert row["opening_mm"] == pytest.approx(120, abs=1)
    f.pos[2] = 3900 + 165
    for _ in range(50):
        row = grip.step()
    assert row["opening_mm"] == pytest.approx(55, abs=2)        # half a squeeze
    f.pos[2] = 3900 + 330
    for _ in range(80):
        row = grip.step()
    assert row["opening_mm"] == pytest.approx(5, abs=0.5)
    assert row["force_n"] == pytest.approx(20, abs=0.5)
    assert f.max_push <= g.force_to_share(20) + 0.001
    f.mem[1][63] = 70                                           # hot: half the force
    grip.step()
    assert grip.step()["force_n"] == pytest.approx(10, abs=0.5)


def test_high_force_lasts_only_briefly_and_comes_back_after_letting_go():
    f, s = made(thick=5.0)
    clock = Clock()
    grip = g.Gripper(sv.Bus(f), s, force=40, clock=clock)
    grip.start()
    f.pos[2] = 3900 + 330
    for _ in range(100):
        row = grip.step()
    assert row["force_n"] == pytest.approx(40, abs=1)           # 2 s in: a door takes a few seconds
    for _ in range(int(g.BRIEF / 0.02) + 10):
        row = grip.step()
    assert row["tired"] and row["force_n"] == pytest.approx(g.STEADY, abs=1)
    f.pos[2] = 3900
    for _ in range(60):
        row = grip.step()
    assert not row["tired"]
    f.pos[2] = 3900 + 330
    for _ in range(100):
        row = grip.step()
    assert row["force_n"] == pytest.approx(40, abs=1)


def test_refuses_to_start_when_unsafe():
    f, s = made()
    with pytest.raises(ValueError):
        g.Gripper(sv.Bus(f), s, force=60)
    grip = g.Gripper(sv.Bus(f), s)
    f.pos[2] = 3900 + 200
    with pytest.raises(RuntimeError, match="trigger"):
        grip.start()
    f.pos[2] = 3900
    f.mem[1][62] = 74
    with pytest.raises(RuntimeError, match="12 V"):
        grip.start()
    assert f.mem[1][sv.TORQUE_ON] == 0


def test_noise_lost_answers_and_numbers():
    f = FakeServos(ids=(1,), noise=b"\xff\x00")
    bus = sv.Bus(f)
    f.lose = 2
    assert bus.position(1) == 300
    bus.renumber(1, 2)
    assert bus.ping(2) and not bus.ping(1)
    with pytest.raises(sv.NoAnswer):
        bus.position(1)


def test_records_with_notes_and_switches_off(tmp_path):
    f, s = made()
    typed = iter([None, "", None, "bowl A, wet", None, "", "", None])
    left = [12]

    def until():
        left[0] -= 1
        return left[0] < 0
    paths = g.loop(g.Gripper(sv.Bus(f), s, 20), g.Button(None), tmp_path, 20, lines=lambda: next(typed, None),
                   sleep=lambda _: None, say=lambda *_: None, until=until)
    assert len(paths) == 2 and len(set(paths)) == 2
    rows = list(csv.DictReader(open(paths[0])))
    assert len(rows) == 4 and [r["note"] for r in rows].count("bowl A, wet") == 1
    assert f.mem[1][sv.TORQUE_ON] == 0


def test_a_dead_cable_ends_the_run(tmp_path):
    f, s = made()
    grip = g.Gripper(sv.Bus(f), s, 20)
    grip.start()
    f.lose = 10 ** 9
    with pytest.raises(sv.NoAnswer):
        g.loop(grip, g.Button(None), tmp_path, 20, lines=lambda: None, sleep=lambda _: None, say=lambda *_: None)


def test_button_ignores_the_boards_own_text():
    class Port:
        text = b""
        in_waiting = property(lambda self: len(self.text))

        def read(self, n):
            got, self.text = self.text[:n], self.text[n:]
            return got
    p = Port()
    b = g.Button(p)
    p.text = b"rst:0x1 (POWERON_RESET),boot:0x13\r\nbutton do"
    assert not b.pressed()
    p.text = b"wn\r\n"
    assert b.pressed()
    p.text = b"button up\r\n"
    assert not b.pressed()
