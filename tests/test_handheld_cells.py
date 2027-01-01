"""Grip force and friction from load cells (robot/handheld/cells.py), against made-up cells."""
import pytest

from robot.handheld import cells as c


class Board:
    """Serial port of an ESP32 running cells.ino. force(t) is the newtons on the cell at t seconds."""
    SCALE, ZERO = 2100.0, -84000            # counts per newton

    def __init__(self, force, cell=1):
        self.force, self.cell, self.t, self.left = force, cell, 0.0, b"s 12 99 7\r\nrst:0x1 (POWERON_RESET)\r\ncells 5 junk -\r\n"
        self.in_waiting = 1

    def read(self, n):
        out, self.left = self.left, b""
        if not out:
            self.t += 0.1
            v = [b"-", b"-"]
            v[self.cell - 1] = b"%d" % round(self.ZERO + self.SCALE * self.force(self.t))
            out = b"cells %d %s %s\r\n" % (round(self.t * 1000), *v)
            out, self.left = out[:9], out[9:]           # arrives in two pieces
        return out


def bench(tmp_path, force, cell=1):
    said = []
    b = c.Bench(c.Cells(Board(force, cell), cell), tmp_path, say=said.append)
    return b, said


@pytest.mark.parametrize("cell", (1, 2))
@pytest.mark.parametrize("way", (1, -1))
def test_weigh_pinch_and_pull_give_the_true_friction(tmp_path, cell, way):
    b, _ = bench(tmp_path, None, cell)
    board = b.cells.port
    hung = iter((0.0, 2.0 * c.G))

    def ask(_):
        f = way * next(hung)
        board.force = lambda t: f
    b.weigh(2.0, ask)

    def squeeze(_):
        t0 = board.t + 3
        board.force = lambda t: 0 if t < t0 else way * (17.0 - 0.05 * min(t - t0, 20))
    assert b.pinch(20, until=lambda t: t > 15, ask=squeeze) == pytest.approx(16.9, abs=0.1)

    def tug(_):                                         # two pulls that slip at 24 N, one that is let go at 10 N
        t0 = board.t + 3

        def f(t):
            s = t - t0
            for start, top, slips in ((0, 24, True), (10, 24, True), (20, 10, False)):
                if 0 <= s - start < 4:
                    return -way * top * (s - start) / 4
                if 4 <= s - start < 6:
                    return -way * (top * 0.7 if slips else 0)
            return 0
        board.force = f
    got = b.pull(20, bowl=0.4, note="wet", until=lambda t: t > 30, ask=tug)
    assert [s for _, s in got][:2] == [True, True]
    for mu, _ in got[:2]:
        assert mu == pytest.approx((24 + 0.4 * c.G) / (2 * 16.9), rel=0.04)
    assert ("wet", "20") in b.results()


def test_grip_between_measured_settings_and_not_beyond(tmp_path):
    b, _ = bench(tmp_path, lambda t: 0)
    b.s["pinch"] = {"20": 16.0, "40": 34.0}
    assert b.grip(30) == pytest.approx(25) and b.grip(40) == 34 and b.grip(20) == 16
    with pytest.raises(RuntimeError, match="pinch"):
        b.grip(10)


def test_a_sudden_end_is_not_called_a_slide():
    rows = [(k / 10, f) for k, f in enumerate([0, 5, 10, 20, 30, 1, 0, 0, 5, 20, 30, 22, 21, 0])]
    assert [(p[1], p[2]) for p in c.pulls(rows)] == [(30, False), (30, True)]


def test_says_when_nothing_answers(tmp_path):
    with pytest.raises(RuntimeError, match="cell 2"):
        c.Cells(Board(lambda t: 0, cell=1), 2).read(wait=0.05)


def test_delay_of_the_amplifier_is_measured(tmp_path):
    b, said = bench(tmp_path, lambda t: 0)
    b.s["scale"]["1"] = 1 / Board.SCALE
    board, late, sent = b.cells.port, 0.03, []
    presses = [2.5 + 2 * k + 0.0031 * k for k in range(4)]

    def read(n):
        board.t += 0.0125
        out = b""
        for p in presses:
            if p not in sent and board.t >= p:
                sent.append(p)
                out += b"press %d\r\nbutton down\r\n" % round(p * 1000)
        f = 30 * sum(min(1, max(0, (board.t - p) / (2 * late))) for p in presses if board.t < p + 1)
        return out + b"cells %d %d -\r\n" % (round(board.t * 1000), Board.ZERO + Board.SCALE * f)
    board.read = read
    half, usual, worst = b.delay(4, ask=lambda _: None)
    assert half == pytest.approx(late, abs=0.014) and 40 <= usual <= worst < 80
    assert b.s["late"]["1"] == half
