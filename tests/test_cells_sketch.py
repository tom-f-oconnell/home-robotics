"""The ESP32 program that reads the load cells, built for the PC against pretend amplifiers."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from robot.handheld import record as r

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("g++"), reason="needs g++")


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    out = tmp_path_factory.mktemp("sketch") / "cells"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wno-format", f"-I{ROOT}/tests/mock_arduino", f'-DSKETCH="{ROOT}/robot/handheld/cells/cells.ino"',
                    str(ROOT / "tests" / "mock_arduino" / "cells_mock.cpp"), "-o", str(out)], check=True)
    return out


class Silent:
    in_waiting = 0

    def read(self, n):
        import time
        time.sleep(0.01)
        return b""


@pytest.mark.parametrize("first,second,rate", (("a", "a", 285), ("h", "h", 80), ("n", "n", 320), ("n", "-", 320), ("h", "-", 80), ("-", "h", 80)))
def test_reads_either_amplifier(program, first, second, rate):
    text = subprocess.run([str(program), first, second], capture_output=True, check=True).stdout
    board = r.Board(Silent())
    board.take(text, 100.0)
    board.stop()
    cells = np.array([c[1:] for c in board.cells])
    t = cells[:, 0]
    assert 0.85 * rate < (len(t) - 1) / (t[-1] - t[0]) < 1.05 * rate
    for k, kind in enumerate((first, second)):
        if kind == "-":
            assert np.isnan(cells[:, k + 1]).all()
        else:                                           # the right value, sign included, at the right time
            assert np.abs(cells[:, k + 1] * (-1) ** k - 1000 * t).max() < 12
    light = np.array([x[1:] for x in board.light])
    assert light[:, 1].tolist() == [1, 0, 1, 0, 1, 0, 1, 0]
    assert np.diff(light[:, 0]) == pytest.approx([0.2, 0.3, 0.5, 0.2, 0.2, 0.5, 0.3], abs=0.02)
    assert board.presses == 1 and [p[1] for p in board.touches] == pytest.approx([3.0], abs=0.01)
    assert (b"amplifiers nau7802" in text) == (first == "n") and (b"amplifiers ads1220 ads1220" in text) == (first == "a")
