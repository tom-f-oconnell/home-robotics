"""Recording and lining up camera, load cells and servo (robot/handheld/record.py, align.py), on made-up recordings with known delays."""
import json

import numpy as np
import pytest

from robot.handheld import align as a
from robot.handheld import record as r

PATTERN = np.array([0.2, 0.3, 0.5, 0.2, 0.2, 0.5, 0.3])


class Port:
    """What cells.ino would send, without waiting."""
    in_waiting = 0
    wrote = b""

    def read(self, n):
        import time
        time.sleep(0.005)
        return b""

    def write(self, b):
        self.wrote += b


def make(folder, rng, rate=80, cam_late=0.07, servo_late=0.02, slip=14.0, let_go=20.0, exposure=0.02):
    """A take of 26 s: blink, three squeezes of cell 1, then cell 2 pulls until a slip at `slip`, and a second pull that the trigger ends."""
    now = [1000.0]
    board = r.Board(Port(), clock=lambda: now[0])
    (folder / "cells.json").write_text(json.dumps({"scale": {"1": 0.001, "2": 0.001}, "pinch": {}}))
    take = r.Take(folder, 20, board, clock=lambda: now[0], wait=lambda s: None)
    assert board.port.wrote == b"b"
    t0, on_board = now[0], 1000.0 - 37.5                    # the board's clock started 37.5 s after the PC's zero

    def squeeze(t):
        return 20.0 * sum(np.clip((t - s) / 0.06, 0, 1) - np.clip((t - s - 0.4) / 0.06, 0, 1) for s in (4.0, 5.1, 6.4)) + 20.0 * ((t > 9) & (t < let_go))

    def block(t):
        return squeeze(t) * (t < 8)

    def pull(t):
        up = np.clip((t - 10) * 6, 0, None)
        first = np.where(t < slip, up, np.where(t < slip + 0.04, up, 14.0)) * (t < slip + 1.5)
        return first + np.where((t > 17) & (t < let_go), (t - 17) * 8, 0)
    lines = []
    fine = np.arange(0, 26, 0.001)
    settle = 4.0 / rate
    for k, t in enumerate(np.arange(0.01, 26, 1 / rate)):
        w = np.linspace(t - settle, t, 40)
        v = [round(float(f(w).mean()) * 1000 + 5000 + rng.normal(0, 30)) for f in (block, pull)]
        lines.append((t, f"cells {round((t + t0 - on_board) * 1000)} {v[0]} {v[1]}\r\n"))
    ons = []
    for start in (0.05, 23.0):
        for k, t in enumerate(start + np.r_[0, np.cumsum(PATTERN)]):
            ons.append((t, int(k % 2 == 0 and k < 7)))
            lines.append((t, f"light {round((t + t0 - on_board) * 1000)} {ons[-1][1]}\r\n"))
    for t, line in sorted(lines):
        board.take(line.encode(), t0 + t + 0.002 + rng.exponential(0.003))
    for t in np.arange(0, 22.9, 0.02):
        late = t - servo_late
        grip = squeeze(late)
        goal = 120.0 if late > let_go else -10.0 if grip > 0 else 50.0
        take.add(dict(time=t0 + t, opening_mm=30.0, goal_mm=goal, force_n=float(grip) + rng.normal(0, .4), trigger=0.0, amps=0.1), "bowl A" if t == 0 else "")
    # pictures: a bright patch in a corner for the light, and a textured thing that moves 12 px at the slip
    import cv2
    tex = cv2.GaussianBlur(rng.integers(0, 255, (260, 320), np.uint8), (0, 0), 3)
    tex = cv2.normalize(tex, None, 40, 200, cv2.NORM_MINMAX)
    ot, ov = np.array([o[0] for o in ons]), np.array([o[1] for o in ons], float)
    seen = fine[::33] + 0.0
    for t in seen:
        img = np.full((240, 320), 70.0)
        shift = 12 * np.clip((t - slip) / 0.1, 0, 1)
        img[80:210, 100:220] = tex[int(round(shift)) + 10:int(round(shift)) + 140, 60:180]
        img[10:26, 280:300] += 150 * a.step_at(np.array([t]), ot, ov, exposure)[0]
        img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        take.frame(t0 + t + cam_late + rng.exponential(0.004), np.repeat(img[:, :, None], 3, 2))
    take.close()
    board.stop()
    return take.path


@pytest.mark.parametrize("rate,cam,servo", ((80, 0.07, 0.02), (80, 0.18, 0.0), (10, 0.07, 0.02)))
def test_delays_and_slips_are_found(tmp_path, rate, cam, servo):
    folder = make(tmp_path, np.random.default_rng(rate), rate, cam, servo)
    clock, marks = a.align(folder, say=lambda *_: None)
    fast = rate == 80
    assert clock["camera_late_s"] == pytest.approx(cam + 0.004, abs=0.015)
    assert abs(clock["camera_ends_differ_s"]) < 0.02
    assert clock["servo_late_s"] == pytest.approx(servo, abs=0.02 if fast else 0.08)
    both = [m for m in marks if m["by"] == "force and picture"]
    assert len(both) == 1 and both[0]["t"] == pytest.approx(14.0, abs=0.05 if fast else 0.3)
    if fast:
        assert both[0]["picture_t"] == pytest.approx(14.0, abs=0.06)
        assert len(marks) == 1                          # letting go with the trigger, and the squeezes, aren't slips
    data = json.loads((folder / "attempt.json").read_text())
    assert [n["what"] for n in data["notes"]].count("likely slip") == len(marks) and (folder / "aligned.png").exists()


def test_practice_tools_read_the_recording(tmp_path):
    from homebot.practice import record
    folder = make(tmp_path, np.random.default_rng(0))
    got = [x for x in record.attempts(tmp_path)]
    assert len(got) == 1
    z = np.load(folder / "traces.npz")
    assert {"t", "names", "measured", "commanded", "effort", "video_t"} <= set(z.files) and len(z["t"]) == len(z["measured"])
    assert record.usage(tmp_path)
