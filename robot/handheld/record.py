"""Records the handheld gripper's servo, load cells and wrist camera together, as one attempt in the practice sessions' format.

    python -m robot.handheld.gripper --port /dev/ttyUSB0 run --force 20 --cells /dev/ttyUSB1 --camera 0

Each recording is a folder <out>/<day>/<time>/ with attempt.json, traces.npz and wrist.mp4, as homebot/practice/record.py describes.
traces.npz also has cells_t and cells (N, or raw numbers before `cells weigh`), cells_rate, and light_t and light. All times are seconds on
the PC's clock from the start, as they arrived; align.py works out how late each one is. The light blinks at both ends, for that.
"""
import json
import threading
import time
from pathlib import Path

import numpy as np

BLINK = 2.2                     # s, cells.ino's pattern
SIZE, FPS = (640, 480), 30


class Board:
    """The ESP32 running cells.ino, read in the background."""

    def __init__(self, port, clock=time.time):
        self.port, self.clock, self.text = port, clock, b""
        self.cells, self.light, self.touches, self.presses, self.going = [], [], [], 0, True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.going:
            try:
                got = self.port.read(max(1, self.port.in_waiting))
            except Exception:
                break
            self.take(got, self.clock())

    def take(self, got, now):
        *lines, self.text = (self.text + got).split(b"\n")
        self.text = self.text[-200:]
        for line in lines:
            w = line.split()
            try:
                if len(w) == 4 and w[0] == b"cells":
                    v = [float("nan") if x == b"-" else int(x) for x in w[2:]]
                    with self.lock:
                        self.cells.append((now, int(w[1]) / 1000, *v))
                elif len(w) == 3 and w[0] == b"light":
                    with self.lock:
                        self.light.append((now, int(w[1]) / 1000, int(w[2])))
                elif len(w) == 2 and w[0] == b"press":
                    with self.lock:
                        self.touches.append((now, int(w[1]) / 1000))
                elif line.strip() == b"button down":
                    with self.lock:
                        self.presses += 1
            except ValueError:
                pass

    def pressed(self):
        with self.lock:
            n, self.presses = self.presses, 0
        return n > 0

    def blink(self):
        self.port.write(b"b")

    def since(self, t):
        with self.lock:
            return [r for r in self.cells if r[0] >= t], [r for r in self.light if r[0] >= t]

    def forget(self):
        with self.lock:
            self.cells, self.light = self.cells[-5:], []

    def stop(self):
        self.going = False
        self.thread.join(1)


class Camera:
    """Keeps reading the camera, so that a frame's time is when it arrived and not when somebody asked."""

    def __init__(self, which, clock=time.time):
        import cv2
        self.cap = cv2.VideoCapture(int(which) if str(which).isdigit() else str(which))
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
        self.cap.set(cv2.CAP_PROP_FPS, FPS)
        if not self.cap.isOpened():
            raise RuntimeError(f"no camera at {which}")
        self.clock, self.sink, self.going = clock, None, True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.going:
            if not self.cap.grab():
                time.sleep(0.01)
                continue
            now, sink = self.clock(), self.sink
            if sink:
                ok, img = self.cap.retrieve()
                if ok:
                    sink(now, img[:, :, ::-1])

    def stop(self):
        self.going = False
        self.thread.join(1)
        self.cap.release()


def to_pc(rows):
    """Arrival times of (arrival, board seconds, ...) rows, smoothed: the board's clock plus the smallest delay seen."""
    a, b = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    return b + (a - b).min()


class Take:
    """One recording. Used like gripper.Recording."""

    def __init__(self, folder, force, board, camera=None, clock=time.time, wait=time.sleep):
        stem, k = time.strftime("%H%M%S"), 0
        day = Path(folder) / time.strftime("handheld_%Y%m%d")
        while (day / (stem + (f"_{k}" if k else ""))).exists():
            k += 1
        self.path = day / (stem + (f"_{k}" if k else ""))
        self.path.mkdir(parents=True)
        self.board, self.camera, self.wait, self.force = board, camera, wait, force
        self.rows, self.notes, self.video_t, self.video = [], [], [], None
        known = Path(folder) / "cells.json"
        known = json.loads(known.read_text()) if known.exists() else {}
        self.scale, self.late = known.get("scale", {}), known.get("late", {})
        board.forget()
        self.t0 = clock()
        if camera:
            camera.sink = self.frame
        board.blink()

    def frame(self, now, img):
        import imageio.v2 as imageio
        if self.video is None:
            self.video = imageio.get_writer(self.path / "wrist.mp4", fps=FPS, macro_block_size=8, quality=8)
        self.video.append_data(np.ascontiguousarray(img))
        self.video_t.append(now - self.t0)

    def add(self, row, note=""):
        self.rows.append(row)
        if note:
            self.notes.append(dict(t=round(row["time"] - self.t0, 3), what=note))

    def close(self):
        from homebot.practice.record import code_version, write_json
        self.board.blink()
        self.wait(BLINK + 0.5)
        if self.camera:
            self.camera.sink = None
            self.wait(0.1)
        if self.video:
            self.video.close()
        cells, light = self.board.since(self.t0)
        out = dict(names=np.array(["gripper"]), video_t=np.array(self.video_t))
        out |= dict(t=np.array([r["time"] - self.t0 for r in self.rows]), measured=np.array([[r["opening_mm"] / 1000] for r in self.rows]),
                    commanded=np.array([[r["goal_mm"] / 1000] for r in self.rows]), effort=np.array([[r["force_n"]] for r in self.rows]),
                    trigger=np.array([r["trigger"] for r in self.rows]), amps=np.array([r["amps"] for r in self.rows]))
        weighed = []
        if cells:
            pc = to_pc(cells + light)
            v = np.array([r[2:] for r in cells], float)
            for k in (0, 1):
                s = self.scale.get(str(k + 1))
                weighed.append(bool(s))
                if s:
                    v[:, k] = (v[:, k] - np.nanmedian(v[:10, k])) * s if np.isfinite(v[:10, k]).any() else np.nan
            out |= dict(cells_t=pc[:len(cells)] - self.t0, cells=v, cells_rate=1 / np.median(np.diff([r[1] for r in cells])) if len(cells) > 2 else 0.0,
                        light_t=pc[len(cells):] - self.t0, light=np.array([r[2] for r in light]))
        np.savez_compressed(self.path / "traces.npz", **out)
        write_json(self.path / "attempt.json", dict(
            id=f"{self.path.parent.name}/{self.path.name}", task="handheld", robot="handheld", code=code_version(), set_force_n=self.force, cells_in_newtons=weighed, cells_late_s=[self.late.get(k) for k in "12"],
            stages=[], notes=self.notes, stills=[], outcome="recorded", flags=[], seconds=round(float(out["t"][-1]), 2) if self.rows else 0,
            bytes=sum(f.stat().st_size for f in self.path.iterdir())))


def maker(board, camera):
    return lambda folder, force: Take(folder, force, board, camera)
