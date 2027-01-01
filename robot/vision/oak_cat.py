"""The OAK-D watches for the cat with its own chip, and works out depth beside it. Run this file to see how well a real one does.
On a Raspberry Pi, robot/compute/setup_pi.sh installs what it needs. On another computer:

    python3 -m venv ~/oak && . ~/oak/bin/activate          # Windows: python -m venv oak, then oak\\Scripts\\activate
    pip install depthai opencv-python numpy
    # Linux only, once: lets you use the camera without being root, then unplug it and plug it in again
    echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
    sudo udevadm control --reload-rules && sudo udevadm trigger
    python robot/vision/oak_cat.py                         # speed and delay, 2 minutes, then a minute of looking for the cat

Plug the camera into a blue (USB 3) port, and its own power supply too. The detector (YOLOv6-nano) is downloaded once, 10 to 20 MB, so the computer needs the
internet the first time. Pictures with what it found go to oak_cat_pictures/, stay on your computer, and aren't needed by anyone.
Send back only the last line.

On the robot: cam = OakCat(); cam.start(); then cam.boxes() for homebot/cat_detector.BoxEyes, and cam.send("rear", picture) for the base's own
cameras, whose pictures the same detector goes through.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

NET = (512, 288)  # the largest ready-made YOLOv6-nano for this camera's chip
MODEL = "luxonis/yolov6-nano:r2-coco-512x288"
SCORE = 0.25
ANIMALS = {"cat", "dog", "bear", "sheep", "cow", "horse", "teddy bear"}  # what such detectors call a cat they aren't sure of
ZOOM = 2.0  # how much larger things are in the second picture of each look, a quarter of the first: where the cat was last, or each corner in turn
CORNERS = ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))
OTHERS = 1_000_000  # pictures from camera k of the robot carry the numbers k * OTHERS and up


class Zoom:
    """Where the second picture is taken from the first: round the cat, or round each corner in turn while it isn't seen."""

    def __init__(self):
        self.k, self.at, self.left = 0, None, 0

    def next(self):
        """Left, top, right, bottom as shares of the whole picture."""
        if self.at is not None and self.left > 0:
            self.left -= 1
            c = self.at
        else:
            c = CORNERS[self.k % 4]
            self.k += 1
        half = 0.5 / ZOOM
        u, v = np.clip(c, half, 1 - half)
        return float(u - half), float(v - half), float(u + half), float(v + half)

    def saw(self, uv, looks=5):
        """It is there: stay with it for this many looks."""
        self.at, self.left = ((uv[0] + uv[2]) / 2, (uv[1] + uv[3]) / 2), looks


class OakCat:
    """depth: None, "400" (640 x 400, for the cat and for driving) or "800" (1280 x 800 from 40 cm on, for finding dishes).
    zoom: look twice at each picture, whole and a quarter of it twice as large, because a cat 3 m away is only 40 pixels wide in the whole one.
    The computer cuts that quarter out. pictures: keep the newest picture in .rgb."""

    def __init__(self, fps=10.0, depth="400", others=(), pictures=False, zoom=True, shaves=None):
        self.fps, self.depth, self.others, self.pictures, self.shaves = fps, depth, (*(("zoom",) if zoom else ()), *others), pictures, shaves
        self.zoom, self.tiles = Zoom() if zoom else None, {}
        self.newest = {}  # camera -> (list of (label, score, (left, top, right, bottom) as shares)), time of the picture, time it arrived)
        self.z = self.rgb = None
        self.log = []  # (camera, s from the end of the exposure to the answer, time it arrived)
        self.exposure = []  # s
        self.n = dict.fromkeys(self.others, 0)

    def start(self):
        import depthai as dai

        self.dai, D = dai, dai.node
        p = self.p = dai.Pipeline()
        cam = p.create(D.Camera).build(dai.CameraBoardSocket.CAM_A)
        view = cam.requestOutput(NET, dai.ImgFrame.Type.BGR888p, fps=self.fps)  # the full width; top and bottom of the 4:3 picture are left out
        net = p.create(D.DetectionNetwork).build(view, dai.NNArchive(dai.getModelFromZoo(dai.NNModelDescription(MODEL, platform="RVC2"))), SCORE)
        net.input.setBlocking(False)
        if self.shaves:
            net.setNumShavesPerInferenceThread(self.shaves)
        self.names = net.getClasses()
        self.q = net.out.createOutputQueue(maxSize=8, blocking=False)
        self.qp = cam.requestOutput((1280, 720), dai.ImgFrame.Type.BGR888i, fps=self.fps).createOutputQueue(maxSize=2, blocking=False) if self.pictures or self.zoom else None
        self.into = net.input.createInputQueue(maxSize=4, blocking=False) if self.others else None
        self.qz = None
        if self.depth:
            fine = self.depth == "800"
            size = (1280, 800) if fine else (640, 400)
            sides = [p.create(D.Camera).build(s).requestOutput(size, dai.ImgFrame.Type.GRAY8, fps=self.fps) for s in (dai.CameraBoardSocket.CAM_B, dai.CameraBoardSocket.CAM_C)]
            st = p.create(D.StereoDepth).build(*sides, presetMode=D.StereoDepth.PresetMode.FAST_ACCURACY)
            st.setLeftRightCheck(True)
            st.setSubpixel(True)
            st.setExtendedDisparity(fine)
            st.initialConfig.setMedianFilter(dai.StereoDepthConfig.MedianFilter.MEDIAN_OFF)
            st.setOutputSize(640, 360)
            view.link(st.inputAlignTo)  # depth as seen in the detector's picture
            self.qz = st.depth.createOutputQueue(maxSize=2, blocking=False)
        p.start()
        self.device = p.getDefaultDevice()
        return self

    def close(self):
        self.p.stop()

    def send(self, name, bgr, taken=None):
        """A picture from one of the robot's other cameras, 16:9, for the same detector."""
        import cv2

        k = self.others.index(name) + 1
        f = self.dai.ImgFrame()
        f.setCvFrame(cv2.resize(bgr, NET, interpolation=cv2.INTER_AREA), self.dai.ImgFrame.Type.BGR888p)
        f.setSequenceNum(k * OTHERS + self.n[name])
        f.setTimestamp(taken or self.dai.Clock.now())
        self.n[name] += 1
        self.into.send(f)

    def poll(self):
        """Takes in whatever has arrived. Cheap: call it often."""
        if self.qz is not None:
            for z in self.qz.tryGetAll():
                self.z = z.getFrame().astype(np.float32) / 1000.0
        if self.qp is not None:
            for f in self.qp.tryGetAll()[-1:]:
                self.rgb = f.getCvFrame()
                self.exposure.append(f.getExposureTime().total_seconds())
                if self.zoom:
                    tile = self.zoom.next()
                    h, w = self.rgb.shape[:2]
                    a, b, c, d = (int(round(x * n)) for x, n in zip(tile, (w, h, w, h)))
                    self.tiles[self.n["zoom"]] = tile
                    self.tiles.pop(self.n["zoom"] - 30, None)
                    self.send("zoom", self.rgb[b:d, a:c], f.getTimestamp())
        for r in self.q.tryGetAll():
            k, now = r.getSequenceNum() // OTHERS, self.dai.Clock.now()
            name = self.others[k - 1] if 0 < k <= len(self.others) else "head"
            taken = r.getTimestamp()
            late = (now - taken).total_seconds()
            found = [(self.names[b.label] if self.names and b.label < len(self.names) else str(b.label), float(b.confidence), (b.xmin, b.ymin, b.xmax, b.ymax)) for b in r.detections]
            if name == "zoom":
                a, b, c, d = self.tiles.get(r.getSequenceNum() % OTHERS, (0, 0, 1, 1))
                found = [(n, s, (a + u0 * (c - a), b + v0 * (d - b), a + u1 * (c - a), b + v1 * (d - b))) for n, s, (u0, v0, u1, v1) in found]
            if self.zoom and name in ("head", "zoom"):
                cats = [(s, uv) for n, s, uv in found if n in ANIMALS]
                if cats:
                    self.zoom.saw(max(cats)[1])
            t = time.monotonic()
            self.newest[name] = found, t - late, t
            self.log.append((name, late, t))

    def distance(self, uv) -> float:
        """Metres to what fills the middle of a box in the head's picture; 0 if depth shows nothing there."""
        if self.z is None:
            return 0.0
        h, w = self.z.shape
        u0, v0, u1, v1 = np.clip(uv, 0, 1)
        du, dv = (u1 - u0) / 4, (v1 - v0) / 4
        q = self.z[int((v0 + dv) * h):max(int((v1 - dv) * h), int((v0 + dv) * h) + 1), int((u0 + du) * w):max(int((u1 - du) * w), int((u0 + du) * w) + 1)]
        q = q[q > 0]
        return float(np.median(q)) if q.size >= 5 else 0.0

    def seen(self, name="head"):
        """(label, score, box) for everything found in a camera's newest picture, and when that was taken."""
        found, taken, _ = self.newest.get(name, ((), None, None))
        if name == "head" and "zoom" in self.newest and taken is not None and abs(self.newest["zoom"][1] - taken) < 1.5 / self.fps:
            found = [*found, *self.newest["zoom"][0]]
        return found, taken

    def boxes(self, name="head"):
        """The newest answer for a camera, as cat_detector.Box, and when its picture was taken (time.monotonic)."""
        from homebot.cat_detector import Box

        self.poll()
        found, taken = self.seen(name)
        return [Box(uv, self.distance(uv) if name == "head" else 0.0, score, label) for label, score, uv in found], taken


def late(log, name):
    """Delay of the answers about one camera's pictures, and how old the newest answer gets before the next one arrives: usual, 1 in 20, worst, in ms."""
    a = np.array([(x[2], x[1]) for x in log if x[0] == name])
    if len(a) < 3:
        return {"answers": len(a)}
    q = lambda x: [round(1e3 * float(np.percentile(x, p))) for p in (50, 95, 100)]  # noqa: E731
    return {"late_ms": q(a[:, 1]), "oldest_ms": q(a[1:, 0] - a[:-1, 0] + a[:-1, 1])}


def load():
    """Programs that keep every core of this computer busy, at a lower priority, like the rest of the robot's software would."""
    import os
    import subprocess

    work = "import os, numpy as np\nif hasattr(os, 'nice'): os.nice(10)\na = np.random.rand(400, 400)\nwhile True: a = np.sort(a @ a % 1.0)"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    return [subprocess.Popen([sys.executable, "-c", work], env=env) for _ in range(os.cpu_count() or 4)]


def speed(seconds, busy=False, **how):
    """Looks a second and delay for one way of using the camera."""
    programs = load() if busy else []
    try:
        return _speed(seconds, **how)
    finally:
        for p in programs:
            p.kill()


def _speed(seconds, **how):
    others = how.get("others", ())
    cam = OakCat(**how).start()
    try:
        t0 = time.monotonic()
        while "head" not in cam.newest and time.monotonic() - t0 < 30:
            cam.poll()
            time.sleep(0.005)
        rng, zs, z_old = np.random.default_rng(0), 0, None
        fake = rng.integers(0, 255, (360, 640, 3), np.uint8)
        time.sleep(1.0)
        cam.poll()
        cam.log.clear()
        t0, c0, turn = time.monotonic(), time.process_time(), 0
        due = t0
        while time.monotonic() - t0 < seconds:
            cam.poll()
            if cam.z is not z_old:
                z_old, zs = cam.z, zs + 1
            if others and time.monotonic() >= due:
                cam.send(others[turn % len(others)], fake)
                turn, due = turn + 1, due + 0.2 / len(others)  # five a second each
            time.sleep(0.003)
        s, c = time.monotonic() - t0, time.process_time() - c0
        out = {"asked": how.get("fps", 10.0), "depth_per_s": round(zs / s, 1), "computer_core_share": round(c / s, 2)}
        for name in ("head", *cam.others):
            out[name] = {"looks_per_s": round(sum(x[0] == name for x in cam.log) / s, 1)} | late(cam.log, name)
        if cam.exposure:  # comes on top: light that arrived at the start of it waited this long
            out["exposure_ms"] = round(1e3 * float(np.median(cam.exposure)), 1)
        try:
            out["chip_c"] = round(cam.device.getChipTemperature().average)
            out["usb"] = str(cam.device.getUsbSpeed()).split(".")[-1]
        except Exception:
            pass
        return out
    finally:
        cam.close()


def watch(seconds, folder):
    """Look for the cat, print once a second what was found, and keep a picture of each of those seconds."""
    import cv2

    folder.mkdir(exist_ok=True)
    cam = OakCat(pictures=True).start()
    rows, t0, said, taken = [], time.monotonic(), 0, None
    try:
        while time.monotonic() - t0 < seconds:
            cam.poll()
            z = cam.newest.get("zoom")  # the second answer for a picture comes after the first
            if z and z[1] != taken and "head" in cam.newest:
                taken = z[1]
                whole = sum(n in ANIMALS for n, _, _ in cam.newest["head"][0]) > 0
                cats = [(score, label, cam.distance(uv), uv) for label, score, uv in cam.seen()[0] if label in ANIMALS]
                best = max(cats, default=None)
                rows.append((time.monotonic() - t0, *(best[:3] if best else (0.0, "", 0.0)), float((best[3][2] - best[3][0]) * NET[0]) if best else 0.0, whole))
                if rows[-1][0] >= said:
                    said += 1
                    print(f"{rows[-1][0]:4.0f} s  " + (f"{best[1]} {best[2]:.1f} m away, score {best[0]:.2f}" if best else "no cat"), flush=True)
                    if cam.rgb is not None:
                        im = cam.rgb.copy()
                        for _, label, far, (a, b, c, d) in cats:
                            cv2.rectangle(im, (int(a * im.shape[1]), int(b * im.shape[0])), (int(c * im.shape[1]), int(d * im.shape[0])), (0, 255, 0), 2)
                            cv2.putText(im, f"{label} {far:.1f} m", (int(a * im.shape[1]), max(12, int(b * im.shape[0]) - 4)), 0, 0.5, (0, 255, 0), 1)
                        cv2.imwrite(str(folder / f"{said:03d}.jpg"), im)
            time.sleep(0.003)
    finally:
        cam.close()
    hit = np.array([r[1] > 0 for r in rows], bool)
    far = np.array([r[3] for r in rows])
    out = {"looks": len(rows), "with_cat": int(hit.sum()), "with_cat_in_whole_picture": sum(r[5] for r in rows), "labels": {n: sum(r[2] == n for r in rows) for n in {r[2] for r in rows} - {""}}, "by_distance": {}}
    for a, b in ((0.01, 1), (1, 2), (2, 3), (3, 4), (4, 9)):
        # between the first and last look that found it there, so that a room without the cat doesn't count as misses
        at = np.flatnonzero(hit & (far >= a) & (far < b))
        if len(at) > 3:
            # of the looks within half a second of one that found it at that distance
            t = np.array([r[0] for r in rows])
            close = np.abs(t[:, None] - t[at][None]).min(1) < 0.5
            out["by_distance"][f"{round(a)}-{b} m"] = {"found": len(at), "share_of_looks_nearby": round(float(hit[close].mean()), 2), "width_px": round(float(np.median([rows[i][4] for i in at])))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=15, help="for each speed test")
    ap.add_argument("--watch", type=float, default=60, help="s of looking for the cat; 0 to leave it out")
    a = ap.parse_args()
    try:
        import depthai as dai
    except ImportError:
        raise SystemExit("First: pip install depthai opencv-python numpy")
    if not dai.Device.getAllAvailableDevices():
        raise SystemExit("No OAK camera found. Check the cable and, on Linux, the udev rule at the top of this file.")
    out = {"computer": platform.machine(), "system": platform.system(), "depthai": dai.__version__, "speed": {}}
    ways = {"detector alone": dict(fps=30.0, depth=None, zoom=False), "with coarse depth": dict(fps=30.0, zoom=False), "with fine depth": dict(fps=15.0, depth="800", zoom=False),
            "as on the robot": dict(fps=10.0, others=("front", "rear")), "as on the robot, computer busy": dict(busy=True, fps=10.0, others=("front", "rear")),
            "as on the robot, fine depth": dict(fps=10.0, depth="800", others=("front", "rear"))}
    for name, how in ways.items():
        print(f"{name} ...", flush=True)
        try:
            out["speed"][name] = speed(a.seconds, **how)
        except Exception as e:  # one way not working shouldn't hide the others
            out["speed"][name] = {"failed": f"{type(e).__name__}: {e}"[:300]}
        print("   ", out["speed"][name], flush=True)
        time.sleep(2)
    if a.watch:
        print(f"\nNow point it at where the cat is, from 1 to 4 m (3 to 13 ft) away, for {a.watch:.0f} s. Different distances help.", flush=True)
        time.sleep(3)
        try:
            out["watch"] = watch(a.watch, Path("oak_cat_pictures"))
        except Exception as e:
            out["watch"] = {"failed": f"{type(e).__name__}: {e}"[:300]}
    print("\nSend back this line:\n" + json.dumps(out))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
