"""What is saved from each attempt, where, and how it is thinned out if space runs short.

    <data folder>/<session>/session.json           set-up, robot, strategies, code version
    <data folder>/<session>/<attempt>/
        attempt.json      what was tried, every grasp considered, what each sensor check said,
                          the outcome and its cause, warnings, a person's label if there is one
        traces.npz        25 per second: joints measured and commanded, motor effort, both hands'
                          poses, gripper openings; and the time of every video and depth frame
        <camera>.mp4      video from the head and the working hand's camera
        depth_head.npz    depth pictures through the whole attempt (0.1 mm units, uint16)
        stills/           colour + depth + camera pose at the moments that matter

Everything is saved for every attempt to begin with. Problems get more on top: after one, the
session goes back and photographs the scene from several more angles (session._extra_looks).
`python -m homebot.practice.record usage <data>` shows what takes the space; `trim` frees some,
starting with the bulkiest parts of ordinary successes, and only when a person runs it with
--apply.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np

GOOD = "moved"
UNITS = 1e-4  # m per step of a saved depth picture
# From bulkiest and least needed later, to what training a grasp model still needs.
PARTS = {"depth clip": ("depth_*.npz",), "video": ("*.mp4",), "stills during the move": ("stills/*lifted*", "stills/*carried*"),
         "traces": ("traces.npz",)}
KEEP_WHOLE = 10  # one in this many ordinary successes is never thinned: failures need something to be compared with


class Settings:
    trace_hz = 25
    video_hz = 10
    depth_hz = 5
    lean_successes = False  # True: thin ordinary successes as soon as they are saved


def code_version() -> str:
    try:
        r = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=Path(__file__).parent, capture_output=True, text=True)
        return r.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _plain(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def write_json(path, data):
    tmp = Path(path).with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=1, default=_plain))
    tmp.replace(path)


# ------------------------------------------------------------------ pictures
def save_frame(folder: Path, tag: str, fr) -> None:
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(fr.rgb).save(folder / f"{tag}.png")
    Image.fromarray(np.clip(fr.depth / UNITS, 0, 65535).astype(np.uint16)).save(folder / f"{tag}_depth.png")
    write_json(folder / f"{tag}.json", dict(f=fr.f, pos=fr.pos, R=fr.R, depth_unit_m=UNITS))


def load_frame(folder, tag):
    from PIL import Image

    from .see import Frame

    folder = Path(folder)
    c = json.loads((folder / f"{tag}.json").read_text())
    return Frame(np.array(Image.open(folder / f"{tag}.png")), np.array(Image.open(folder / f"{tag}_depth.png")) * c["depth_unit_m"],
                 c["f"], np.array(c["pos"]), np.array(c["R"]))


class Attempt:
    """The recording of one attempt. Use still(), stage(), note(), then finish()."""

    def __init__(self, folder: Path, robot, cameras, settings: Settings, meta: dict):
        self.dir, self.robot, self.set = folder, robot, settings
        folder.mkdir(parents=True)
        self.data = dict(id=f"{folder.parent.name}/{folder.name}", **meta, stages=[], notes=[], stills=[])
        self.t0 = robot.now()
        self.rows, self.depth, self.depth_t, self.video_t = [], [], [], []
        self.writers = {}
        self.cameras = cameras
        self.next_video = self.next_depth = self.t0
        robot.every(settings.trace_hz, self._tick)

    def _t(self):
        return round(self.robot.now() - self.t0, 3)

    def _tick(self):
        r, t = self.robot, self.robot.now()
        j = r.joints()
        row = {"t": t - self.t0, "measured": j["measured"], "commanded": j["commanded"], "effort": j["effort"], "base": r.base()}
        self.names = j["names"]
        for h in r.hands:
            p, R = r.hand_pose(h)
            row |= {f"{h}_pos": p, f"{h}_R": R, f"{h}_opening": r.opening(h)}
        self.rows.append(row)
        if self.set.video_hz and t >= self.next_video:
            self.next_video = t + 1 / self.set.video_hz
            self.video_t.append(t - self.t0)
            for c in self.cameras:
                self._write(c, r.picture(c))
        if self.set.depth_hz and t >= self.next_depth:
            self.next_depth = t + 1 / self.set.depth_hz
            self.depth_t.append(t - self.t0)
            fr = r.look("head")
            self.depth.append((np.clip(fr.depth / UNITS, 0, 65535).astype(np.uint16), fr.pos, fr.R, fr.f))

    def _write(self, cam, img):
        import imageio.v2 as imageio

        if cam not in self.writers:
            self.writers[cam] = imageio.get_writer(self.dir / f"{cam}.mp4", fps=self.set.video_hz, macro_block_size=8)
        self.writers[cam].append_data(img)

    # ------------------------------------------------------------
    def still(self, tag, camera="head"):
        fr = self.robot.look(camera)
        self.keep(f"{tag}_{camera}", fr)
        return fr

    def keep(self, name, fr):
        name = f"{len(self.data['stills']):02d}_{name}"
        save_frame(self.dir / "stills", name, fr)
        self.data["stills"].append(name)

    def stage(self, name):
        self.data["stages"].append([self._t(), name])

    def note(self, what, **more):
        self.data["notes"].append(dict(t=self._t(), what=what, **more))

    def finish(self, outcome: str, flags=(), **more) -> dict:
        self.robot.every(0, self._tick)
        for w in self.writers.values():
            w.close()
        if self.rows:
            np.savez_compressed(self.dir / "traces.npz", names=np.array(self.names), video_t=np.array(self.video_t),
                                **{k: np.array([r[k] for r in self.rows]) for k in self.rows[0]})
        if self.depth:
            d, p, R, f = zip(*self.depth)
            np.savez_compressed(self.dir / "depth_head.npz", depth=np.array(d), pos=np.array(p), R=np.array(R), f=np.array(f),
                                t=np.array(self.depth_t), unit_m=UNITS)
        self.data |= dict(outcome=outcome, flags=sorted(set(flags)), seconds=self._t(), **more)
        self.data["bytes"] = sum(f.stat().st_size for f in self.dir.rglob("*") if f.is_file())
        write_json(self.dir / "attempt.json", self.data)
        if self.set.lean_successes:
            thin(self.dir, list(PARTS)[:3], apply=True)
        return self.data


# ------------------------------------------------------------------ the saved attempts
def label_of(a: dict) -> str:
    """The outcome, as corrected by a person if they did."""
    return a.get("label", {}).get("outcome", a["outcome"])


def is_problem(a: dict) -> bool:
    return label_of(a) != GOOD or bool(a["flags"])


def attempts(root):
    """(folder, attempt.json) of every finished attempt, oldest first."""
    for f in sorted(Path(root).glob("*/*/attempt.json")):
        yield f.parent, json.loads(f.read_text())


def protected(a: dict) -> str | None:
    if is_problem(a):
        return "problem or near miss"
    if "label" in a:
        return "labelled by a person"
    if zlib.crc32(a["id"].encode()) % KEEP_WHOLE == 0:
        return "kept whole for comparison"
    return None


def _files(folder, part):
    return [f for pat in PARTS[part] for f in Path(folder).glob(pat)]


def thin(folder, parts, apply=False) -> int:
    """Bytes freed (or that would be) by dropping these parts of an ordinary success."""
    a = json.loads((Path(folder) / "attempt.json").read_text())
    if protected(a):
        return 0
    freed, gone = 0, []
    for part in parts:
        fs = _files(folder, part)
        freed += sum(f.stat().st_size for f in fs)
        if fs:
            gone.append(part)
        if apply:
            for f in fs:
                f.unlink()
    if apply and gone:
        a["thinned"] = sorted(set(a.get("thinned", [])) | set(gone))
        write_json(Path(folder) / "attempt.json", a)
    return freed


def usage(root) -> dict:
    out = dict(attempts=0, problems=0, gb=0.0, by_part={}, protected_gb=0.0)
    for d, a in attempts(root):
        fs = {f: f.stat().st_size for f in d.rglob("*") if f.is_file()}
        out["attempts"] += 1
        out["problems"] += is_problem(a)
        out["gb"] += sum(fs.values()) / 1e9
        out["protected_gb"] += (sum(fs.values()) / 1e9) if protected(a) else 0
        for part in PARTS:
            out["by_part"][part] = out["by_part"].get(part, 0) + sum(f.stat().st_size for f in _files(d, part)) / 1e9
    out["free_gb"] = shutil.disk_usage(root).free / 1e9
    return out


def trim(root, need_gb, apply=False) -> list:
    """Free need_gb from ordinary successes: one kind of part at a time, oldest attempts
    first. Problems, near misses, labelled attempts and one success in ten stay whole."""
    left, log = need_gb * 1e9, []
    folders = [d for d, _ in attempts(root)]
    for part in PARTS:
        freed = n = 0
        for d in folders:
            if left <= 0:
                break
            b = thin(d, [part], apply)
            freed, n, left = freed + b, n + bool(b), left - b
        log.append(dict(part=part, attempts=n, gb=round(freed / 1e9, 4)))
    if left > 0:
        log.append(dict(short_by_gb=round(left / 1e9, 3), note="only problems and kept examples are left; nothing more is dropped"))
    if apply:
        with open(Path(root) / "trimmed.jsonl", "a") as f:
            f.write(json.dumps(dict(when=time.strftime("%Y-%m-%d %H:%M"), freed=log)) + "\n")
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("do", choices=("usage", "trim"))
    ap.add_argument("data", type=Path)
    ap.add_argument("--gb", type=float, help="trim: how much to free")
    ap.add_argument("--apply", action="store_true", help="trim: really delete (without it, only say what would go)")
    a = ap.parse_args()
    if a.do == "trim" and a.gb is None:
        ap.error("trim needs --gb")
    print(json.dumps(usage(a.data) if a.do == "usage" else trim(a.data, a.gb, a.apply), indent=1))


if __name__ == "__main__":
    main()
