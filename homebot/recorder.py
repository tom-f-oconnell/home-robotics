"""Per-run diagnostics: what an LLM (or a person) needs to judge a run without
re-running it.

A run directory holds:
  events.jsonl   - step starts/ends with their checks, notes from skills, device calls,
                   and each step's first contacts (which robot part or tracked object
                   touched what, and when)
  traces.npz     - time series at TRACE_HZ: joint positions and commands, and how hard
                   each arm motor works as a share of its limit (effort, with
                   effort_names); per hand the actual TCP, the commanded TCP (forward
                   kinematics of the joint commands) and the current move's goal;
                   gripper opening, finger contact with the held object, tracked
                   objects' positions and orientations (quaternions w, x, y, z), sheet
                   bend
  frames/        - key frames: every step's first and last frame from each camera (so
                   the last frame of a failed step shows the state it failed in), the
                   pictures inspect_surface took, and the final state
  video.mp4      - the whole run from the overview camera (VIDEO_HZ of simulated time,
                   saved at twice real speed; traces.npz holds each frame's time), and
                   video_<camera>.mp4 for the other video cameras (a close view of the
                   work area)
  traces.png     - plots of the traces with step boundaries
  report.json / report.md - written by homebot.evaluate

Real robot: the same recorder works from joint encoders, servo load, gripper current
and the robot's cameras; only the `sim_state` parts (object poses) are missing there.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np

TRACE_HZ = 25
EFFORT_NEAR = 0.9  # share of a motor's limit from which it counts as near its limit


def effort_near_limit(names, t, effort, period=1.0 / TRACE_HZ) -> list[dict]:
    """The motors that got to EFFORT_NEAR of their limit in a stretch of trace samples: for
    each, the largest share of its limit and when, and for how long in all it was that
    high (s), longest first. Sampled at TRACE_HZ, so a spike shorter than one sample can
    be missed; a motor that is listed for seconds is one that could not do what it was told."""
    effort, t = np.abs(np.asarray(effort, float)), np.asarray(t, float)
    out = []
    if effort.size == 0:
        return out
    for j, name in enumerate(names):
        col = effort[:, j]
        if col.max() >= EFFORT_NEAR:
            out.append({"motor": str(name), "peak_share": round(float(col.max()), 2), "peak_s": round(float(t[col.argmax()]), 2),
                        "seconds_near_limit": round(float((col >= EFFORT_NEAR).sum() * period), 2)})
    return sorted(out, key=lambda e: -e["seconds_near_limit"])
VIDEO_HZ = 8
PLANE = int(mujoco.mjtGeom.mjGEOM_PLANE)


class Recorder:
    def __init__(self, run_dir, env, cameras=("overview", "printer_cam", "bin_cam", "head_cam"),
                 video_cams=("overview", "printer_cam"), tracked=(), contact_bodies=None, frame_size=(640, 480),
                 video_size=(640, 480)):
        self.dir = Path(run_dir)
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self.env, self.m, self.d = env, env.model, env.data
        self.robot = env.robot
        self.cameras = [c for c in cameras if _has_camera(self.m, c)]
        self.video_cams = [c for c in video_cams if _has_camera(self.m, c)] if os.environ.get("HOMEBOT_VIDEO") != "0" else []  # HOMEBOT_VIDEO=0: none, for quick runs without a GPU. the first one is video.mp4
        self.tracked = list(tracked)  # body names whose poses are traced
        self.contact_bodies = contact_bodies or {}  # hand -> body name(s) to check finger contact with
        self.fw, self.fh = frame_size
        self.vw, self.vh = video_size
        self._ren = mujoco.Renderer(self.m, self.fh, self.fw)
        self._vren = mujoco.Renderer(self.m, self.vh, self.vw)
        self._events = open(self.dir / "events.jsonl", "w")
        self._rows = []
        self._writers = {}  # camera -> video writer (frames go straight to disk)
        self._gif = []  # every second frame of the first camera, kept only when there is no ffmpeg
        self._video_t = []  # simulated time of each video frame
        # what touched what: robot parts and tracked objects against everything else
        self._watch = set()
        for b in range(self.m.nbody):
            if self._robot_part(b) is not None:
                self._watch.add(b)
        for name in self.tracked_names(tracked):
            self._watch.add(self.m.body(name).id)
        self._touching = None  # pairs in contact at the last sample (None until the first sample)
        self._step_pairs = set()  # pairs already logged in this step
        self._step_entries = {}  # pair -> its log entry in this step (to keep its largest force)
        self._f6 = np.zeros(6)
        self.contacts = {}  # step id -> [{"t": s, "between": [a, b]}, ...] first contacts in that step
        self.effort = {}  # step id -> motors that got near their limit in that step (see effort_near_limit)
        self._effort_names = []
        self._step_row0 = 0
        self._next_trace = 0.0
        self._next_frame = 0.0
        self.step_id = None
        self.step_marks = []  # (t_start, t_end, step id, ok)
        self.frames = {}  # step id -> list of frame paths
        self._t0_wall = time.time()
        env.hooks.append(self._on_step)

    # ------------------------------------------------------------------ hooks
    def _on_step(self, m, d):
        if d.time >= self._next_trace:
            self._next_trace = d.time + 1.0 / TRACE_HZ
            self._rows.append(self._sample())
        if self.video_cams and d.time >= self._next_frame:
            self._next_frame = d.time + 1.0 / VIDEO_HZ
            self._video_t.append(float(d.time))
            for cam in self.video_cams:
                self._vren.update_scene(d, cam)
                self._video_frame(cam, self._vren.render())

    def _video_frame(self, cam, img):
        if cam not in self._writers:
            try:
                import imageio.v2 as imageio

                name = "video.mp4" if cam == self.video_cams[0] else f"video_{cam}.mp4"
                self._writers[cam] = imageio.get_writer(self.dir / name, fps=VIDEO_HZ * 2, macro_block_size=8)  # 2x speed
            except Exception:  # no ffmpeg: a GIF of the first camera instead
                self._writers[cam] = None
        w = self._writers[cam]
        if w is not None:
            w.append_data(img)
        elif cam == self.video_cams[0] and len(self._video_t) % 2:
            self._gif.append(img.copy())

    # ------------------------------------------------------------------ contacts
    def tracked_names(self, tracked):
        """Tracked bodies and the bodies attached below them (the sheet is two halves)."""
        m, out = self.m, []
        ids = {m.body(n).id for n in tracked}
        for b in range(m.nbody):
            p = b
            while p != 0 and p not in ids:
                p = m.body_parentid[p]
            if p in ids:
                out.append(m.body(b).name)
        return out

    def _robot_part(self, body_id):
        f = getattr(self.robot, "describe_body", None)
        return f(body_id) if f else None

    def _who(self, geom_id) -> str:
        """A readable name for one side of a contact: the robot part, the movable object,
        or the named piece of furniture."""
        m = self.m
        b = m.geom_bodyid[geom_id]
        part = self._robot_part(b)
        if part is not None:
            return part
        if m.body_weldid[b] != 0:  # something that can move
            return m.body(b).name
        return m.geom(geom_id).name or m.body(b).name

    def _log_contacts(self):
        m, d = self.m, self.d
        now = {}  # pair -> normal force (N), summed over its contact points
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if not (b1 in self._watch or b2 in self._watch):
                continue
            if m.geom_type[c.geom1] == PLANE or m.geom_type[c.geom2] == PLANE:
                continue  # the ground
            a, b = self._who(c.geom1), self._who(c.geom2)
            if a == b:
                if "arm" not in a or self._robot_part(b1) is None:
                    continue  # the two fingers of one gripper, or two pieces of one thing
                a, b = f"{a} ({m.body(b1).name})", f"{b} ({m.body(b2).name})"  # two links of one arm
            a, b = sorted((a, b))
            mujoco.mj_contactForce(m, d, i, self._f6)
            now[(a, b)] = now.get((a, b), 0.0) + abs(float(self._f6[0]))
        if self._touching is None:  # the first look: what already rests on what is not news
            self._touching = set(now)
        for pair in sorted(set(now) - self._touching - self._step_pairs):
            self._step_pairs.add(pair)
            if self.step_id is not None and len(self.contacts.setdefault(self.step_id, [])) < 60:
                entry = {"t": round(float(d.time), 2), "between": list(pair), "peak_n": 0.0}
                self.contacts[self.step_id].append(entry)
                self._step_entries[pair] = entry
        for pair, entry in self._step_entries.items():  # largest force so far in this step (sampled)
            if pair in now:
                entry["peak_n"] = max(entry["peak_n"], round(now[pair], 1))
        self._touching = set(now)

    def _sample(self) -> dict:
        m, d, r = self.m, self.d, self.robot
        row = {"t": d.time}
        cmd = r.commanded_tcp()
        for h in r.hands:
            p, R = r.tcp_pose(h)
            row[f"{h}_tcp"] = p
            row[f"{h}_cmd"] = cmd[h]  # tracking error = |tcp - cmd|
            pl = r.planned.get(h)
            row[f"{h}_goal"] = pl[0] if pl is not None else np.full(3, np.nan)  # end point of the current move
            row[f"{h}_opening"] = r.gripper_opening(h)
            bodies = self.contact_bodies.get(h)
            if bodies:
                bodies = [bodies] if isinstance(bodies, str) else bodies
                row[f"{h}_contact"] = float(any(all(r.touching(h, b)) for b in bodies))
        self._log_contacts()
        row["qpos_robot"], row["ctrl_robot"] = r.joint_state()
        eff = r.joint_effort()
        if eff:
            self._effort_names = list(eff)
            row["effort"] = np.array(list(eff.values()))  # share of each arm motor's limit, signed
        row["base"] = np.array(r.base_pose())
        for b in self.tracked:
            row[f"pos:{b}"] = d.xpos[m.body(b).id].copy()
            row[f"quat:{b}"] = d.xquat[m.body(b).id].copy()  # w, x, y, z
        try:
            row["sheet_flex_deg"] = float(np.degrees(d.qpos[m.joint("sheet_flex").qposadr[0]]))
        except KeyError:
            pass
        return row

    # ------------------------------------------------------------------ frames
    def snapshot(self, tag: str, cameras=None) -> list[str]:
        paths = []
        from PIL import Image

        for cam in cameras or self.cameras:
            self._ren.update_scene(self.d, cam)
            img = self._ren.render()
            name = f"{len(list((self.dir / 'frames').iterdir())):03d}_{tag}_{cam}.png"
            Image.fromarray(img).save(self.dir / "frames" / name)
            paths.append(f"frames/{name}")
        if self.step_id is not None:
            self.frames.setdefault(self.step_id, []).extend(paths)
        return paths

    # ------------------------------------------------------------------ events
    def event(self, kind: str, **data):
        if self._events.closed:  # the report is written, and the robot drives home
            return
        rec = {"kind": kind, "sim_t": round(float(self.d.time), 3), "step": self.step_id, **data}
        self._events.write(json.dumps(rec, default=_jsonable) + "\n")
        self._events.flush()

    def step_begin(self, step_id: str, skill: str, args: dict):
        self.step_id = step_id
        self._step_pairs = set()
        self._step_entries = {}
        self._step_t0 = float(self.d.time)
        self._step_row0 = len(self._rows)
        self.event("step_begin", skill=skill, args=args)
        self.snapshot(f"{step_id}_start")

    def step_end(self, step_id: str, result):
        result.outputs = _str_keys(result.outputs)
        frames = self.snapshot(f"{step_id}_end")
        self.step_marks.append((self._step_t0, float(self.d.time), step_id, bool(result.ok)))
        rows = [r for r in self._rows[self._step_row0:] if "effort" in r]
        self.effort[step_id] = effort_near_limit(self._effort_names, [r["t"] for r in rows], [r["effort"] for r in rows])
        self.event("step_end", ok=result.ok, failure=result.failure, checks=[c.to_dict() for c in result.checks],
                   outputs=result.outputs, frames=frames, contacts=self.contacts.get(step_id, []),
                   effort=self.effort[step_id])
        self.step_id = None

    # ------------------------------------------------------------------ finish
    def finish(self) -> dict:
        self._events.close()
        if self.env.hooks and self._on_step in self.env.hooks:
            self.env.hooks.remove(self._on_step)
        out = {}
        if self._rows:
            keys = self._rows[0].keys()
            arrs = {k: np.array([r.get(k, np.nan) if not isinstance(r.get(k), np.ndarray) else r[k]
                                 for r in self._rows]) for k in keys}
            np.savez_compressed(self.dir / "traces.npz", **{k.replace(":", "__"): v for k, v in arrs.items()},
                                video_t=np.array(self._video_t), effort_names=np.array(self._effort_names),
                                step_marks=np.array([(a, b) for a, b, _, _ in self.step_marks]),
                                step_names=np.array([n for _, _, n, _ in self.step_marks]))
            out["traces"] = "traces.npz"
            out["traces_png"] = self._plot(arrs)
        videos = {}
        for cam, w in self._writers.items():
            if w is not None:
                w.close()
                videos[cam] = "video.mp4" if cam == self.video_cams[0] else f"video_{cam}.mp4"
        if self._gif:
            import imageio.v2 as imageio

            imageio.mimsave(self.dir / "video.gif", self._gif, duration=1.0 / VIDEO_HZ)
            videos[self.video_cams[0]] = "video.gif"
        if videos:
            out["video"] = videos.get(self.video_cams[0])
            out["videos"] = videos
        out["wall_s"] = round(time.time() - self._t0_wall, 1)
        return out

    def _plot(self, a) -> str:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = a["t"]
        hands = self.robot.hands
        fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
        top = 10.0
        for h in hands:
            err = np.linalg.norm(a[f"{h}_tcp"] - a[f"{h}_cmd"], axis=1) * 1000
            top = max(top, float(np.nanpercentile(err, 99.5)) * 1.2)
            ax[0].plot(t, err, label=f"{h}")
            ax[1].plot(t, a[f"{h}_opening"] * 1000, label=f"{h}")
            if f"{h}_contact" in a:
                ax[2].plot(t, a[f"{h}_contact"] + (0.04 if h == "right" else 0), label=f"{h} holds object")
        top = min(top, 60.0)
        ax[0].set_ylabel("hand tracking error (mm)\nactual vs commanded")
        ax[0].set_ylim(0, top)
        ax[1].set_ylabel("gripper opening (mm)")
        ax[2].set_ylabel("both fingers on object")
        for b in self.tracked:
            k = f"pos:{b}"
            if k in a:
                ax[3].plot(t, a[k][:, 2], label=f"{b} z")
        if "sheet_flex_deg" in a:
            ax3b = ax[3].twinx()
            ax3b.plot(t, a["sheet_flex_deg"], "k:", label="sheet bend (deg)")
            ax3b.set_ylabel("sheet bend (deg)")
        ax[3].set_ylabel("height (m)")
        ax[3].set_xlabel("sim time (s)")
        for axx in ax:
            for t0, t1, name, ok in self.step_marks:
                axx.axvspan(t0, t1, color=("#e8f4e8" if ok else "#f8e0e0"), alpha=0.5, lw=0)
            axx.legend(loc="upper left", fontsize=7)
        for t0, t1, name, ok in self.step_marks:
            ax[0].text(t0, top * 0.97, name, fontsize=6, rotation=90, va="top")
        fig.tight_layout()
        fig.savefig(self.dir / "traces.png", dpi=110)
        plt.close(fig)
        return "traces.png"


def _has_camera(m, name):
    try:
        m.camera(name)
        return True
    except KeyError:
        return False


def _str_keys(o):
    """JSON takes no tuples as keys, and a failed drive reports what blocked it by pairs of parts."""
    if isinstance(o, dict):
        return {k if isinstance(k, (str, int, float, bool)) or k is None else str(k): _str_keys(v) for k, v in o.items()}
    return [_str_keys(v) for v in o] if isinstance(o, (list, tuple)) else o


def _jsonable(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)
