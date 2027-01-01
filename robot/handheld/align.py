"""Lines up a recording's camera, load cells and servo in time, and marks where something probably slipped.

    python -m robot.handheld.align handheld_runs/handheld_20270102/141500           # or the day's folder, for all of it
    python -m robot.handheld.align ... --area 200 180 440 400                       # where in the picture the held thing is (x0 y0 x1 y1)

Camera: finds the blinking light in the picture and compares it with the board's own record of it. Load cell: the amplifier's own delay is
taken off. Servo: compared with the cell during quick squeezes of the force block, if there are any.
Results go into attempt.json ("clock", and a note for each slip) and a picture, aligned.png. The recording itself isn't changed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEARCH = 0.6                    # s, the most that anything is expected to be late
DROP, FAST = 0.15, 0.15         # a slip by force: it falls by this share of its level within this many s
MOVED = 1.5                     # pixels between two pictures
TOGETHER = 0.2                  # s: signs closer than this are one slip


def cell_delay(rate):
    """How old a reading is, if `cells delay` hasn't measured it: about half the time the amplifier takes to settle. HX711: 50 ms at 80 readings a
    second, 400 ms at 10. NAU7802 at 320: about 17 ms. ADS1220: every reading
    is settled, and the two cells take turns at about 285 pairs a second."""
    return 0.0 if not rate else 0.0085 if rate > 300 else 0.003 if rate > 200 else 2.0 / rate


def step_at(t, times, values, width):
    """Mean of a step signal over [t - width, t]."""
    times, values = np.r_[-1e9, times], np.r_[0.0, values]
    area = np.r_[0.0, np.cumsum(np.diff(times) * values[:-1])]

    def upto(x):
        k = np.searchsorted(times, x, side="right") - 1
        return area[k] + (x - times[k]) * values[k]
    return (upto(t) - upto(t - width)) / width


def match(a, B):
    """Correlation of a (n,) with each column of B (n, m)."""
    a, B = a - a.mean(), B - B.mean(0)
    return a @ B / (np.linalg.norm(a) * np.linalg.norm(B, axis=0) + 1e-9)


def camera_delay(frame_t, blocks, light_t, light):
    """[(when, delay s, match 0 to 1)] for each pattern. blocks: (frames, patches) brightness."""
    out = []
    starts = np.r_[0, np.nonzero(np.diff(light_t) > 1.0)[0] + 1] if len(light_t) else []
    for k, a in enumerate(starts):
        b = starts[k + 1] if k + 1 < len(starts) else len(light_t)
        t, v = light_t[a:b], light[a:b]
        use = (frame_t > t[0] - 0.3) & (frame_t < t[-1] + SEARCH + 0.3)
        if use.sum() < 20 or len(t) < 4:
            continue
        lags = np.arange(-0.1, SEARCH, 0.002)
        score = np.array([match(step_at(frame_t[use] - lag, t, v, 0.015), blocks[use]) for lag in lags])
        i, patch = np.unravel_index(np.nanargmax(score), score.shape)
        near = score[:, patch] > score[i, patch] - 0.003                  # flat on top, because frames are far apart
        out.append((float(t[0]), float(lags[near].mean()) - 0.0075, float(score[i, patch])))
    return out


def servo_delay(t, effort, cells_t, newtons, settle=0.0):
    """(delay of the servo's readings against the cell's, match), from the edges of quick squeezes. settle: s over which the amplifier averages,
    done to the servo's readings too so that they look alike."""
    grid = np.arange(max(t[0], cells_t[0]) + SEARCH, min(t[-1], cells_t[-1]) - SEARCH, 0.005)
    if len(grid) < 200 or np.ptp(newtons) < 3 or np.ptp(effort) < 3:
        return None
    b = np.gradient(smooth(np.interp(grid, cells_t, newtons), 9))
    lags = np.arange(-0.3, 0.3, 0.002)
    fine = np.arange(t[0], t[-1], 0.005)
    effort = smooth(np.interp(fine, t, effort), 2 * int(settle / 0.01) + 1)
    score = np.array([match(b, np.gradient(smooth(np.interp(grid + lag, fine, effort), 9))[:, None])[0] for lag in lags])
    return float(lags[score.argmax()]), float(score.max())


def smooth(x, n):
    return np.convolve(np.pad(x, n // 2, mode="edge"), np.ones(n) / n, "valid")


def force_slips(t, newtons, fast=FAST):
    """Times at which a steady or rising force suddenly falls, without going to rest by being let go slowly."""
    out = []
    for i in range(len(t)):
        before = newtons[(t > t[i] - 0.5) & (t <= t[i])]
        after = newtons[(t > t[i]) & (t <= t[i] + fast)]
        if len(after) and before.max() > 4 and newtons[i] > 0.9 * before.max() and after.min() < (1 - DROP) * newtons[i]:
            if not out or t[i] - out[-1] > 0.5:
                out.append(float(t[i]))
            else:
                out[-1] = float(t[i])
    return out


def picture_slips(frame_t, moves, still=8):
    """Times at which the held thing starts to move in the picture. The camera is fixed to the hand, so a thing held well stands still."""
    out = []
    for i in range(1, len(moves)):
        calm = moves[max(0, i - still):i]
        if moves[i] > MOVED and np.median(calm) < MOVED / 2 and (not out or frame_t[i] - out[-1] > 0.5):
            out.append(float(frame_t[i - 1] + frame_t[i]) / 2)
    return out


def together(by_force, by_picture, near_s=TOGETHER):
    rows = [dict(t=t, by="force") for t in by_force]
    for t in by_picture:
        near = min((r for r in rows if r["by"] == "force"), key=lambda r: abs(r["t"] - t), default=None)
        if near and abs(near["t"] - t) < near_s:
            near["by"], near["picture_t"] = "force and picture", t
        else:
            rows.append(dict(t=t, by="picture"))
    return sorted(rows, key=lambda r: r["t"])


def watch(path, area=None, grid=(32, 24)):
    """(brightness of each patch in each frame, how far the held thing moved since the frame before, px)."""
    import cv2
    import imageio.v2 as imageio
    blocks, moves, old, pts = [], [], None, None
    for img in imageio.get_reader(path):
        g = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
        blocks.append(cv2.resize(g, grid, interpolation=cv2.INTER_AREA).ravel().astype(float))
        h, w = g.shape
        x0, y0, x1, y1 = area or (w // 3, h // 3, 2 * w // 3, 5 * h // 6)
        step = 0.0
        if old is not None:
            mask = np.zeros_like(g)
            mask[y0:y1, x0:x1] = 255
            pts = cv2.goodFeaturesToTrack(old, 60, 0.02, 6, mask=mask)
            if pts is not None and len(pts) >= 5:
                new, ok, _ = cv2.calcOpticalFlowPyrLK(old, g, pts, None, winSize=(21, 21), maxLevel=3)
                d = (new - pts)[ok.ravel() == 1].reshape(-1, 2)
                step = float(np.hypot(*np.median(d, 0))) if len(d) >= 5 else 0.0
        moves.append(step)
        old = g
    return np.array(blocks), np.array(moves)


def align(folder, area=None, draw=True, say=print):
    from homebot.practice.record import write_json
    folder = Path(folder)
    z = np.load(folder / "traces.npz")
    data = json.loads((folder / "attempt.json").read_text())
    clock, late = {}, 0.0
    frame_t, moves = z["video_t"], None
    if (folder / "wrist.mp4").exists() and len(frame_t):
        blocks, moves = watch(folder / "wrist.mp4", area)
        n = min(len(blocks), len(frame_t))
        blocks, moves, frame_t = blocks[:n], moves[:n], frame_t[:n]
        found = [f for f in camera_delay(frame_t, blocks, z["light_t"], z["light"]) if f[2] > 0.8] if "light_t" in z else []
        if found:
            late = float(np.mean([f[1] for f in found]))
            clock |= dict(camera_late_s=round(late, 4), camera_ends_differ_s=round(found[-1][1] - found[0][1], 4) if len(found) > 1 else None)
        else:
            clock["camera_late_s"] = None
            say("The light wasn't found in the picture, so the camera's times are only as they arrived.")
    seen_t, slips, ended, cells_t, pull = frame_t - late, [], [], None, None
    if "cells_t" in z and len(z["cells_t"]):
        rate = float(z["cells_rate"])
        known = [v for v in data.get("cells_late_s", []) if v]
        old = float(np.mean(known)) if known else cell_delay(rate)
        cells_t = z["cells_t"] - old
        clock |= dict(cell_late_s=round(old, 4), cell_rate_hz=round(rate, 1))
        if rate < 40:
            say(f"The load cells were read only {rate:.0f} times a second: set the amplifiers' RATE pin high for 80.")
        newtons = np.nan_to_num(z["cells"])
        newtons = np.where(-newtons.min(0) > newtons.max(0), -newtons, newtons)
        pull = newtons
        fits = [f for k in (0, 1) if len(z["t"]) and (f := servo_delay(z["t"], z["effort"][:, 0], cells_t, newtons[:, k], 2 * old))]
        best = max(fits, key=lambda f: f[1], default=None)
        clock["servo_late_s"] = round(best[0], 4) if best and best[1] > 0.6 else None
        if any(data.get("cells_in_newtons", [])):
            # a force that falls because the trigger was let go is no slip
            opened = np.interp(cells_t, z["t"], np.gradient(z["commanded"][:, 0], z["t"])) > 0.005 if len(z["t"]) > 2 else np.zeros(len(cells_t), bool)
            for k in (0, 1):
                if data["cells_in_newtons"][k]:
                    for t in force_slips(cells_t, newtons[:, k], FAST + 2 * old):     # a slow amplifier smears the fall
                        if not opened[(cells_t > t - 0.15) & (cells_t < t + 0.3)].any():
                            after = newtons[(cells_t > t) & (cells_t < t + 0.5 + 2 * old), k]
                            slips.append(t)
                            ended += [t] if len(after) and abs(np.median(after[-5:])) < 1 else []
    marks = together(sorted(slips), picture_slips(seen_t, moves) if moves is not None else [], TOGETHER + (2 * old if slips else 0))
    if moves is not None:       # the pull just ended: the force went to nothing, and nothing moved in the picture
        marks = [m for m in marks if not (m["by"] == "force" and m["t"] in ended)]
    data["clock"] = clock
    data["notes"] = [n for n in data["notes"] if n["what"] != "likely slip"] + [
        dict(t=round(m["t"], 3), what="likely slip", by=m["by"]) for m in marks]
    write_json(folder / "attempt.json", data)
    if draw:
        picture(folder / "aligned.png", z, clock, cells_t, pull, seen_t, moves, marks)
    say(f"{folder.name}: " + ", ".join(f"{k.replace('_late_s', '')} {1000 * v:.0f} ms late" for k, v in clock.items() if k.endswith("late_s") and v is not None))
    for m in marks:
        say(f"  likely slip at {m['t']:.2f} s, by {m['by']}")
    return clock, marks


def picture(path, z, clock, cells_t, pull, seen_t, moves, marks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True, constrained_layout=True)
    if cells_t is not None:
        for k in (0, 1):
            axes[0].plot(cells_t, pull[:, k], lw=1.2, label=f"cell {k + 1}", color=("#1f5fa8", "#c8641b")[k])
        axes[0].legend(loc="upper right", frameon=False)
    axes[0].set_ylabel("Load cells (N)")
    st = z["t"] - (clock.get("servo_late_s") or 0)
    axes[1].plot(st, z["effort"][:, 0], color="#1f5fa8", lw=1.2)
    axes[1].set_ylabel("Servo (N a finger)")
    if moves is not None:
        axes[2].plot(seen_t, moves, color="#1f5fa8", lw=1.2)
    axes[2].set_ylabel("Movement in the\npicture (px)")
    axes[2].set_xlabel("Seconds")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        for m in marks:
            a.axvline(m["t"], color="#b3261e", lw=1, ls="--" if " " not in m["by"] else "-")
    axes[0].set_title("Red lines: likely slips (solid: force and picture agree)", loc="left", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--area", type=int, nargs=4, help="default: the middle of the picture")
    a = ap.parse_args()
    for f in [a.folder] if (a.folder / "traces.npz").exists() else sorted(p.parent for p in a.folder.glob("*/traces.npz")):
        align(f, a.area)


if __name__ == "__main__":
    main()
