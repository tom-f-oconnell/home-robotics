"""Print what happened in a garment run, one line per step, from its trace file.

    python sim/laundry_folding/show_trace.py fold_runs/top_long_0_trace.json [--cloth]

fold_garment.py writes <garment>_<seed>_trace.json beside each recording: where the six
key points and both hands were six times a second, and a note at each step of each fold
(plan, closed, lifted, at drop, each step of letting go, fold result, parked). This prints
the notes. Key points are in cm: x forward from the robot, y to its left, and height above
the table. The full file also has the samples, for plotting.

At the grab, at the drop and at each step of letting go, the trace also holds the cloth
around each hand in the hand's own frame. --cloth draws it, seen along the finger pads:
the fingers as | at the gap they are open to, their tips on the row marked "tips", cloth
as . : # by how much of it there is in a cell (4 mm wide, 6 mm high). With the hand
pointing down, up the page is up.
"""
import json
import sys

import numpy as np


def draw_cloth(points, grip_mm, cell_y=4, cell_z=6, half_y=56, z0=-66, z1=48):
    """Side view of the cloth around one hand (points in the hand frame, mm: z = 0 at the
    TCP, and the fingertips reach 15 mm past it)."""
    ny, nz = 2 * half_y // cell_y, (z1 - z0) // cell_z
    grid = np.zeros((nz, ny), int)
    for _, y, z in points:
        i, j = int((z - z0) // cell_z), int((y + half_y) // cell_y)
        if 0 <= i < nz and 0 <= j < ny:
            grid[i, j] += 1
    rows = []
    for i in range(nz):
        z = z0 + i * cell_z
        row = [" .:#"[min(3, int(np.ceil(n / 2)))] if n else " " for n in grid[i]]
        if -42 <= z <= 12:  # the fingers reach back from their tips
            for y in (-grip_mm / 2, grip_mm / 2):
                j = int((y + half_y) // cell_y)
                if 0 <= j < ny and row[j] == " ":
                    row[j] = "|"
        rows.append("        " + "".join(row) + ("  tips" if z == 12 else ""))
    return "\n".join(rows)


def keys_cm(keys, table_mm):
    k = np.array(keys, float) / 10.0
    return " ".join(f"p{i}({x:.1f},{y:.1f},{z - table_mm / 10:.1f})" for i, (x, y, z) in enumerate(k))


def main(path, cloth=False):
    t = json.load(open(path))
    table_mm = t.get("table_top_mm", 750)
    print(f"{t['garment']} ({t['asset']}) seed {t['seed']}, {t['vertices']} vertices")
    print("key points:", ", ".join(f"p{i} {n}" for i, n in enumerate(t["key_points"])))
    print("result:", json.dumps(t["result"], separators=(", ", ": ")))
    for e in t["events"]:
        extra = {k: v for k, v in e.items() if k not in ("t", "stage", "event", "keys", "cloth_by_hand")}
        line = f"{e['t']:6.2f} s  {e['stage']:12s} {e['event']:22s}"
        if "keys" in e:
            line += " " + keys_cm(e["keys"], table_mm)
        if extra:
            line += " | " + json.dumps(extra, separators=(",", ":"))[:400]
        print(line)
        if cloth:
            for side, pts in e.get("cloth_by_hand", {}).items():
                print(f"      {'right' if side == 'r' else 'left'} hand, open {e['grip_mm'][side]} mm, "
                      f"{len(pts)} cloth points near it")
                print(draw_cloth(pts, e["grip_mm"][side]))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--cloth"]
    if len(args) != 1:
        sys.exit(__doc__)
    main(args[0], cloth="--cloth" in sys.argv)
