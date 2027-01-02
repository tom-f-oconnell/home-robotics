"""docs/img/belt_hand*.png. Run through hand.py --pictures."""
from __future__ import annotations

import cad_render as cr
from build123d import Pos

from . import hand as h

COLOUR = {"print": (0.95, 0.60, 0.22), "finger": (0.25, 0.50, 0.75), "bought": (0.60, 0.63, 0.68), "belt": (0.16, 0.16, 0.18), "pad": (0.86, 0.86, 0.82),
          "screw": (0.30, 0.30, 0.32)}


def meshes(opening, hide=(), move=None):
    out = []
    G = h.finger_parts()
    for p in h.fixed_parts() + h.placed(G, opening) + h.placed(G, opening, True):
        if any(p.name.startswith(n) for n in hide):
            continue
        d = next((v for k, v in (move or {}).items() if p.name.startswith(k)), (0, 0, 0))
        out.append(cr.mesh_of(Pos(*d) * p.shape, COLOUR[p.kind]))
    return out


def cropped(img, edge=20):
    """Without the empty paper round it."""
    from PIL import Image, ImageChops
    x0, y0, x1, y1 = ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()
    return img.crop((max(x0 - edge, 0), max(y0 - edge, 0), min(x1 + edge, img.width), min(y1 + edge, img.height)))


def side_by_side(images):
    from PIL import Image
    img = Image.new("RGB", (sum(i.width for i in images), max(i.height for i in images)), "white")
    x = 0
    for i in images:
        img.paste(i, (x, 0))
        x += i.width
    return img


def main():
    y = h.AXIS_Y
    whole = meshes(90)
    bare = meshes(90, hide=("side_cover", "camera", "palm"))
    d = (-0.85, -0.75, -0.55)
    a = cr.Shot([whole, bare], view_dir=d, size=(1000, 1000)).draw(whole, "The hand, 9 cm open", "126 mm is fully open", [
        ("bolts to the wrist's servo horn", (h.ROLL_X, 0, 50)), ("camera's plate", (52, -15, 95)), ("silicone pad", (0, 45, 190)), ("cover over belt and rail", (17.5, -50, 105))])
    b = cr.Shot([whole, bare], view_dir=d, size=(1000, 1000)).draw(bare, "Covers and camera mount off", "Each finger is clamped to its own side of the belt", [
        ("toothed belt", (12.5, -45, 90)), ("motor below this pulley", (0, -y, 97)), ("rail, one for each finger", (7, -60, 112)), ("two carriages a finger", (16, 45, 112)),
        ("idler, tightens the belt", (0, y, 95))])
    cr.save(cropped(side_by_side([a, b])), h.IMG / "belt_hand.png")

    move = {"side_cover +x": (75, 0, 0), "side_cover -x": (-75, 0, 0), "shell_plain": (-45, 0, -40), "shell_wrist": (45, 0, -40), "wrist_arm": (85, 0, -75), "camera": (110, 0, -20),
            "palm": (0, 0, 60), "servo": (0, 0, -75), "bolt": (85, 0, -75), "end bolt": (0, 0, -110), "end wall": (0, 0, -40), "tension": (0, 40, 0), "pulley screw": (0, 0, 35),
            "flange": (0, 0, 22), "drive": (0, 0, 0), "+y": (55, 25, 15), "-y": (-55, -25, 15), "belt": (0, 0, 0)}
    parts = meshes(90, move=move)
    cr.save(cropped(cr.Shot([parts], view_dir=(-0.9, -0.75, -0.5), size=(1200, 950)).draw(parts, "Taken apart", "Orange and blue: printed. Grey: bought", [])), h.IMG / "belt_hand_exploded.png")


if __name__ == "__main__":
    main()
