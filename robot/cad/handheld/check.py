"""Checks the handle against AhaRobot's real hand, and draws it. Run through build.py --hand."""
import numpy as np
from build123d import Compound, Location, Plane, Pos, import_step

from . import build as b

FINGER_OPEN = 60.0              # each finger's travel
IMG = b.HERE.parents[2] / "docs" / "img"


def load_hand(path):
    """{name: solid} in the hand's frame, and the bare servo."""
    first = {}
    for c in import_step(path).children:
        first.setdefault(c.label.split("^")[0], c)
    to_hand = first["Link6"].location.inverse()
    out = {}
    for link in ("Link6", "Link7L", "Link7R"):
        for i, c in enumerate(first[link].children):
            if "FASTENER" in c.label:
                continue
            s = Compound(c.wrapped).moved(to_hand * first[link].location)
            out[f"{link[4:]}:{c.label}:{i}"] = s
    servo = next(s for n, s in out.items() if "ST3215" in n)
    return {n: s for n, s in out.items() if "AXK2035" not in n}, servo


def trigger_servo(servo_in_hand):
    """The same servo, moved from the hand to the trigger."""
    own = Location(Plane(origin=(0, 10.4, 21.5), x_dir=(0, 0, -1), z_dir=(-1, 0, 0)))
    # the servo's own axes in the hand: length along -z, output towards -y
    new = Location(Plane(origin=(b.servo_face_x() - 6.4, b.PIVOT[0], b.PIVOT[1] - 25.5), x_dir=(0, 0, -1), z_dir=(0, -1, 0)))
    return servo_in_hand.moved(new * own.inverse())


def overlap(p, q):
    a, c = p.bounding_box(), q.bounding_box()
    if any(getattr(a.max, k) < getattr(c.min, k) or getattr(c.max, k) < getattr(a.min, k) for k in "XYZ"):
        return 0.0
    r = p & q
    return 0.0 if r is None else sum(s.volume for s in r.solids())


def overhang(shape, lie):
    """Area (mm2) of faces steeper than 45 degrees that hang free, in the print position."""
    import trimesh
    flat = lie * shape
    v, f = flat.tessellate(0.1, 0.3)
    m = trimesh.Trimesh([tuple(p) for p in v], f)
    z = m.triangles_center[:, 2] - m.vertices[:, 2].min()
    hang = (m.face_normals[:, 2] < -0.75) & (z > 0.05)
    return m, hang


def scene(path):
    hand, servo = load_hand(path)
    board = b.box((b.LEFT - 9 - 12, b.LEFT - 9.05), (b.BOARD[0] - 15, b.BOARD[0] + 15), (b.BOARD[1] - 32.5, b.BOARD[1] + 32.5))
    button = b.rod(17, "z", (-2, b.PIVOT[0], b.BACK + 3.6), 18)
    return hand, trigger_servo(servo), board, button


def main(made, path):
    hand, tservo, board, button = scene(path)
    fixed = {n: s for n, s in made.items() if n != "trigger"} | {"trigger servo": tservo, "servo driver": board, "push button": button}
    bad = []

    def test(n, p, m, q):
        v = overlap(p, q)
        if v > 0.5:
            r = (p & q).bounding_box()
            bad.append((n, m, round(v, 1), [round(k, 1) for k in (*r.min, *r.max)]))
    names = list(fixed)
    for i, n in enumerate(names):
        for m in names[i + 1:]:
            test(n, fixed[n], m, fixed[m])
    for n, s in hand.items():
        side = {"7L": 1, "7R": -1}.get(n.split(":")[0], 0)
        for d in ((0, 20, 40, FINGER_OPEN) if side else (0,)):
            q = Pos(side * d, 0, 0) * s
            for m, p in fixed.items():
                test(m, p, f"{n} opened {d}", q)
            if not d or abs(d) == 20:
                for t in (0, b.TRIGGER_TRAVEL):
                    test(f"trigger at {t}", b.turned(made["trigger"], t), f"{n} opened {d}", q)
    for t in np.linspace(0, b.TRIGGER_TRAVEL, 7):
        for m, p in fixed.items():
            test(f"trigger at {t:.0f}", b.turned(made["trigger"], t), m, p)
    print("overlaps:", bad or "none")
    # past its stops the peg must meet the body
    for t in (-4, b.TRIGGER_TRAVEL + 4):
        print(f"  stop: turned to {t} the trigger meets the body by {overlap(b.turned(made['trigger'], t), made['body']):.0f} mm3")
    gap = b.turned(made["trigger"], 0)
    print("room for fingers between guard and trigger:", round(-7.5 - max(
        v.Z for v in gap.vertices() if v.X < 10 and v.Y < -5), 1), "mm")
    for n, (_, lie) in b.PARTS.items():
        m, h = overhang(made[n], lie)
        if h.any():
            c = m.triangles_center[h]; w = m.area_faces[h]
            big = np.argsort(-w)[:3]
            print("    largest at", [(c[k].round().tolist(), round(w[k])) for k in big])
        print(f"  {n}: {m.area_faces[h].sum():.0f} mm2 of downward faces off the bed")
    return bad


COL = dict(body=(.93, .55, .2), trigger=(.2, .5, .9), cover=(.62, .62, .68), tag_plate=(.45, .45, .5), tag_box=(.96, .96, .96))


def pictures(made, path):
    import cad_render as cr
    hand, tservo, board, button = scene(path)
    up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)        # draws y upwards

    def mesh(s, color, by=(0, 0, 0)):
        return cr.mesh_of(Pos(*by) * s, color=color).moved((0, 0, 0), up)

    def at(*p):
        return tuple(up @ np.array(p, float))
    other = [mesh(s, (.74, .76, .8) if "Finger" in n else (.45, .6, .5) if "Camera" in n else (.52, .54, .58)) for n, s in hand.items()]
    dark, green, red = (.25, .25, .28), (.15, .45, .3), (.8, .2, .2)
    whole = other + [mesh(s, COL[n]) for n, s in made.items()] + [mesh(tservo, dark), mesh(board, green), mesh(button, red)]
    shot = cr.Shot([whole], view_dir=(-.7, .55, -.35), size=(1500, 900))
    one = shot.draw(whole, "Handheld gripper", "AhaRobot's own hand (grey) on the printed handle", [
        ("AhaRobot's gripper, unchanged", at(14, -16, 120)), ("trigger", at(23, -5, -28)), ("box for printed tags", at(28, 80, -54)),
        ("wrist camera", at(10, 45, 75)), ("grip", at(17, -75, -90)), ("start/stop button", at(0, 17, -95))])
    cr.save(one, str(IMG / "handheld_gripper.png"))
    by = {"body": (0, 0, 0), "trigger": (60, 0, 0), "cover": (-75, 0, 0), "tag_plate": (0, 30, 0), "tag_box": (0, 70, 0)}
    ex = [mesh(made[n], COL[n], o) for n, o in by.items()]
    ex += [mesh(tservo, dark, (-42, 0, 0)), mesh(board, green, (-100, 0, 0)), mesh(button, red, (0, 0, -50))]
    shot = cr.Shot([ex], view_dir=(.75, .6, -.35), size=(1500, 1000))
    two = shot.draw(ex, "How the handle goes together", "The hand bolts to the upright plate at the back right", [
        ("body", at(-16, -70, -85)), ("trigger", at(80, -15, -30)), ("servo, gears out", at(-60, 20, -40)), ("cover", at(-98, 2, -80)),
        ("servo driver", at(-142, 20, -44)), ("tag plate", at(-20, 72, -75)), ("tag box", at(-31, 150, -54)),
        ("M3x20 screws and nuts", at(0, 65, -14)), ("button", at(-2, 17, -135))])
    cr.save(two, str(IMG / "handheld_exploded.png"))
