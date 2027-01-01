"""The AprilTags for the handle's box: the sheet to print, where each tag sits, and how well they give the hand's position.

    python -m robot.cad.handheld.tags           # print/tags.pdf (at 100 percent) and tags.json
    python -m robot.cad.handheld.tags --test    # simulated OV9281 camera, 20 s

tags.json has each tag's corners in the frame of AhaRobot's hand (mm), in OpenCV's order, for solvePnP.
"""
import argparse
import json

import numpy as np

from . import build as b

CELL = b.TAG / 10               # 8 x 8 cells of tag36h11 and a white border of one
SIZE = 8 * CELL
TIP = np.array([0, -16, 177.0])  # fingertips


def faces():
    """{tag id: (centre, right, down)} as seen from outside the box."""
    x, z = b.TAG_AT
    y, h = b.TOP + b.SKIRT + b.TAG / 2, b.TAG / 2
    c = np.array([x, y, z])
    X, Y, Z = np.eye(3)
    out = {0: (c - Z * h, -X, -Y), 1: (c + X * h, -Z, -Y), 2: (c - X * h, Z, -Y), 3: (c + Y * h, X, Z), 4: (c + Z * h, X, -Y)}
    assert all(np.allclose(np.cross(r, d), (c - p) / h) for p, r, d in out.values()), "a tag would be mirrored"
    return out


NAMES = {0: "back (button side)", 1: "left (trigger side)", 2: "right (driver side)", 3: "top, bottom edge to the front", 4: "front"}


def corners():
    s = SIZE / 2
    return {i: np.array([c - r * s - d * s, c + r * s - d * s, c + r * s + d * s, c - r * s + d * s]) for i, (c, r, d) in faces().items()}


def picture(i, cell):
    import cv2
    im = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), i, 8 * cell)
    return cv2.copyMakeBorder(im, *(cell,) * 4, cv2.BORDER_CONSTANT, value=255)


def sheet():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    W, H = 215.9, 279.4
    f = plt.figure(figsize=(W / 25.4, H / 25.4))
    for i in range(5):
        x, y = 30 + 85 * (i % 2), 190 - 85 * (i // 2)
        a = f.add_axes([x / W, y / H, b.TAG / W, b.TAG / H])
        a.imshow(picture(i, 1), cmap="gray", interpolation="nearest", vmin=0, vmax=255)
        a.set_xticks([]), a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.2), s.set_color("0.6")
        f.text(x / W, (y - 5) / H, f"{i}: {NAMES[i]}", fontsize=8)
    f.text(30 / W, 262 / H, f"Print at 100 percent on matte paper. Each black square must measure {SIZE:.0f} mm.", fontsize=9)
    f.savefig(b.OUT / "tags.pdf")


def test(n=60, seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    K = np.array([[640 / np.tan(np.radians(37.5)), 0, 640], [0, 640 / np.tan(np.radians(37.5)), 400], [0, 0, 1]])
    P = cv2.aruco.DetectorParameters()
    P.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG     # the default corners were 5 times worse
    P.minMarkerDistanceRate = 0.01      # or it drops one of two tags that meet at an edge
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), P)
    world = corners()
    cell = 12                       # close to the size it is drawn at, so that warping does not alias
    src = np.array([[cell, cell], [9 * cell, cell], [9 * cell, 9 * cell], [cell, 9 * cell]], np.float32) - 0.5
    for dist in (500, 800, 1200):
        err, seen = [], []
        for _ in range(n):
            # any direction that sees the back, top or a side
            while True:
                v = rng.normal(size=3)
                v /= np.linalg.norm(v)
                if v[2] < 0.2:
                    break
            zc = -v
            up = rng.normal(size=3)
            xc = np.cross(up, zc)
            xc /= np.linalg.norm(xc)
            R = np.array([xc, np.cross(zc, xc), zc])
            eye = np.array([b.TAG_AT[0], 60, 0]) + v * dist
            t = -R @ eye
            big = np.full((1600, 2560), 120, np.uint8)
            for i, (c, r, d) in faces().items():
                if np.dot(np.cross(r, d), c - eye) < 0:
                    continue
                q = (R @ world[i].T).T + t
                uv = (q / q[:, 2:]) @ K.T
                M = cv2.getPerspectiveTransform(src, (uv[:, :2] * 2 + 0.5).astype(np.float32))
                tag = picture(i, cell)
                mask = cv2.warpPerspective(np.full_like(tag, 255), M, (2560, 1600), flags=cv2.INTER_LINEAR)
                w = cv2.warpPerspective((40 + tag * 0.7).astype(np.uint8), M, (2560, 1600), flags=cv2.INTER_LINEAR)
                big = np.where(mask > 127, w, big)
            im = cv2.GaussianBlur(cv2.resize(big, (1280, 800), interpolation=cv2.INTER_AREA), (0, 0), 0.8)
            im = np.clip(im + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)
            cs, ids, _ = det.detectMarkers(im)
            if ids is None or len(ids) == 0:
                seen.append(0)
                continue
            seen.append(len(ids))
            obj = np.concatenate([world[int(i)] for i in ids.ravel()])
            pix = np.concatenate([c.reshape(4, 2) for c in cs]).astype(float)
            if len(ids) == 1:
                ok, rv, tv = cv2.solvePnP(obj, pix, K, None, flags=cv2.SOLVEPNP_IPPE)
            else:
                ok, rv, tv = cv2.solvePnP(obj, pix, K, None, flags=cv2.SOLVEPNP_SQPNP)
                rv, tv = cv2.solvePnPRefineLM(obj, pix, K, None, rv, tv)
            est = cv2.Rodrigues(rv)[0] @ TIP + tv[:, 0]
            err.append((np.linalg.norm(est - (R @ TIP + t)), len(ids)))
        e = np.array(err)
        m = e[e[:, 1] >= 2, 0]
        print(f"{dist / 10:.0f} cm: {len(e)} of {n} found; fingertip error median {np.median(e[:, 0]):.1f} mm, 95th percentile "
              f"{np.percentile(e[:, 0], 95):.1f} mm; with two or more tags ({len(m)}) {np.median(m):.1f} and {np.percentile(m, 95):.1f} mm")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true")
    if ap.parse_args().test:
        test()
    else:
        b.OUT.mkdir(exist_ok=True)
        sheet()
        (b.HERE / "tags.json").write_text(json.dumps({"family": "tag36h11", "frame": "AhaRobot hand (Link6), mm", "black_square_mm": SIZE,
                                                      "corners": {i: c.round(3).tolist() for i, c in corners().items()}}, indent=1) + "\n")
