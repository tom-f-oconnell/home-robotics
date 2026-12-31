"""Garment points from an outline, and the outline from a picture. No simulator and no downloads."""
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "robot" / "vision"))
import garment  # noqa: E402
from camera import Frame  # noqa: E402

# x, y in m, collar or waistband toward +y; then the six points
SHIRT = np.array([[-.10, .36], [-.24, .32], [-.46, .10], [-.33, .02], [-.27, .12], [-.27, -.36], [.27, -.36], [.27, .12], [.33, .02], [.46, .10], [.24, .32], [.10, .36]])
SHIRT_P = np.array([[-.24, .32], [.24, .32], [-.395, .06], [.395, .06], [-.27, -.36], [.27, -.36]])
TROUSERS = np.array([[-.22, .55], [.22, .55], [.30, -.55], [.10, -.55], [0, .22], [-.10, -.55], [-.30, -.55]])
TROUSERS_P = np.array([[-.22, .55], [.22, .55], [-.24, .22], [.24, .22], [-.30, -.55], [.30, -.55]])


def turned(p, deg):
    a = np.radians(deg)
    return p @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


@pytest.mark.parametrize("deg", [0, 80, 170, 265])
@pytest.mark.parametrize("shape,points,trousers,used", [(SHIRT, SHIRT_P, False, range(6)), (TROUSERS, TROUSERS_P, True, (0, 1, 4, 5))])
def test_points(shape, points, trousers, used, deg):
    px = lambda p: turned(p, deg) * [300, -300] + 250  # noqa: E731
    m = np.zeros((500, 500), np.uint8)
    cv2.fillPoly(m, [np.round(px(shape)).astype(np.int32)], 255)
    p, sure = garment.points_in(m, trousers)
    off = np.linalg.norm(p - px(points), axis=1)[list(used)] / 300
    assert off.max() < 0.06, off


def view(cloth=None, shadow=None, dark=0.55):
    """A camera 1 m above a table's front edge, looking forward and down, on an even floor."""
    a = np.radians(55)
    R = np.c_[[0, -1, 0], [-np.sin(a), 0, -np.cos(a)], [np.cos(a), 0, -np.sin(a)]]
    f = Frame(np.full((540, 960, 3), 90, np.uint8), np.zeros((540, 960)), 400.0, np.array([0.05, 0.0, 1.75]), R)
    im = f.rgb

    def paint(xy, colour):
        cv2.fillPoly(im, [np.round(f.project(np.c_[xy, np.full(len(xy), 0.75)])).astype(np.int32)], colour)

    paint(np.array([[.2, -.7], [.2, .7], [1.1, .7], [1.1, -.7]]), (150, 115, 80))
    if cloth is not None:
        paint(cloth, (40, 70, 160))
    if shadow is not None:
        m = np.zeros(im.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.round(f.project(np.c_[shadow, np.full(len(shadow), 0.75)])).astype(np.int32)], 1)
        im[m > 0] = (im[m > 0] * dark).astype(np.uint8)
    im[:] = np.clip(im + np.random.default_rng(0).normal(0, 2, im.shape), 0, 255).astype(np.uint8)
    return [(f, None)]


def test_find_on_table():
    t = garment.Table(view(), (0.2, 1.1, -0.7, 0.7), 0.75)
    assert garment.find(view(), t, False) is None
    at = np.array([0.65, 0.05])
    to = lambda p: turned(p, -90) + at  # collar away from the robot  # noqa: E731
    shade = np.array([[.3, -.5], [.3, -.3], [.9, -.1], [.9, -.3]])
    r = garment.find(view(to(SHIRT), shade), t, False)
    assert np.linalg.norm(r.p - to(SHIRT_P), axis=1).max() < 0.05
    area = 0.5 * abs(np.cross(np.c_[SHIRT, np.zeros(12)], np.c_[np.roll(SHIRT, -1, 0), np.zeros(12)])[:, 2].sum())
    assert abs((r.seen > 0).sum() * garment.RES**2 / area - 1) < 0.06  # the shadow isn't cloth


def test_dark_shadow_beside_garment():
    """Where a gripper's shadows overlap, the table is darker than any one shadow; it still isn't cloth."""
    t = garment.Table(view(), (0.2, 1.1, -0.7, 0.7), 0.75)
    cloth = np.array([[.4, -.1], [.4, .4], [.7, .4], [.7, -.1]])
    shade = np.array([[.5, -.4], [.5, -.3], [.6, -.3], [.6, -.4]])
    m = t.outline(view(cloth, shade, dark=0.25))
    y = garment.SPAN[3] - np.nonzero(m)[1] * garment.RES
    assert y.min() > -0.12 and y.max() > 0.38
