"""What the robot's cameras see, for the phone: one picture each time the hub asks for one, drawn beside the chore and not in its way.

    c = Cameras(env.model, env.data, robot, link.send);  c.ask("head_cam");  c.look()      # look(): from the thread that steps the simulation

Each picture goes out as {"picture": {"n", "cam", "t", "w", "h", "fovy", "pos", "mat", "base"}, "jpeg": base64}. With the lens's place and angle a touched
point of the picture can be turned into a line in the home, also later and for a picture that is no longer the newest: `line_of`.

Pictures show the inside of a home: they are never written to a file or a log, and go to paired phones only.
"""

from __future__ import annotations

import base64
import io
import queue
import threading

import numpy as np

NAMES = {"head_cam": "Head", "base_cam": "Front", "r_wrist_cam": "Right hand", "l_wrist_cam": "Left hand", "rear_cam": "Rear"}
HEIGHT = 360  # rows
QUALITY = 70
NEAR, FAR = 0.005, 60.0  # m: how close to the lens and how far away things are drawn


def line_of(picture: dict, x: float, y: float):
    """(lens (3,), direction (3,)) in the home's frame for the point x, y of a picture, each 0 to 1 from its upper left corner."""
    R = np.asarray(picture["mat"], float).reshape(3, 3)
    t = np.tan(np.radians(picture["fovy"]) / 2)
    d = R @ np.array([(2 * x - 1) * t * picture["w"] / picture["h"], (1 - 2 * y) * t, -1.0])
    return np.asarray(picture["pos"], float), d / np.linalg.norm(d)


def see_near(scene):
    """Draws from NEAR on. MuJoCo's own limit grows with the room, to about 18 cm in an 18 m one, which cuts the robot's own arms open in front of the lens. It
    changes this drawing alone: the setting for it in the model is shared with the chore, whose pictures have to stay as they were."""
    for c in scene.camera:
        if c.frustum_near > NEAR:
            k = NEAR / c.frustum_near
            c.frustum_near = NEAR
            for side in ("bottom", "top", "center", "width"):
                setattr(c, f"frustum_{side}", getattr(c, f"frustum_{side}") * k)
        c.frustum_far = min(c.frustum_far, FAR)


def jpeg(a) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(a).save(out, "JPEG", quality=QUALITY)
    return out.getvalue()


class Cameras:
    def __init__(self, m, d, send, head=(1080, 1920)):
        self.m, self.d, self.send, self.head = m, d, send, head
        here = {m.camera(i).name for i in range(m.ncam)}
        self.names = {k: v for k, v in NAMES.items() if k in here}
        self.wanted, self.n = None, 0
        self.todo = queue.Queue(maxsize=1)
        self._copy = None
        self.thread = None

    def ask(self, cam):
        if cam in self.names:
            self.wanted = cam

    def look(self):
        """Notes how everything stands now, if a picture was asked for. Drawing it is the other thread's business."""
        if self.wanted is None or self.todo.full() or (self._copy is not None and self._busy):
            return
        import mujoco

        cam, self.wanted = self.wanted, None
        if self._copy is None:
            self._copy = mujoco.MjData(self.m)
        mujoco.mj_copyData(self._copy, self.m, self.d)
        self._busy = True
        if self.thread is None:
            self.thread = threading.Thread(target=self._draw, name="cameras", daemon=True)
            self.thread.start()
        self.todo.put(cam)

    _busy = False

    def size(self, cam):
        h, w = self.head if cam == "head_cam" else (3, 4)
        return HEIGHT, round(HEIGHT * w / h / 2) * 2

    def _draw(self):
        import mujoco

        pens = {}  # one for each size; they belong to this thread
        while True:
            cam = self.todo.get()
            try:
                h, w = self.size(cam)
                if (h, w) not in pens:
                    pens[h, w] = mujoco.Renderer(self.m, h, w)
                i, d = self.m.camera(cam).id, self._copy
                pens[h, w].update_scene(d, cam)
                see_near(pens[h, w].scene)
                a = pens[h, w].render()
                self.n += 1
                base = [float(d.qpos[int(self.m.joint(j).qposadr[0])]) for j in ("base_x", "base_y", "base_yaw")]
                self.send({"picture": {"n": self.n, "cam": cam, "t": round(float(d.time), 3), "w": w, "h": h, "fovy": float(self.m.cam_fovy[i]), "pos": d.cam_xpos[i].round(4).tolist(),
                                       "mat": d.cam_xmat[i].round(5).tolist(), "base": [round(x, 4) for x in base]}, "jpeg": base64.b64encode(jpeg(a)).decode()})
            except Exception as e:  # noqa: BLE001  (no picture is no reason to end a chore)
                print(f"cameras: {type(e).__name__}: {e}", flush=True)
            finally:
                self._busy = False
