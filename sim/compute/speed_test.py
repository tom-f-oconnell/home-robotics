"""How fast a computer does what the robot has to do on board: run this on the Raspberry Pi (or Jetson) itself. Takes a few minutes.

    sudo apt install -y git python3-venv libegl1 libgles2
    git clone https://github.com/tom-f-oconnell/home-robotics && cd home-robotics
    python3 -m venv ~/hr && . ~/hr/bin/activate
    pip install mujoco numpy scipy pillow opencv-python-headless ompl cloudpickle onnxruntime huggingface_hub tokenizers pyyaml
    python sim/compute/speed_test.py            # add --vision to also look for dishes, which needs 3 GB of free memory and a 700 MB download
                                                # add --camera 0 with an ordinary USB camera plugged in, to time that too

The last line has all the numbers; replay.py works out from them what chores would take. With HOMEBOT_HELPER=desktop:7410 set (robot/compute/README.md)
it also times the helper.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "robot/aharobot"), str(ROOT / "robot"), str(ROOT / "sim/household")]
os.environ.setdefault("MUJOCO_GL", "egl")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
# ms on the computer the chores were recorded on, one core (a 2.1 GHz class cloud Xeon)
HERE = dict(arm_move_ms=17.8, where_to_stand_ms=1407, control_step_ms=0.0115, stereo_ms=143, cat_head_ms=68.7, cat_head_half_ms=39.3, cat_base_ms=47.5,
            cat_base_half_ms=24.5, dishes_ms=3000)


def timed(f, least=2.0, most=40):
    """The median time of f in ms, after one go to warm up."""
    f()
    ts, t0 = [], time.perf_counter()
    while len(ts) < 3 or (time.perf_counter() - t0 < least and len(ts) < most):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return round(1000 * sorted(ts)[len(ts) // 2], 2)


def planning():
    """Where to stand, moving an arm round a wall, and the control loop."""
    import grasping as g
    import mujoco
    import numpy as np
    import variants
    from aharobot_utils import Controller
    from planning import ArmPlanner

    scene = """<mujoco><option integrator="implicitfast" timestep="0.002"/><worldbody>
    <geom name="floor" type="plane" size="0 0 1"/>
    <body name="wall" pos="0.42 -0.15 0.45"><geom type="box" size="0.18 0.01 0.45"/></body>
    <body name="counter" pos="0 2.0 0.45"><geom type="box" size="1.2 0.3 0.45"/></body>
    </worldbody></mujoco>"""
    m = variants.attach(scene, "tall_onepost").compile()
    d = mujoco.MjData(m)
    variants.set_home(m, d, "tall_onepost", lift=1.0)
    c = Controller(m, d)
    a, b = (c.ik("r", [0.42, y, 0.75], down=True) for y in (-0.30, 0.0))
    down = np.diag([1.0, -1.0, -1.0])

    def move():
        p = ArmPlanner(c, seed=0)
        assert p.plan("r", b, a, None) is not None

    def stand():
        g.plan_base(m, d, "r", [(np.array([0.3, 1.85, z]), down) for z in (1.1, 1.0)], near=np.array([0.3, 1.85, 1.0]), tol=1e-5)

    return dict(arm_move_ms=timed(move), where_to_stand_ms=timed(stand), control_step_ms=round(timed(lambda: [c.step() for _ in range(500)]) / 500, 4))


def floor_eyes(cam, size):
    """The cat watch of one camera, with a cat in view, looking at the same picture again and again: a real camera takes its own."""
    from cat import Cat

    from homebot.cat_eyes import FloorEyes
    from homebot.simple_env import OPTION, SimpleEnv, make_context

    LEAN = '<visual><quality shadowsize="256"/></visual>'  # the watch draws no shadows, and room for them takes half a gigabyte in each program
    room = ('<light pos="0 0 3"/><geom name="floor" type="plane" size="6 6 0.1" rgba="0.6 0.5 0.4 1"/>'
            '<body name="wall" pos="4 0 1"><geom type="box" size="0.05 4 1" rgba="0.8 0.8 0.8 1"/></body>')
    env = SimpleEnv(f"<mujoco>{OPTION}{LEAN}<worldbody>{room}{Cat.mjcf((1.9, 0.3))}</worldbody></mujoco>", robot="tall_onepost", eyes=True, seed=1)
    world = make_context(env).world
    world.believe_joint("cat_z", -5.0)
    e = FloorEyes(world, ("cat",), cam=cam, size=size)
    e.look()
    f = e.frame
    e.cam.see = lambda d: f
    return e


def pictures():
    """Depth from two 1280 x 800 pictures (which an OAK-D works out by itself), and one look for the cat with each camera."""
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    rng = np.random.default_rng(0)
    left = cv2.GaussianBlur(rng.integers(0, 255, (800, 1280), np.uint8), (0, 0), 2)
    sg = cv2.StereoSGBM_create(0, 128, 5, 200, 800, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    out = dict(stereo_ms=timed(lambda: sg.compute(left, np.roll(left, -20, 1))))
    try:
        from homebot.cat_eyes import SIZE

        for cam in ("head_cam", "base_cam"):
            for name, size in (("", SIZE), ("_half", (SIZE[0] // 2, SIZE[1] // 2))):
                out[f"cat_{cam[:4]}{name}_ms"] = timed(floor_eyes(cam, size).look)
    except Exception as x:
        out["cat_error"] = repr(x)[:200]
    return out


def busy():
    """Plans over and over until it is stopped, like a chore that is thinking hard."""
    os.nice(int(os.environ.get("BUSY_NICE", 0)))
    from aharobot_utils import Controller  # noqa: F401
    while True:
        planning()


def watching():
    """How long after a picture the robot knows where the cat is, each camera's watch in a program of its own, while every core also plans a chore:
    median, 1 in 20, worst, in ms. First with nothing else going on, then with the plans at the same priority, then with them at a lower one."""
    import numpy as np

    out = {}
    for name, n, nice in (("idle", 0, 0), ("busy", os.cpu_count(), 0), ("busy_nice", os.cpu_count(), 10)):
        others = [subprocess.Popen([sys.executable, __file__, "--part", "busy"], env={**os.environ, "BUSY_NICE": str(nice)}, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL) for _ in range(n)]
        try:
            time.sleep(15 if n else 0)
            eyes = {c: subprocess.Popen([sys.executable, __file__, "--part", "eye", c], stdout=subprocess.PIPE, text=True) for c in ("head_cam", "base_cam", "rear_cam")}
            for c, p in eyes.items():
                ms = json.loads(p.communicate()[0].strip().splitlines()[-1])
                out[f"watch_{c[:4]}_{name}"] = [round(float(np.percentile(ms, q))) for q in (50, 95, 100)]
        finally:
            for p in others:
                p.kill()
    return out


def eye(cam, seconds=20.0):
    """One camera's watch, on schedule: as often as it is meant to look, or as often as it can."""
    from homebot.cat_eyes import SIZE, WATCHES, which_watch

    os.environ["HOMEBOT_REAR_CAM"] = "1"
    half = cam == "head_cam" and which_watch() == "pi"
    e, every = floor_eyes(cam, (SIZE[0] // 2, SIZE[1] // 2) if half else SIZE), 1 / WATCHES[which_watch()][0]
    for _ in range(3):
        e.look()
    late, t0 = [], time.perf_counter()
    due = t0
    while due < t0 + seconds:
        time.sleep(max(0.0, due - time.perf_counter()))
        e.look()
        late.append(1e3 * (time.perf_counter() - due))
        due = max(due + every, time.perf_counter())
    return late


def camera(k, seconds=10.0):
    """How old a picture from an ordinary USB camera is when the program gets it, by the time the driver puts on it (start of the exposure for most)."""
    import cv2
    import numpy as np

    c = cv2.VideoCapture(k, cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280), c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720), c.set(cv2.CAP_PROP_FPS, 30), c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    late, at, t0 = [], [], time.monotonic()
    while time.monotonic() - t0 < seconds and (ok := c.read()[0]):
        if time.monotonic() - t0 > 1:
            late.append(1e3 * time.monotonic() - c.get(cv2.CAP_PROP_POS_MSEC)), at.append(time.monotonic())
    c.release()
    if len(late) < 10:
        return dict(camera_error=f"camera {k} gave no pictures")
    gap = 1e3 * np.diff(at)
    return dict(camera_late_ms=[round(float(np.percentile(late, q))) for q in (50, 95, 100)], camera_gap_ms=[round(float(np.percentile(gap, q))) for q in (50, 95, 100)])


def vision():
    """Looking for dishes in one 768 x 768 piece of a picture, with all cores."""
    import numpy as np

    from vision import detector

    os.environ.setdefault("HOMEBOT_VISION_THREADS", str(os.cpu_count()))
    rgb = np.random.default_rng(0).integers(0, 255, (768, 768, 3), np.uint8)
    return dict(dishes_ms=timed(lambda: detector.boxes(rgb), least=0))


def helper():
    """The way to the helper and back with a picture, and with a plan."""
    import numpy as np
    from compute import farm
    from compute.farm import echo

    if not farm.helper:
        return {}
    big = np.random.default_rng(0).integers(0, 255, 1_700_000, np.uint8)
    return dict(helper_picture_ms=timed(lambda: echo(big)), helper_small_ms=timed(lambda: echo(big[:50_000])), helper_answers=farm.connected)


def part(name):
    """In a program of its own, so that running out of memory ends only that part."""
    p = subprocess.run([sys.executable, __file__, "--part", name], capture_output=True, text=True)
    last = (p.stdout.strip().splitlines() or [""])[-1]
    if last.startswith("{"):
        return json.loads(last)
    return {name + "_error": f"exit {p.returncode}: " + (p.stderr.strip().splitlines() or ["killed, probably out of memory"])[-1][:200]}


def main():
    if "--part" in sys.argv:
        name, *more = sys.argv[sys.argv.index("--part") + 1:]
        print(json.dumps(globals()[name](*more)))
        return
    model = Path("/proc/device-tree/model")
    out = dict(computer=model.read_text().strip("\0") if model.exists() else platform.processor() or platform.machine(), python=platform.python_version(),
               memory_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1))
    for name in ("planning", "pictures", "watching", "helper") + (("vision",) if "--vision" in sys.argv else ()):
        print(f"{name} ...", flush=True)
        out |= part(name)
    if "--camera" in sys.argv:
        out |= camera(int(sys.argv[sys.argv.index("--camera") + 1]))
    try:  # anything but 0x0 means it was too hot or short of power
        out["throttled"] = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout.strip().split("=")[-1]
    except OSError:
        pass
    for k, v in out.items():
        print(f"  {k:24} {v}" + (f"   ({v / HERE[k]:.1f} times as long as on the recording computer)" if k in HERE else ""))
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
