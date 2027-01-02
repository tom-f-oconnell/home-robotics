"""Simulated scenes a task can run in. Each provides setup(seed, run_dir) ->
(Context, env, Recorder | None), its final checks, and the list of physics proxies
(things the simulation fakes), which go into every report."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = Path(__file__).resolve().parents[1]

from .core import Check, Context  # noqa: E402
from .tooldb import ToolDB  # noqa: E402


@dataclass
class Scene:
    name: str
    setup: Callable
    final_checks: dict  # name -> fn(ctx) -> Check
    proxies: tuple

    def final_checks_run(self, ctx, names):
        """On the real scene, also if the robot went by what it believed (eyes.py)."""
        r, b = ctx.robot, getattr(ctx.memory.get("env"), "belief", None)
        if b is None:
            return [self.final_checks[n](ctx) for n in names]
        believed = ctx.world, r.m, r.d
        ctx.world, r.m, r.d = ctx.truth, b.m, b.d
        try:
            return [self.final_checks[n](ctx) for n in names]
        finally:
            ctx.world, r.m, r.d = believed


# ------------------------------------------------------------------------ print bed
def _print_bed_setup(seed, run_dir):
    sys.path.insert(0, str(REPO / "sim" / "print_bed"))
    from print_bed import scene
    from print_bed.env import PrintBedEnv
    from print_bed.world import PrintBedWorld

    from .devices.octoprint import MockOctoPrint, OctoPrintClient
    from .recorder import Recorder

    env = PrintBedEnv(seed)
    # gantry starts where a finished print leaves it (print height + 30 mm); G1 Z moves it
    env.set_gantry_z(scene.BED_TOP + max(p.size[2] for p in env.layout.prints) + 0.03 + 0.012)
    tools = ToolDB()
    # Where things stand in this layout. In simulation the tool database is told the truth
    # at the start of each run (in memory only); on the real robot this is the "look
    # around and update the database" step, which is not built yet.
    lay = env.layout
    tools.set_location("prusa_mk3s", lay.to_world([0.0, 0.22, scene.TABLE_Z]), np.degrees(lay.printer_yaw))
    tools.set_location("waste_bin", [lay.bin_xy[0], lay.bin_xy[1], 0.0], np.degrees(lay.bin_yaw))
    tools.set_location("wipe_pad", lay.pad_home(), np.degrees(lay.pad_yaw))
    tools.set_location("press_stand", [*lay.stand_xy, scene.TABLE_Z], np.degrees(lay.stand_yaw))
    world = PrintBedWorld(env, tools)
    mock = MockOctoPrint(on_z=lambda z_mm: env.set_gantry_z(scene.BED_TOP + z_mm / 1000 + 0.012))
    op = OctoPrintClient("http://sim-octoprint", "sim", transport=mock)
    rec = None
    if run_dir is not None:
        rec = Recorder(run_dir, env, tracked=["sheet_l", "print0", "wipe_pad", "press_stand"],
                       contact_bodies={"left": ["sheet_l", "wipe_pad"], "right": ["sheet_r"]})
    ctx = Context(env.robot, world, tools, rec, devices={"octoprint": op})
    ctx.memory["env"] = env
    ctx.memory["layout"] = lay.describe()
    return ctx, env, rec


def _prints_removed(ctx):
    w = ctx.world
    where = {p: ("bin" if w.inside(p, "waste_bin") else "on sheet" if p in w.resting_on("steel_sheet") else "elsewhere")
             for p in w.prints()}
    return Check("prints_removed", all(v == "bin" for v in where.values()), where, "all in bin", "sim_state",
                 real_robot="printer camera shows an empty sheet; bin camera or weight optional")


def _sheet_seated(ctx):
    e = ctx.world.seat_error("steel_sheet", "heatbed_seat")
    return Check("sheet_seated", ctx.world.seated("steel_sheet", "heatbed_seat"), {k: round(v, 2) for k, v in e.items()},
                 "< 2 mm, < 1 deg turned, flat, on the bed", "sim_state",
                 real_robot="printer camera + the MK3S's own probe before the print starts")


def _sheet_clean(ctx):
    left, total = ctx.world.dirt_left()
    frac = 1 - left / total
    return Check("sheet_clean", frac >= 0.9, round(frac, 2), 0.9, "sim_state", "fraction of virtual dirt spots wiped",
                 real_robot="not directly measurable; first-layer adhesion over time")


def _tool_home(ctx):
    p, _ = ctx.world.pose("wipe_pad")
    home = np.array(ctx.tools.get("wipe_pad")["location"]["pos"])
    e = float(np.linalg.norm(p - home))
    return Check("tool_home", e < 0.03, round(e, 3), 0.03, "sim_state", "distance of the pad from its stand (m)",
                 real_robot="head camera finds the pad on its stand")


def _robot_clear(ctx):
    from .skills.manipulation import clear_of

    c = clear_of(ctx, "prusa_mk3s")
    c.name = "robot_clear"
    return c


def _no_self_contact(ctx):
    seen = getattr(ctx.robot, "self_contact", {}) or {}
    rows = sorted(seen.values(), key=lambda v: v["first_s"])
    ctrl = getattr(ctx.robot, "ctrl", None)
    if ctrl is not None:  # what only the shared check saw (robot/aharobot/self_check.py): the pair that the model leaves out of collision, and the touch that ended the run
        known = {frozenset(r["links"]) for r in rows}
        rows += [dict(parts=list(k), links=list(k), **v) for k, v in ctrl.self_check.touched.items() if frozenset(k) not in known]
    return Check("no_self_contact", not rows, rows, "no two parts of the robot touch, however lightly; only the two fingers of one hand may",
                 "sim_state", "each entry: the two parts and links, when they first and last touched (s), for how long in all (s), "
                 "and the largest force (N) with its time (s)",
                 real_robot="self-collision check on the robot's own joint readings, and jumps in motor current")


STRAY_CONTACT_N = 2.0  # the same allowance for a brush against anything else


def _no_stray_contact(ctx):
    """The robot may press on the things it handles, and only with its fingers. Anything
    else it pressed on (a table's edge, a machine's frame, a tool with its arm) counts."""
    from .skills.manipulation import item_bodies

    seen = getattr(ctx.robot, "other_contact", {}) or {}
    handled = set()
    for item_id, it in ctx.tools.items.items():
        if (it.get("grasp_points") or it.get("kind") == "loose") and it.get("sim_body"):
            handled |= set(item_bodies(ctx, item_id))
    stray = sorted((r for r in seen.values() if not ("gripper" in (r["part"] or "") and r["touched"] in handled)),
                   key=lambda v: v["first_s"])
    hard = [r for r in stray if r["peak_n"] >= STRAY_CONTACT_N]
    return Check("no_stray_contact", not hard, stray,
                 f"the robot presses with {STRAY_CONTACT_N} N or more only on the things it handles, and only with its fingers",
                 "sim_state", "each entry: the robot's part and link, what it touched and where, when they first and last "
                 "touched (s), for how long in all (s), and the largest force (N) with its time (s)",
                 real_robot="jumps in motor current while nothing is being grasped; a bumper or skin sensor on the hand")


def _stand_in_place(ctx):
    p, R = ctx.world.pose("press_stand")
    moved = float(np.linalg.norm(p - np.array(ctx.tools.get("press_stand")["location"]["pos"])))
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    return Check("stand_in_place", moved < 0.02 and tilt < 2, {"moved_m": round(moved, 4), "tilt_deg": round(tilt, 2)},
                 "< 2 cm, < 2 deg", "sim_state", "the loose stand the sheet is pressed over still stands where it was",
                 real_robot="head camera finds the stand")


def _printing(ctx):
    st = ctx.devices["octoprint"].job()["state"]
    return Check("printing", st == "Printing", st, "Printing", "device")


def _print_bed_proxies():
    sys.path.insert(0, str(REPO / "sim" / "print_bed"))
    from print_bed import scene

    return scene.PROXIES + (
        "AhaRobot gripper may be commanded past closed to squeeze thin sheets",
        "the simulated base does not hold its place while it is not driving: a steady push moves it (about 1 mm/s per 3 N)",
    )


# ---------------------------------------------------------------- clearing the floor
def _clear_floor_setup(seed, run_dir):
    sys.path.insert(0, str(REPO / "sim" / "clear_floor"))
    import scene

    from .devices.vacuum import MockVacuum
    from .nav import Navigator
    from .simple_env import SimpleEnv, make_context

    lay = scene.make_layout(seed)
    env = SimpleEnv(lay.xml, start=lay.start, keep_out=lay.room.keep_out, seed=seed)
    L, W = lay.room.length / 2, lay.room.width / 2
    env.robot.navigator = Navigator(bounds=(-L - 0.75, L, -W, W), origin=(0.0, lay.room.door[0]), door=(-L, lay.room.door[0], 0.0))
    x, y, yaw = lay.start
    places = [{"id": "doorway", "name": "outside the room's doorway", "kind": "place", "uses": ["wait out of the way"],
               "location": {"frame": "world", "pos": [x, y, 0.0], "yaw_deg": np.degrees(yaw), "known": True}}]
    ctx = make_context(env, lay.entries + places, run_dir, cameras=("top", "overview"), video_cams=("overview", "top"), tracked=lay.items,
                       loose=lay.items, layout=lay.describe(), contact_bodies={"left": lay.items, "right": lay.items})

    ctx.memory["catalogue"] = {k: scene.it.entry(k) for k in scene.it.ITEMS}  # all the household has, lying about or not

    def look():  # what really happens when the vacuum runs
        believed, ctx.world = ctx.world, ctx.truth
        try:
            on_floor = {i: ctx.truth.surface_points(i) for i in lay.items if not scene_home(ctx, i)}
        finally:
            ctx.world = believed
        p = env.model.geom_bodyid  # the robot itself is in the way too, if it stands in the room
        rob = [g for g in range(env.model.ngeom) if env.robot.describe_body(p[g]) is not None and env.model.geom_contype[g]]
        on_floor["the robot"] = env.data.geom_xpos[rob]
        return scene.vacuum_reach(lay.room, lay.dock, on_floor)

    ctx.devices["vacuum"] = MockVacuum(look)
    env.robot.wait(1.0)
    ctx.memory["lay_at"] = {i: ctx.truth.pose(i)[0].tolist() for i in lay.items}  # for the final check
    return ctx, env, ctx.rec


def scene_home(ctx, item):
    from .skills.tidy import is_home

    return is_home(ctx, item)


def _floor_vacuumed(ctx):
    runs = ctx.devices["vacuum"].runs
    ok = bool(runs) and not runs[-1]["ran_into"] and runs[-1]["covered"] >= 0.95
    return Check("floor_vacuumed", ok, runs, "one run that hits nothing and covers 95%", "sim_state", real_robot="the vacuum's own report and map")


def _things_home(ctx):
    leave = ctx.memory.get("leave_alone", lambda i: False)  # the person wants the robot to work round these
    where = {i: bool(scene_home(ctx, i)) for i in ctx.world.loose_objects() if ctx.tools.get(i).get("home") and not leave(i)}
    return Check("things_home", all(where.values()), where, "every thing with a home is in it", "sim_state", real_robot="head camera")


def _rest_put_back(ctx):
    out = {}
    for i in ctx.world.loose_objects():
        if ctx.tools.get(i).get("home"):
            continue
        out[i] = round(float(np.linalg.norm(ctx.world.pose(i)[0] - ctx.memory["lay_at"][i])), 3)
    return Check("rest_put_back", all(v < 0.10 for v in out.values()), out, 0.10, "sim_state",
                 "distance (m) of each thing without a home from where it was found", real_robot="head camera")


def _clear_floor_proxies():
    sys.path.insert(0, str(REPO / "sim" / "clear_floor"))
    import scene

    return scene.PROXIES


SCENES = {
    "clear_floor": Scene("clear_floor", _clear_floor_setup,
                         {"floor_vacuumed": _floor_vacuumed, "things_home": _things_home, "rest_put_back": _rest_put_back,
                          "no_self_contact": _no_self_contact, "no_stray_contact": _no_stray_contact}, _clear_floor_proxies()),
    "print_bed": Scene("print_bed", _print_bed_setup,
                       {"prints_removed": _prints_removed, "sheet_seated": _sheet_seated, "sheet_clean": _sheet_clean,
                        "tool_home": _tool_home, "robot_clear": _robot_clear, "no_self_contact": _no_self_contact,
                        "no_stray_contact": _no_stray_contact, "stand_in_place": _stand_in_place,
                        "printing": _printing},
                       _print_bed_proxies()),
}


# Scenes kept with their simulation: a file with setup(seed, run_dir), CHECKS and PROXIES,
# loaded when first asked for. Add a line here to register one.
SCENE_FILES = {
    "dust_room": "sim/dusting/scene.py",
    "dust_damp": "sim/dusting/damp.py",
    "cat_feeding": "sim/cat_feeding/scene.py",
    "cat_wet_food": "sim/cat_wet_food/scene.py",
    "hand_washing": "sim/hand_washing/scene.py",
    "sink_washing": "sim/hand_washing/sink_scene.py",
    "counter_wiping": "sim/counter_wiping/scene.py",
    "dark_room": "sim/lighting/scene.py",
    "litter_box": "sim/litter_box/scene.py",
    "mop_room": "sim/mopping/scene.py",
    "mop_room_chairs": "sim/mopping/scene_chairs.py",
    "mop_room_rugs": "sim/mopping/scene_rugs.py",
}


class _Scenes(dict):
    def __missing__(self, name):
        import importlib.util

        if name not in SCENE_FILES:
            raise KeyError(name)
        spec = importlib.util.spec_from_file_location(f"homebot_scene_{name}", REPO / SCENE_FILES[name])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclasses in the file need to find their module
        spec.loader.exec_module(mod)
        self[name] = Scene(name, mod.setup, mod.CHECKS, mod.PROXIES)
        return self[name]

    def get(self, name, default=None):
        return self[name] if name in self else default

    def __contains__(self, name):
        return dict.__contains__(self, name) or name in SCENE_FILES

    def items(self):
        return [(n, self[n]) for n in self]

    def __iter__(self):
        return iter(dict.fromkeys([*dict.keys(self), *SCENE_FILES]))


SCENES = _Scenes(SCENES)


# ------------------------------------------------------------------------ cat play
def _cat_play(name, attr=None):
    """From sim/cat_play/cat_play.py, imported only when it is used."""
    sys.path.insert(0, str(REPO / "sim" / "cat_play"))
    import cat_play

    return getattr(cat_play, name) if attr is None else getattr(cat_play, name)[attr]


SCENES["cat_play"] = Scene("cat_play", lambda seed, run_dir: _cat_play("setup")(seed, run_dir),
                           {n: (lambda ctx, n=n: _cat_play("FINAL_CHECKS", n)(ctx)) for n in
                            ("cat_not_hit", "string_gentle", "cat_played", "toy_put_away", "wand_home", "no_self_contact", "no_stray_contact")},
                           ("a made-up cat; see PROXIES in sim/cat_play/cat_play.py",))
