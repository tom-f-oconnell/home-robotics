"""Skills that talk to other machines (here: the printer through OctoPrint)."""

from __future__ import annotations

from ..core import Check, Context, SkillResult, skill
from .manipulation import clear_of


def _op(ctx):
    op = ctx.devices.get("octoprint")
    if op is None:
        raise RuntimeError("no OctoPrint client in ctx.devices")
    return op


@skill(start="OctoPrint reachable",
       success="printer operational, not printing, bed and nozzle cool enough to touch",
       recovery="wait for the bed to cool (poll every minute); if a job is running, do not touch the printer",
       tags=("printer", "device", "safety"))
def printer_status(ctx: Context, max_bed_c: float = 35.0, max_nozzle_c: float = 50.0):
    """Read the printer's state and temperatures from OctoPrint."""
    p = _op(ctx).printer()
    flags = p["state"]["flags"]
    bed, noz = p["temperature"]["bed"]["actual"], p["temperature"]["tool0"]["actual"]
    checks = [Check("operational", bool(flags.get("operational")), p["state"]["text"], None, "device"),
              Check("not_printing", not flags.get("printing"), None, None, "device"),
              Check("bed_cool_c", bed <= max_bed_c, bed, max_bed_c, "device"),
              Check("nozzle_cool_c", noz <= max_nozzle_c, noz, max_nozzle_c, "device")]
    return SkillResult.from_checks(checks, "printer:", {"state": p["state"]["text"]})


@skill(start="printer not printing", success="OctoPrint accepted the commands (HTTP 204)",
       recovery="read printer_status; OctoPrint answers 409 while printing", tags=("printer", "device"))
def printer_gcode(ctx: Context, commands: list):
    """Send G-code lines to the printer through OctoPrint (e.g. ["G1 Z150 F600"] to raise
    the print head out of the robot's way)."""
    status = _op(ctx).gcode(*commands)
    return SkillResult.from_checks([Check("accepted", status == 204, status, 204, "device")], "gcode:")


@skill(start="the bed was checked clear in this run (inspect_surface with expect='clear' passed), and no part of "
             "the robot is inside the printer's keep_clear space (stand_clear does that)",
       success="OctoPrint reports the job as Printing",
       recovery="if the file is missing, list files; never start without a fresh clear-bed check; if the robot is "
                "in the way, tuck the arms, run stand_clear and try again",
       tags=("printer", "device", "safety"))
def start_print(ctx: Context, file: str, surface_item: str = "steel_sheet", printer: str = "prusa_mk3s"):
    """Select a G-code file on OctoPrint and start printing it. Refuses unless this run
    has confirmed (inspect_surface) that the print surface is clear and in place, and
    refuses while any part of the robot is inside the space the printer's bed and print
    head sweep (the printer's keep_clear box in the house tool list)."""
    if not ctx.memory.get("surface_clear", {}).get(surface_item):
        return SkillResult(False, [Check("start_bed_confirmed_clear", False, source="perception")], "start:bed_not_confirmed")
    clear = clear_of(ctx, printer)
    if clear is None:
        return SkillResult(False, [Check("printer_has_keep_clear_box", False, None, None, "robot",
                                         f"{printer} has no keep_clear box in the house tool list, so the robot "
                                         "cannot tell whether it is in the way")], "start:no_keep_clear_box")
    if not clear.passed:
        return SkillResult(False, [clear], "start:robot_in_the_way")
    op = _op(ctx)
    status = op.select_and_print(file)
    job = op.job()
    return SkillResult.from_checks([clear, Check("accepted", status == 204, status, 204, "device"),
                                    Check("printing", job["state"] == "Printing", job["state"], "Printing", "device")],
                                   "start_print:", {"file": file})
