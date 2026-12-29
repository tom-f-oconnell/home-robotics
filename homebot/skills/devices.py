"""Skills that talk to other machines (here: the printer through OctoPrint)."""

from __future__ import annotations

from ..core import Check, Context, SkillResult, skill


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


@skill(start="the bed was checked clear in this run (inspect_surface with expect='clear' passed)",
       success="OctoPrint reports the job as Printing",
       recovery="if the file is missing, list files; never start without a fresh clear-bed check",
       tags=("printer", "device"))
def start_print(ctx: Context, file: str, surface_item: str = "steel_sheet"):
    """Select a G-code file on OctoPrint and start printing it. Refuses unless this run
    has confirmed (inspect_surface) that the print surface is clear and in place."""
    if not ctx.memory.get("surface_clear", {}).get(surface_item):
        return SkillResult(False, [Check("start_bed_confirmed_clear", False, source="perception")], "start:bed_not_confirmed")
    op = _op(ctx)
    status = op.select_and_print(file)
    job = op.job()
    return SkillResult.from_checks([Check("accepted", status == 204, status, 204, "device"),
                                    Check("printing", job["state"] == "Printing", job["state"], "Printing", "device")],
                                   "start_print:", {"file": file})
