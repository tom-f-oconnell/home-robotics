"""Looking at things. In simulation there is no trained detector yet, so a camera
check saves the image (for an LLM or a person to look at) and pairs it with the
simulator's answer, labelled sim_state."""

from __future__ import annotations

from ..core import Check, Context, SkillResult, skill


@skill(start="the camera can see the surface",
       success="the surface holds exactly what `expect` says: 'clear' (nothing on it) or 'occupied'",
       recovery="if not clear, run the clearing task again or ask a person; never start a print on an occupied bed",
       tags=("perception", "printer", "safety"))
def inspect_surface(ctx: Context, item: str, camera: str = "printer_cam", expect: str = "clear",
                    on_fixture: str | None = None):
    """Photograph a surface and check whether anything is on it; with on_fixture, also that
    the surface item itself is where it belongs (e.g. the steel sheet on the heatbed).
    The image is saved with the run so an LLM judge (or a person) can confirm what the check says."""
    frames = ctx.rec.snapshot(f"inspect_{item}", cameras=[camera]) if ctx.rec else []
    on = ctx.world.resting_on(item)
    clear = len(on) == 0
    ok = clear if expect == "clear" else not clear
    checks = [Check(f"surface_{expect}", ok, on, expect, "sim_state",
                    real_robot="detector on the printer camera image (not built yet); the LLM judge looks at the image meanwhile")]
    in_place = True
    if on_fixture:
        # seated, not merely touching: a sheet lying skewed on the bed must not pass
        err = ctx.world.seat_error(item, on_fixture)
        in_place = ctx.world.seated(item, on_fixture)
        checks.append(Check("surface_item_in_place", in_place, {k: round(v, 2) for k, v in err.items()},
                            "seated on " + on_fixture + ": < 2 mm, < 1 deg turned, flat", "sim_state",
                            real_robot="same camera image: the sheet's outline matches the bed's"))
    ctx.memory.setdefault("surface_clear", {})[item] = clear and in_place
    p, _ = ctx.world.pose(item)
    ctx.tools.mark_seen(item, p)
    return SkillResult.from_checks(checks, "inspect:", {"image": frames, "objects_on_surface": on})
