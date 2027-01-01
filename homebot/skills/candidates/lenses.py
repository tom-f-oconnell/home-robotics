"""Candidate: do the head cameras' lenses need cleaning? If so the user is asked to, by ntfy."""

from pathlib import Path

from homebot.core import Check, SkillResult, skill

WAYS = ((0.0, 0.0), (0.6, 0.0), (-0.6, 0.0), (0.25, -0.25))  # pan, tilt (rad)
CLEAN = Path("~/.cache/homebot/lenses")


@skill(start="the robot stands still, best on its dock, in light enough to read by; the arms are folded",
       success="it could tell for every lens; whether one is dirty is in the outputs and the user has been asked to clean it",
       recovery="too dark or too bare a view: again by day, or from another place", hands="any", status="candidate", tags=("camera", "upkeep"))
def check_lenses(ctx, at: str = "", just_cleaned: bool = False, folder: str = str(CLEAN)):
    """Look four ways and compare the cameras with each other and, at a place it always stands the same way (at="dock"), with how the
    same view looked right after cleaning. just_cleaned: take this as that. Run it once a day from the dock."""
    from vision.aim import turn_head
    from vision.lens_check import LensCheck, tell, too_dark

    from homebot.eyes import sees

    if not sees(ctx):
        return SkillResult(False, [Check("has_cameras", False, source="robot")], "no_cameras")
    c, dark, kept = LensCheck(folder), 0, 0
    cam = ctx.world.camera("head_cam", None, "pair")
    cam.stand_still()
    for i, (pan, tilt) in enumerate(WAYS):
        turn_head(ctx.robot.ctrl, pan, tilt)
        ctx.world.b.refresh()
        f = cam.see(ctx.world.b.bd)
        dark += too_dark(f.light)
        if "right" in f.views:
            c.pair(f.views["left"], f.views["right"], light=f.light)
        if at and just_cleaned:
            kept += c.keep(f"{at} {i}", f.views, f.light)
        elif at:
            c.seen_before(f"{at} {i}", f.views, f.light)
    cam.stand_still(False)
    ctx.world.face_ahead()
    res = c.result()
    dirty = tell(res)
    told = [r for r in res if r.dirty is not None]
    return SkillResult.from_checks([Check("could_tell", bool(told), len(told), 1, "perception", f"{dark} of {len(WAYS)} views too dark"),
                                    *([Check("kept_as_clean", kept == len(WAYS), kept, len(WAYS), "perception")] if at and just_cleaned else [])],
                                   "lenses:", {"dirty": dirty, "words": [r.words for r in res]})
