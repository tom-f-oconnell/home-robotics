"""The phone app's side on the robot: the hub that the app talks to. See README.md."""


def go_home(ctx, link) -> bool:
    """Arms folded, then to the dock. Whether it got there. The dock itself isn't designed: this ends where the base stood at the start, without
    the last slow centimetres onto contacts."""
    from ..core import run_skill
    from ..skills.tidy import drive

    run_skill(ctx, "tuck_arms", {"planned": True} if link.only_stand_by else {})
    fail = drive(ctx, link.dock, "home")
    if fail:
        link.alert("needs you", "It didn't find a clear way to its dock", "home")
    return fail is None
