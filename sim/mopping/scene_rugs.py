"""The mopping scene (scene_chairs.py) with a floor of photographed wood, tiles or marble, and a rug, a bath mat and a runner on it that must
stay dry, for the task mop_room_rugs. Which photos are used follows from the seed; the robot is told nothing of them."""

from sim.mopping import scene, scene_chairs


def setup(seed, run_dir):
    return scene.setup(seed, run_dir, movable=(scene_chairs.CHAIR,), rugs={"kinds": ("rug", "mat", "runner")})


CHECKS = {**scene_chairs.CHECKS, "no_carpet_got_wet": scene._dry_carpet}
PROXIES = scene_chairs.PROXIES + (
    "rugs only show: the wheels don't climb them, and nothing bunches up",
    "floors and rugs are photographed materials; how large their patterns are is a guess",
    "drips from the lifted pad are not simulated",
)
