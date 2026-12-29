"""Run a practice session (with the simulated stand-in until there is a driver for a robot).

    python -m homebot.practice.run laundry --robot tall_stock_gripper --attempts 6 --data ~/practice
    python -m homebot.practice.run dishes --robot pitch --item mug --attempts 6 --data ~/practice
    python -m homebot.practice.run laundry --strategy random,laundry_v2      # compare two, taking turns

End a session early by creating a file called STOP in its folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .choose import Strategy
from .record import Settings, _plain, write_json
from .robot_api import OnlySensors
from .session import Limits, Session
from .stations import Home

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=("laundry", "dishes"))
    ap.add_argument("--robot", default="tall_stock_gripper", help="a design from robot/aharobot/variants.py")
    ap.add_argument("--home", type=Path, help="YAML with the places (default: the example for the task)")
    ap.add_argument("--data", type=Path, default=Path("practice_data"))
    ap.add_argument("--name", help="session folder name (default: date, time and task)")
    ap.add_argument("--strategy", default="random", help="names from strategies/ or files, comma-separated to take turns")
    ap.add_argument("--attempts", type=int, default=10)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--within", action="store_true", help="laundry: only move things around inside the bag")
    ap.add_argument("--pieces", type=int, default=3, help="stand-in: pieces of laundry")
    ap.add_argument("--item", default="mug", help="dishes: what is on the counter")
    ap.add_argument("--detector", action="store_true", help="dishes: find the dish with the neural detector (slow without a GPU) "
                    "instead of by what changed since a picture of the empty counter")
    ap.add_argument("--help-times", dest="help", type=int, default=3, help="stand-in: how often a person puts the dish or the laundry back when the robot asks")
    ap.add_argument("--film", type=Path, help="stand-in: also save a video of the scene from outside")
    ap.add_argument("--no-video", action="store_true", help="save no video or depth clip (faster in simulation)")
    a = ap.parse_args(argv)
    from . import standin

    home = Home.load(a.home or HERE / "homes" / f"{a.task}_example.yaml")
    if a.task == "laundry":
        from .laundry import Laundry

        real = standin.StandIn(standin.laundry_scene(home, a.seed, a.pieces), a.robot, home.base, a.seed)
        real.wait(2.0)  # the pieces fall into the bag
        real.remember_laundry()
        robot = OnlySensors(real)
        task, referee = Laundry(home, robot, within=a.within), standin.LaundryReferee(real, home)
    else:
        from . import dishes

        real = standin.dish_stand_in(home, a.item, a.robot, a.seed)
        robot = OnlySensors(real)
        find = dishes.Finder(home.stations["counter"], None if a.detector else real.empty_counter)
        task, referee = dishes.Dishes(home, robot, a.item, find), standin.DishReferee(real, a.item, home)
    settings = Settings()
    settings.video_hz, settings.depth_hz = (0, 0) if a.no_video else (5, 1)  # rendering is slow without a GPU
    if a.film:
        real.film = (standin.audience(a.task), [])
    asked = []

    def ask(message):
        """The stand-in's person: puts the dish or the laundry back, a few times."""
        asked.append(message)
        print(json.dumps(dict(asked=message)), flush=True)
        if len(asked) > a.help:
            return False
        real.person_helps()
        return True

    s = Session(robot, task, a.data, [Strategy.load(x) for x in a.strategy.split(",")], Limits(a.attempts, a.minutes), settings, a.seed, a.name, ask)

    def after(attempt):
        attempt["truth"] = referee(attempt)
        write_json(s.dir / attempt["id"].split("/")[1] / "attempt.json", attempt)
        ev = attempt["evidence"]
        print(json.dumps(dict(id=attempt["id"], move=attempt["move"], outcome=attempt["outcome"], flags=attempt["flags"],
                              truth=attempt["truth"]["worked"], seconds=attempt["seconds"], mb=round(attempt["bytes"] / 1e6, 1),
                              evidence={k: v for k, v in ev.items() if not k.startswith("effort")}), default=_plain), flush=True)

    try:
        meta = s.run(after)
    finally:
        if a.film and real.film[1]:
            import imageio.v2 as imageio

            imageio.mimsave(a.film, real.film[1], fps=20, macro_block_size=8)
    print(json.dumps(meta))
    return s


if __name__ == "__main__":
    main()
