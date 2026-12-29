"""The reaching poses that the README shows still follow the rules they were searched with."""

import json
from pathlib import Path

import numpy as np
import pytest

from robot.cad import reach

SAVED = json.loads((Path(reach.__file__).parent / "reach.json").read_text())


@pytest.mark.parametrize("key", SAVED["reach"])
def test_saved_pose_is_free_and_as_deep_as_stated(key):
    found = SAVED["reach"][key]
    robot, shelf = key.rsplit("_", 1)
    s = reach.Search(robot, SAVED["lift_extra"], SAVED["first"], SAVED["second"], int(shelf), not found["arrives"])
    depth, bad = s.score(np.array(found["v"]))
    assert bad < 1e-6
    assert depth == pytest.approx(found["depth"], abs=1e-4)
