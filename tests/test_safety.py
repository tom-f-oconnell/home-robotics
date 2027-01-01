import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "robot" / "aharobot"), str(ROOT / "sim" / "safety")]
import variants  # noqa: E402


def names(m):
    return {m.geom(i).name for i in range(m.ngeom)}


@pytest.mark.parametrize("robot", ["tall_onepost", "pitch_onepost", "tall_onepost_tray"])
def test_cover_is_optional(robot, monkeypatch):
    monkeypatch.delenv("HOMEBOT_COVER", raising=False)
    assert not any(n.startswith("cover") for n in names(variants.make_spec(robot).compile()))
    monkeypatch.setenv("HOMEBOT_COVER", "1")
    on = names(variants.make_spec(robot).compile())
    assert "cover_front" in on and ("cover_roof" in on) == (not robot.endswith("tray"))
    assert "cover_front" not in names(variants.make_spec(robot, cover=False).compile())


def test_a_cat_does_not_settle_on_the_cover():
    import settle

    assert settle.run("tall_onepost", False, 0.3, n=12)[0] >= 3
    assert settle.run("tall_onepost", True, 0.3, n=12)[0] <= 1
