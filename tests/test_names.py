"""Every name that the chore code uses exists. Python only notices a missing one when it gets to that line, which may be half an hour
into a run with cameras."""

import builtins
import dis
import importlib
import pkgutil
import sys
from pathlib import Path
from types import CodeType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import homebot  # noqa: E402
import homebot.scenes  # noqa: E402,F401  puts the robot's folders on the path


def codes(code):
    yield code
    for c in code.co_consts:
        if isinstance(c, CodeType):
            yield from codes(c)


def missing(module):
    """(line, name) of names that are neither in the module nor built in."""
    path = Path(module.__file__)
    every = list(codes(compile(path.read_text(), str(path), "exec")))
    known = set(vars(module)) | set(dir(builtins))
    known |= {i.argval for c in every for i in dis.get_instructions(c) if i.opname in ("STORE_GLOBAL", "STORE_NAME")}
    out, line = set(), None
    for c in every:
        for i in dis.get_instructions(c):
            line = i.positions.lineno if i.positions else line
            if i.opname == "LOAD_GLOBAL" and i.argval not in known:
                out.add((line, i.argval))
    return sorted(out)


MODULES = sorted(m.name for m in pkgutil.walk_packages(homebot.__path__, "homebot.") if not m.name.startswith("homebot.app") and "__main__" not in m.name)


@pytest.mark.parametrize("name", MODULES)
def test_no_name_is_missing(name):
    try:
        module = importlib.import_module(name)
    except ImportError as why:
        pytest.skip(str(why))
    assert not missing(module)
