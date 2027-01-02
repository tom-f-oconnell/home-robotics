"""Small JSON files that are never half written."""

from __future__ import annotations

import json
import os
from pathlib import Path


def write(path: Path, value, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".new")
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode), "w") as f:
        f.write(json.dumps(value))
    os.replace(new, path)


def read(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default
