"""House tool database: a YAML file people can edit, with a few queries for skills and
for the LLM (via the MCP server). Kept deliberately plain (no vector search): where things
are is a lookup, not a similarity question."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import yaml

DEFAULT = Path(__file__).resolve().parent / "data" / "house_tools.yaml"


class ToolDB:
    def __init__(self, path: str | Path = DEFAULT):
        self.path = Path(path)
        self.items = {it["id"]: it for it in yaml.safe_load(self.path.read_text())["items"]}

    def get(self, item_id: str) -> dict:
        if item_id not in self.items:
            raise KeyError(f"unknown item {item_id!r}; known: {sorted(self.items)}")
        return self.items[item_id]

    def find(self, text: str = "", kind: str | None = None) -> list[dict]:
        t = text.lower()
        out = []
        for it in self.items.values():
            blob = " ".join(str(v) for v in (it.get("name"), it.get("uses"), it.get("id"), it.get("notes"))).lower()
            if (not t or t in blob) and (kind is None or it.get("kind") == kind):
                out.append(it)
        return out

    def grasp(self, item_id: str, point: str):
        """(pos, approach, opening) of a grasp point in the item's frame."""
        gp = self.get(item_id)["grasp_points"][point]
        return np.array(gp["pos"], float), np.array(gp["approach"], float), np.array(gp["opening"], float)

    def feature(self, item_id: str, name: str) -> dict:
        return self.get(item_id)["features"][name]

    def keep_clear(self, item_id: str):
        """(centre, half sizes, R) in the world of the space to stay out of while the item
        runs: its `keep_clear` box, placed at the item's recorded location. None if the
        item has no such box or its location is not known."""
        it = self.get(item_id)
        kc, loc = it.get("keep_clear"), it.get("location", {})
        if not kc or "pos" not in loc or not loc.get("known", True):
            return None
        yaw = np.radians(loc.get("yaw_deg", 0.0))
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return np.array(loc["pos"], float) + R @ np.array(kc["center"], float), np.array(kc["half_size"], float), R

    def set_location(self, item_id: str, pos, yaw_deg: float | None = None, place: str | None = None,
                     save: bool = False):
        """Where an item lives (its home), e.g. after someone moved the bin. In simulation
        the scene calls this at the start of each run with the layout's true poses, which
        stands in for the robot looking around first."""
        loc = self.get(item_id).setdefault("location", {})
        loc.update({"pos": [round(float(v), 4) for v in pos], "known": True})
        if yaw_deg is not None:
            loc["yaw_deg"] = round(float(yaw_deg), 2)
        if place:
            loc["place"] = place
        if save:
            self.save()

    def mark_seen(self, item_id: str, pos, place: str | None = None, save: bool = False):
        it = self.get(item_id)
        it["seen"] = {"time": dt.datetime.now().isoformat(timespec="seconds"),
                      "pos": [round(float(v), 3) for v in pos], **({"place": place} if place else {})}
        if save:
            self.save()

    def save(self, path: str | Path | None = None):
        Path(path or self.path).write_text(yaml.safe_dump({"items": list(self.items.values())}, sort_keys=False))
