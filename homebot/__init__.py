"""Skill library, house tool database, run diagnostics and LLM interface for teaching
the robot new tasks. See docs/task-learning.md."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must be set before mujoco loads
