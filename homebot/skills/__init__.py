"""The skill library. Importing this registers every tested skill in homebot.core.SKILLS:
the hand-written ones (manipulation, devices, perception) and promoted ones in learned/.

Candidate skills (written by an LLM, not yet promoted) live in candidates/ and are only
loaded by load_candidates(). They run in simulation only.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

from . import devices, manipulation, perception, play, tidy  # noqa: F401

HERE = Path(__file__).resolve().parent
ALLOWED_IMPORTS = ("numpy", "math", "homebot.core", "homebot.robot", "homebot.skills.manipulation")
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "getattr",
                   "setattr", "delattr", "vars", "breakpoint"}


def _load_dir(sub: str) -> list[str]:
    names = []
    for f in sorted((HERE / sub).glob("*.py")):
        if f.name != "__init__.py":
            importlib.import_module(f"homebot.skills.{sub}.{f.stem}")
            names.append(f.stem)
    return names


_load_dir("learned")


def load_candidates() -> list[str]:
    """Import every file in candidates/ (registering its skills). Returns the file stems."""
    return _load_dir("candidates")


def lint_skill_code(code: str, name: str) -> list[str]:
    """Problems with proposed skill code. This catches mistakes and obvious misuse (file
    or network access, running programs); it is NOT a security sandbox. Anyone who lets
    an LLM's code run should read it, and should run it in simulation first."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error line {e.lineno}: {e.msg}"]
    errs = []
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS:
                    errs.append(f"line {node.lineno}: import {a.name} not allowed (allowed: {', '.join(ALLOWED_IMPORTS)})")
        elif isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            if mod not in ALLOWED_IMPORTS:
                errs.append(f"line {node.lineno}: from {mod} import ... not allowed (use absolute imports from: "
                            f"{', '.join(ALLOWED_IMPORTS)})")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            errs.append(f"line {node.lineno}: {node.id}() is not allowed in a skill")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            errs.append(f"line {node.lineno}: access to {node.attr} is not allowed")
        elif isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and getattr(dec.func, "id", None) == "skill":
                    kw = {k.arg: k.value for k in dec.keywords}
                    status = kw.get("status")
                    if not (isinstance(status, ast.Constant) and status.value == "candidate"):
                        errs.append(f"line {node.lineno}: @skill(...) on {node.name} must say status=\"candidate\"")
                    for need in ("start", "success", "recovery"):
                        if need not in kw:
                            errs.append(f"line {node.lineno}: @skill(...) on {node.name} needs {need}=...")
                    if node.name == name:
                        found = True
                        if not ast.get_docstring(node):
                            errs.append(f"{name} needs a docstring (it is the description other tasks see)")
                        if not node.args.args or node.args.args[0].arg != "ctx":
                            errs.append(f"{name}'s first parameter must be ctx")
    if not found:
        errs.append(f"no function named {name} decorated with @skill(...)")
    return errs


def save_candidate(name: str, code: str, overwrite: bool = False) -> Path:
    if not name.isidentifier():
        raise ValueError("skill name must be a Python identifier")
    from ..core import SKILLS

    if name in SKILLS and SKILLS[name].status == "tested":
        raise ValueError(f"{name} is already a tested skill; pick another name")
    errs = lint_skill_code(code, name)
    if errs:
        raise ValueError("; ".join(errs))
    p = HERE / "candidates" / f"{name}.py"
    if p.exists() and not overwrite:
        raise FileExistsError(f"candidate {name} exists; pass overwrite to replace it")
    p.write_text(code if code.endswith("\n") else code + "\n")
    return p
