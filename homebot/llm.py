"""The model connection, swappable. Everything that asks an LLM for something goes
through `get_backend(name).complete(prompt, images, json_schema)` and gets text back, so
the same judge or task-writing prompt can run on:

  claude-code   Claude Code on this computer, non-interactively (`claude -p`). Uses
                whatever that Claude Code is signed in with, including a Claude plan.
                Nothing to configure beyond `claude` being installed and signed in.
  anthropic     The Claude API through the official SDK. Needs `pip install anthropic`
                and credentials (`ant auth login`, or ANTHROPIC_API_KEY).
  local         A small model on the LAN behind an OpenAI-compatible server (Ollama,
                llama.cpp, vLLM). See llm_local.py. Fine for simple judging or for
                turning a spoken request into a saved task; not for writing skills.
  manual        No model call: writes the prompt and image list to a file and reads the
                answer from a file. This is how the first judgements in this repo were
                made (by Claude in a chat thread, looking at the same files).

For interactive work the model does not go through this file at all: Claude Code
connects to homebot.mcp_server and calls its tools (see docs/task-learning.md).

Status: `claude-code` and `anthropic` are written from the current CLI help and SDK
documentation but have not been run end to end, because the sandbox this was written
in has no Claude sign-in. `manual` and `local` (against a fake server) are tested.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path

DEFAULT_CLAUDE_MODEL = "claude-opus-5-6"


class LLMError(RuntimeError):
    pass


class LLM:
    name = "base"
    model = ""

    def complete(self, prompt: str, images=(), json_schema: dict | None = None) -> str:
        """Return the model's reply as text (JSON text when json_schema is given)."""
        raise NotImplementedError


# ------------------------------------------------------------------------ Claude API
class AnthropicAPI(LLM):
    """Claude through the Anthropic SDK (Messages API).

    Notes for whoever runs this:
      * Claude Opus 5.6 needs 30-day data retention on the account; under zero data
        retention use --model claude-opus-5-5.
      * Refusal fallbacks are switched on (`fallbacks="default"`): if a safety
        classifier declines a request, the API reruns it on a fallback model in the
        same call. Remove the two marked lines to turn that off.
      * Thinking is always on for this model; `effort` sets how much (default here:
        medium).
    """

    name = "anthropic"

    def __init__(self, model: str | None = None, effort: str = "medium", max_tokens: int = 16000):
        try:
            import anthropic
        except ImportError as e:  # optional dependency
            raise LLMError("pip install anthropic   (then: ant auth login   # or set ANTHROPIC_API_KEY)") from e
        self._anthropic = anthropic
        self.client = anthropic.Anthropic()  # credentials come from the environment or `ant auth login`
        self.model = model or DEFAULT_CLAUDE_MODEL
        self.effort = effort
        self.max_tokens = max_tokens

    def complete(self, prompt, images=(), json_schema=None):
        content = []
        for p in images:
            p = Path(p)
            media = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}[p.suffix.lstrip(".").lower()]
            content.append({"type": "text", "text": f"Image: {p.name}"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": media,
                                                        "data": base64.standard_b64encode(p.read_bytes()).decode()}})
        content.append({"type": "text", "text": prompt})
        output_config = {"effort": self.effort}
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        anthropic = self._anthropic
        last = None
        for _ in range(2):  # one resend if the output never matched the schema
            try:
                resp = self.client.beta.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    output_config=output_config,
                    betas=["server-side-fallback-2026-07-01"],  # refusal fallbacks (see class docstring)
                    fallbacks="default",                        # refusal fallbacks
                    messages=[{"role": "user", "content": content}],
                )
            except anthropic.AuthenticationError as e:
                raise LLMError("Claude API credentials missing or invalid: run `ant auth login` "
                               "or set ANTHROPIC_API_KEY") from e
            except anthropic.RateLimitError as e:
                raise LLMError("Claude API rate limit still hit after the SDK's retries; try again later") from e
            except anthropic.APIStatusError as e:
                raise LLMError(f"Claude API error {e.status_code}: {e.message}") from e
            except anthropic.APIConnectionError as e:
                raise LLMError("could not reach the Claude API (network)") from e
            last = resp.stop_reason
            if resp.stop_reason == "end_turn":
                texts = [b.text for b in resp.content if b.type == "text"]
                if texts:
                    return texts[-1]  # with structured output the JSON is the last text block
            if resp.stop_reason == "refusal":
                d = resp.stop_details
                raise LLMError(f"the model declined ({getattr(d, 'category', None)}): {getattr(d, 'explanation', '')}")
            if resp.stop_reason != "schema_enforcement_failed":
                break
        raise LLMError(f"no usable output from {self.model}: stop_reason={last}")


# ------------------------------------------------------------- Claude Code (sign-in)
class ClaudeCode(LLM):
    """`claude -p`: Claude Code run once, without a chat window, on this computer. It reads
    the images itself with its Read tool (restricted to the folders that hold them), so
    this works with a Claude plan sign-in and no API key."""

    name = "claude-code"

    def __init__(self, model: str | None = None, timeout_s: int = 600, max_budget_usd: float | None = None):
        self.exe = shutil.which("claude")
        if not self.exe:
            raise LLMError("Claude Code is not installed on this computer (no `claude` on PATH)")
        self.model = model or "opus"  # Claude Code alias for the latest Opus; or a full model id
        self.timeout_s = timeout_s
        self.max_budget_usd = max_budget_usd

    def complete(self, prompt, images=(), json_schema=None):
        images = [Path(p).resolve() for p in images]
        if images:
            prompt = (prompt + "\n\nLook at each of these image files with the Read tool before answering:\n"
                      + "\n".join(str(p) for p in images))
        cmd = [self.exe, "-p", prompt, "--output-format", "json", "--model", self.model,
               "--tools", "Read", "--allowedTools", "Read", "--strict-mcp-config", "--no-session-persistence"]
        for d in sorted({str(p.parent) for p in images}):
            cmd += ["--add-dir", d]
        if json_schema is not None:
            cmd += ["--json-schema", json.dumps(json_schema)]
        if self.max_budget_usd:
            cmd += ["--max-budget-usd", str(self.max_budget_usd)]
        cwd = str(images[0].parent) if images else None
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s, cwd=cwd)
        except subprocess.TimeoutExpired as e:
            raise LLMError(f"claude -p did not finish in {self.timeout_s} s") from e
        try:
            res = json.loads(out.stdout)
        except json.JSONDecodeError as e:
            raise LLMError(f"claude -p gave no JSON (exit {out.returncode}): {out.stderr[-500:] or out.stdout[-500:]}") from e
        if res.get("is_error"):
            raise LLMError(f"claude -p failed: {res.get('result')}")
        structured = res.get("structured_output")
        if isinstance(structured, (dict, list)):
            return json.dumps(structured)
        return res.get("result") or ""


# ---------------------------------------------------------------------------- manual
class Manual(LLM):
    """No model call. Writes <dir>/judge_prompt.md (prompt + image list) and returns the
    contents of <dir>/judge_answer.json, which a person or a chat-based model writes."""

    name = "manual"
    model = "none (answer written by hand)"

    def __init__(self, work_dir: str | Path | None = None, **_):
        self.work_dir = Path(work_dir) if work_dir else None

    def complete(self, prompt, images=(), json_schema=None):
        d = self.work_dir or (Path(images[0]).parent if images else Path.cwd())
        q, a = d / "judge_prompt.md", d / "judge_answer.json"
        q.write_text(prompt + "\n\nImages to look at:\n" + "\n".join(f"- {p}" for p in images) + "\n")
        if not a.exists():
            raise LLMError(f"manual judge: read {q}, write the answer to {a}, then run this again")
        return a.read_text()


def get_backend(name: str = "manual", model: str | None = None, **kw) -> LLM:
    name = (name or os.environ.get("HOMEBOT_LLM", "manual")).lower()
    if name in ("anthropic", "claude-api", "api"):
        return AnthropicAPI(model, **kw)
    if name in ("claude-code", "claude-cli", "claude"):
        return ClaudeCode(model, **kw)
    if name in ("local", "openai-compat", "ollama"):
        from .llm_local import LocalServer

        return LocalServer(model, **kw)
    if name == "manual":
        return Manual(**kw)
    raise LLMError(f"unknown LLM backend {name!r}: use claude-code, anthropic, local or manual")
