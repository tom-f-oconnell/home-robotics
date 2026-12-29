"""A small model on the LAN behind an OpenAI-compatible chat endpoint (Ollama,
llama.cpp's server, vLLM). Not Claude: this is the "small local LLM" option, for jobs
like a quick first-pass judgement or matching "mop the kitchen" to a saved task.

    HOMEBOT_LOCAL_URL=http://gpu-box.lan:11434/v1  HOMEBOT_LOCAL_MODEL=qwen2.5vl:7b

Images are only useful with a vision model. The JSON schema is put in the prompt (local
servers differ in how they enforce schemas), and the reply is checked by the caller.
Tested only against a fake server (tests/test_homebot.py), not a real one.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from .llm import LLM, LLMError


class LocalServer(LLM):
    name = "local"

    def __init__(self, model: str | None = None, base_url: str | None = None, timeout_s: int = 300):
        self.base = (base_url or os.environ.get("HOMEBOT_LOCAL_URL", "http://localhost:11434/v1")).rstrip("/")
        self.model = model or os.environ.get("HOMEBOT_LOCAL_MODEL", "")
        if not self.model:
            raise LLMError("local backend: pass --model or set HOMEBOT_LOCAL_MODEL")
        self.timeout_s = timeout_s

    def complete(self, prompt, images=(), json_schema=None):
        content = [{"type": "text", "text": prompt}]
        for p in images:
            b64 = base64.standard_b64encode(Path(p).read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        body = {"model": self.model, "messages": [{"role": "user", "content": content}], "stream": False}
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {os.environ.get('HOMEBOT_LOCAL_KEY', 'none')}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                data = json.loads(r.read())
        except urllib.error.URLError as e:
            raise LLMError(f"local model server at {self.base} not reachable: {e}") from e
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected reply from local server: {str(data)[:300]}") from e
