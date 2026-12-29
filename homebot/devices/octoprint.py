"""OctoPrint REST client, and an in-process mock with the same endpoints for simulation.

Endpoints used (docs.octoprint.org/en/main/api): GET /api/printer (state, temperatures),
GET /api/job, POST /api/job {"command": "start"|"cancel"|...},
POST /api/printer/command {"commands": ["G1 Z150"]},
POST /api/files/local/<path> {"command": "select", "print": true}.
The real client sends the key in the X-Api-Key header.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request


class OctoPrintClient:
    def __init__(self, base_url: str, api_key: str | None = None, transport=None, timeout=10):
        self.base = base_url.rstrip("/")
        self.key = api_key or os.environ.get("OCTOPRINT_API_KEY", "")
        self.transport = transport  # a MockOctoPrint in simulation
        self.timeout = timeout
        self.log = []  # (method, path, body, status) for the run's diagnostics

    def request(self, method: str, path: str, body: dict | None = None):
        if self.transport is not None:
            status, data = self.transport.handle(method, path, body)
        else:
            req = urllib.request.Request(self.base + path, method=method,
                                         data=None if body is None else json.dumps(body).encode(),
                                         headers={"X-Api-Key": self.key, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                status, raw = r.status, r.read()
            data = json.loads(raw) if raw else None
        self.log.append((method, path, body, status))
        return status, data

    # convenience
    def printer(self):
        return self.request("GET", "/api/printer")[1]

    def job(self):
        return self.request("GET", "/api/job")[1]

    def gcode(self, *commands):
        return self.request("POST", "/api/printer/command", {"commands": list(commands)})[0]

    def select_and_print(self, path: str):
        return self.request("POST", f"/api/files/local/{path}", {"command": "select", "print": True})[0]


class MockOctoPrint:
    """Just enough printer state for the print-bed task. `on_z(z_mm)` lets the simulator
    move the gantry when a G1 Z command arrives."""

    def __init__(self, files=("next_part.gcode",), on_z=None, bed_temp=25.0):
        self.files = set(files)
        self.state = "Operational"
        self.job_file = None
        self.z_mm = 150.0
        self.bed_temp = bed_temp
        self.on_z = on_z

    def handle(self, method, path, body):
        if method == "GET" and path == "/api/printer":
            return 200, {"state": {"text": self.state, "flags": {"operational": True, "printing": self.state == "Printing",
                                                                  "ready": self.state == "Operational"}},
                         "temperature": {"bed": {"actual": self.bed_temp, "target": 0.0},
                                         "tool0": {"actual": 25.0, "target": 0.0}}}
        if method == "GET" and path == "/api/job":
            return 200, {"job": {"file": {"name": self.job_file}}, "state": self.state,
                         "progress": {"completion": 0.0 if self.state == "Printing" else None}}
        if method == "POST" and path == "/api/printer/command":
            if self.state == "Printing":
                return 409, {"error": "Printer is busy"}
            for c in body.get("commands", []):
                m = re.search(r"\bZ(-?[\d.]+)", c)
                if c.startswith(("G1", "G0")) and m:
                    self.z_mm = float(m.group(1))
                    if self.on_z:
                        self.on_z(self.z_mm)
            return 204, None
        if method == "POST" and path.startswith("/api/files/local/"):
            name = path.split("/api/files/local/", 1)[1]
            if name not in self.files:
                return 404, {"error": "File not found"}
            if self.state != "Operational":
                return 409, {"error": "Printer is not operational"}
            self.job_file = name
            if body.get("print"):
                self.state = "Printing"
            return 204, None
        if method == "POST" and path == "/api/job":
            if body.get("command") == "cancel":
                self.state = "Operational"
            return 204, None
        return 404, {"error": f"not mocked: {method} {path}"}
