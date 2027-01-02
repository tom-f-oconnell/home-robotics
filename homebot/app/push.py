"""Messages that reach a locked phone, also away from home: through Google's push service (Firebase Cloud Messaging), which passes those for an iPhone on to Apple.

It needs a project in the person's own Google account, and nothing is sent without one. Two files go into ~/.config/homebot/push/, never into the repository:

    server.json   the key of a service account (Firebase console > Project settings > Service accounts > Generate new private key). Secret
    app.json      what the app needs to sign in to the project; not secret:
                  {"projectId": "...", "messagingSenderId": "...", "apiKey": "...", "android": "1:...:android:...", "ios": "1:...:ios:..."}

The hub gives app.json to paired phones, each sends back its address (a token), and from then on alerts go there as well. homebot/alerts.py decides when:
an alarm is repeated every 5 minutes until somebody has read it, and everything is tried again after a gap in the internet.

Without a Google project, ntfy does the same job through an app of its own: see homebot/alerts.py. Both at once work too.

What Google gets to see: the title and the text of each alert, such as "The mug is on the coffee table". No map, no pictures, no address.
"""

from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .. import alerts
from .files import read, write

CONFIG = Path.home() / ".config/homebot/push"
SCOPE = "https://www.googleapis.com/auth/firebase.messaging"
SIGN_IN, SEND = "https://oauth2.googleapis.com/token", "https://fcm.googleapis.com"  # fixed here, and not taken from the key's file


class Gone(Exception):
    """The app was removed from that phone."""


def _b64(x) -> str:
    return base64.urlsafe_b64encode(x if isinstance(x, bytes) else json.dumps(x, separators=(",", ":")).encode()).rstrip(b"=").decode()


class Google:
    def __init__(self, server: dict, sign_in=SIGN_IN, send=SEND, clock=time.time):
        from cryptography.hazmat.primitives.serialization import load_pem_private_key

        self.project, self.mail, self.key = server["project_id"], server["client_email"], load_pem_private_key(server["private_key"].encode(), None)
        self.sign_in, self.send, self.clock = sign_in, send, clock
        self._pass = ("", 0.0)  # the access token and when it ends
        self._web = urllib.request.build_opener(alerts._StaysHere)

    def _ask(self, url, body, head):
        try:
            with self._web.open(urllib.request.Request(url, body, head, method="POST"), timeout=10) as r:
                return json.loads(r.read(1 << 20) or b"{}")
        except urllib.error.HTTPError as e:
            said = e.read(65536).decode(errors="replace")
            if e.code == 404 or "UNREGISTERED" in said:
                raise Gone() from None
            if e.code == 401:
                self._pass = ("", 0.0)
            raise RuntimeError(f"Google answered {e.code}: {said[:200]}") from None

    def _allowed(self) -> str:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding

        now = self.clock()
        if self._pass[1] < now + 60:
            text = _b64({"alg": "RS256", "typ": "JWT"}) + "." + _b64({"iss": self.mail, "scope": SCOPE, "aud": SIGN_IN, "iat": int(now), "exp": int(now) + 3600})
            signed = text + "." + _b64(self.key.sign(text.encode(), padding.PKCS1v15(), hashes.SHA256()))
            got = self._ask(self.sign_in, urllib.parse.urlencode({"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": signed}).encode(),
                            {"Content-Type": "application/x-www-form-urlencoded"})
            self._pass = got["access_token"], now + float(got.get("expires_in", 3600))
        return self._pass[0]

    def tell(self, token: str, title: str, text: str, urgent: bool):
        msg = {"token": token, "notification": {"title": title, "body": text},
               "android": {"priority": "HIGH", "notification": {"channel_id": "alarm" if urgent else "alerts", "sound": "default"}},
               "apns": {"headers": {"apns-priority": "10"}, "payload": {"aps": {"sound": "default", "interruption-level": "time-sensitive" if urgent else "active"}}}}
        self._ask(f"{self.send}/v1/projects/{self.project}/messages:send", json.dumps({"message": msg}).encode(),
                  {"Content-Type": "application/json", "Authorization": f"Bearer {self._allowed()}"})


class Push:
    """The phones' addresses, and the way to them. paired: () -> ids of the phones that may still hear anything."""

    def __init__(self, folder, paired, config=CONFIG, google=Google):
        self.file, self.paired, self._lock = Path(folder) / "push.json", paired, threading.Lock()
        server, self.app = read(Path(config) / "server.json"), read(Path(config) / "app.json")
        self.google = google(server) if server and self.app else None
        self.alerts = alerts.Alerts(post=self.post) if self.google else None

    def add(self, phone: str, token: str):
        if not isinstance(token, str) or not 20 <= len(token) <= 4096:
            raise ValueError("no address")
        with self._lock:
            write(self.file, {**{p: t for p, t in self._all().items() if t != token}, phone: token}, 0o600)

    def _all(self) -> dict:
        ids = set(self.paired())
        return {p: t for p, t in (read(self.file) or {}).items() if p in ids}

    def post(self, msg: dict):
        """For Alerts: to every phone. It counts as sent once one of them has it."""
        why, got, all_ = None, 0, self._all()
        for phone, token in all_.items():
            try:
                self.google.tell(token, msg["title"], msg["message"], msg["priority"] == alerts.PRIORITY["alarm"])
                got += 1
            except Gone:
                with self._lock:
                    write(self.file, {p: t for p, t in self._all().items() if t != token}, 0o600)
            except Exception as e:  # noqa: BLE001
                why = e
        if why is not None and not got:
            raise why

    def send(self, level, text, key):
        """A "note" is only for the list in the app."""
        if level in alerts.PRIORITY:
            for a in (self.alerts, alerts):
                if a is not None:
                    a.send(level, text, key)

    def read(self, keys):
        """Somebody has seen these."""
        for k in keys:
            for a in (self.alerts, alerts):
                if a is not None:
                    a.clear(k, "Seen")
