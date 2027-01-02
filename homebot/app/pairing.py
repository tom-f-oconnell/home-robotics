"""Which phones may steer the robot, and how a new one gets in.

    p = Pairing(folder)                 # folder/keys: the robot's certificate and id, made at the first run and never shown to anybody
    p.sticker(addresses)                # what the QR code on the robot says: its id, its certificate's fingerprint and a long secret
    p.let_in(addresses)                 # a fresh code for one more phone, for 10 minutes: a paired phone asks for it and shows it

The phone talks only to a server with exactly that certificate, so nobody in between can listen or answer. Then it proves that it knows the secret, and
leaves a key of its own that it made itself. From then on it shows with that key who it is, and can be removed without touching the other phones.

The sticker's secret works only within OPEN_S after the robot was switched on, and only while no phone is paired: a visitor's photo of it is worth nothing. If
every phone is lost: `python -m homebot.app pair`, typed on the robot's own computer.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import ssl
import time
from pathlib import Path
from urllib.parse import urlencode

from .files import read, write

OPEN_S = 600.0  # s
TRIES = 5  # wrong secrets, after which nobody gets in until the next start or the next code


def b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def code(key: bytes, *parts) -> str:
    """Proof of knowing `key`, for these parts and no others."""
    h = hmac.new(key, digestmod=hashlib.sha256)
    for p in parts:
        p = p.encode() if isinstance(p, str) else p
        h.update(len(p).to_bytes(4, "big") + p)
    return b64(h.digest())


def private(path: Path, raw: bytes):
    """A file that only this user can read."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)


def certificate(folder: Path, name: str):
    """(certificate file, key file, fingerprint), made once."""
    cert, key = folder / "cert.pem", folder / "key.pem"
    from cryptography import x509

    if not (cert.exists() and key.exists()):
        import datetime

        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        k = ec.generate_private_key(ec.SECP256R1())
        who = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
        start = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)  # a Pi that has just been switched on may not know the date
        c = (x509.CertificateBuilder().subject_name(who).issuer_name(who).public_key(k.public_key()).serial_number(x509.random_serial_number())
             .not_valid_before(start).not_valid_after(start + datetime.timedelta(days=365 * 30)).sign(k, hashes.SHA256()))
        private(key, k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        private(cert, c.public_bytes(serialization.Encoding.PEM))
    from cryptography.hazmat.primitives import serialization

    der = x509.load_pem_x509_certificate(cert.read_bytes()).public_bytes(serialization.Encoding.DER)
    return cert, key, b64(hashlib.sha256(der).digest())


class Pairing:
    def __init__(self, folder, clock=time.time, name="Robot"):
        self.folder, self.clock, self.name = Path(folder), clock, name
        keys = self.folder / "keys"
        if not (keys / "id").exists():
            private(keys / "id", secrets.token_hex(4).encode())
            private(keys / "sticker", b64(secrets.token_bytes(24)).encode())
        self.id = (keys / "id").read_text()
        self._sticker = (keys / "sticker").read_text()
        self.cert, self.key, self.fingerprint = certificate(keys, f"homebot-{self.id}")
        self.started, self.wrong = clock(), 0

    def tls(self) -> ssl.SSLContext:
        c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        c.minimum_version = ssl.TLSVersion.TLSv1_2
        c.load_cert_chain(self.cert, self.key)
        return c

    # ------------------------------------------------------------------ the phones
    @property
    def phones(self) -> dict:
        return read(self.folder / "keys" / "phones.json", {})

    def _save(self, phones):
        write(self.folder / "keys" / "phones.json", phones, mode=0o600)

    def listed(self) -> list:
        """For the app: no keys."""
        return [{"id": i, "name": p["name"], "since": p["since"]} for i, p in self.phones.items()]

    def remove(self, id):
        p = self.phones
        p.pop(id, None)
        self._save(p)

    # ------------------------------------------------------------------ the codes
    def _uri(self, secret, addresses):
        return "homebot://robot?" + urlencode({"id": self.id, "n": self.name, "fp": self.fingerprint, "s": secret, "at": ",".join(addresses)})

    def sticker(self, addresses=()) -> str:
        return self._uri(self._sticker, addresses)

    def let_in(self, addresses=()) -> str:
        s = b64(secrets.token_bytes(24))
        write(self.folder / "keys" / "open.json", {"secret": s, "until": self.clock() + OPEN_S}, mode=0o600)  # a file, so that `python -m homebot.app pair` can write it too
        self.wrong = 0
        return self._uri(s, addresses)

    def secrets_now(self) -> list:
        """The secrets that let a phone in at the moment."""
        if self.wrong >= TRIES:
            return []
        out, o = [], read(self.folder / "keys" / "open.json")
        if o and self.clock() < o["until"] < self.clock() + OPEN_S + 1:
            out.append(o["secret"])
        if not self.phones and 0 <= self.clock() - self.started < OPEN_S:
            out.append(self._sticker)
        return out

    # ------------------------------------------------------------------ at the door
    def enter(self, nonce: str, msg: dict) -> str:
        """Lets a phone in, by its key or with a secret, and returns its id. Raises PermissionError with what to tell the person."""
        if "login" in msg:
            p = self.phones.get(str(msg["login"].get("phone")))
            if p is None or not hmac.compare_digest(code(unb64(p["key"]), "login", nonce, self.fingerprint), str(msg["login"].get("code"))):
                raise PermissionError("This phone isn't paired with the robot any more")
            return str(msg["login"]["phone"])
        ask = msg.get("pair")
        if not isinstance(ask, dict):
            raise PermissionError("Pair this phone first")
        name, key = " ".join(str(ask.get("name", "Phone")).split())[:40] or "Phone", str(ask.get("key"))
        if len(unb64(key)) < 24:
            raise PermissionError("The app sent no proper key")
        now = self.secrets_now()
        if not now:
            raise PermissionError("The robot isn't letting anybody in now. Switch it off and on again, or ask a phone that is paired for a code")
        good = next((s for s in now if hmac.compare_digest(code(unb64(s), "pair", nonce, self.fingerprint, name, key), str(ask.get("code")))), None)
        if good is None:
            self.wrong += 1
            raise PermissionError("That code isn't right, or has been used")
        phones, id = self.phones, secrets.token_hex(4)
        phones[id] = {"name": name, "key": key, "since": round(self.clock())}
        self._save(phones)
        (self.folder / "keys" / "open.json").unlink(missing_ok=True)  # each code lets in one phone
        return id


def show(uri: str):
    """The QR code on this terminal."""
    try:
        import segno

        segno.make(uri, error="m").terminal(compact=True)
    except ImportError:
        print("(pip install segno shows this as a QR code)")
    print(uri)
