"""Gets a robot into the home's Wi-Fi from the phone, over Bluetooth: for the first time, or after the Wi-Fi has changed.

    python -m homebot.app wifi          # on the robot's computer: offers it now, for 10 minutes. `run --lan` does so by itself when there is no network

The phone has scanned the robot's QR code, so both know a secret that was never on the air. Everything that matters crosses encrypted with a key made from
it, and only for that one time. Bluetooth is on only while the robot has no network, and only for as long as a phone may pair (pairing.OPEN_S).

Three values that a phone can read or write (bluez.py puts them on the air):

    HELLO   read    {"id": "1f2e3d4c", "nonce": "...", "v": 1}
    ASK     write   pieces of at most 180 bytes, each with one byte in front: 1 for the last one, else 0. Together: nonce (12) + AES-GCM({"ssid", "password"})
    ANSWER  read    nonce (12) + AES-GCM({"state": "waiting" | "joining" | "joined" | "failed", "why": "", "at": ["192.168.1.20:8131"]})

A phone that is paired already uses its own key instead of the code's secret, so that a new router doesn't mean pairing again.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import subprocess

from .pairing import code, unb64

SERVICE, HELLO, ASK, ANSWER = (f"5d1e000{k}-8c3b-4f6a-9b57-2f0a6c1d9e44" for k in range(4))
MOST = 2048  # bytes of a question
MINE, YOURS = b"homebot robot", b"homebot phone"  # who wrote it, so that nobody can send our own words back to us


def key_of(secret: str, nonce: str) -> bytes:
    return unb64(code(unb64(secret), "bluetooth", nonce))


def seal(key: bytes, value: dict, who: bytes) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    n = secrets.token_bytes(12)
    return n + AESGCM(key).encrypt(n, json.dumps(value, separators=(",", ":")).encode(), who)


def unseal(key: bytes, raw: bytes, who: bytes) -> dict | None:
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    try:
        return json.loads(AESGCM(key).decrypt(raw[:12], raw[12:], who))
    except (InvalidTag, ValueError):
        return None


def has_network() -> bool:
    """Whether this computer has a way out of itself."""
    try:
        return any(line.split()[1] == "00000000" for line in open("/proc/net/route").read().splitlines()[1:])
    except OSError:
        return True


def join(ssid: str, password: str) -> str:
    """Joins the Wi-Fi through NetworkManager, as Raspberry Pi OS has it. Returns why it didn't work, or ""."""
    def nm(*a, seconds=45):
        return subprocess.run(["nmcli", *a], capture_output=True, text=True, timeout=seconds)

    try:
        nm("device", "wifi", "rescan", seconds=15)
        r = nm("--wait", "40", "device", "wifi", "connect", ssid, *(["password", password] if password else []))
    except FileNotFoundError:
        return "The robot's system has no NetworkManager"
    except subprocess.TimeoutExpired:
        return "The Wi-Fi didn't answer in time"
    if r.returncode == 0:
        return ""
    said = (r.stderr or r.stdout).lower()
    nm("connection", "delete", "id", ssid, seconds=15)  # a wrong password would be tried again at every start
    if "secrets were required" in said or "802-11-wireless-security" in said:
        return "The password isn't right"
    if "no network with ssid" in said:
        return "The robot doesn't see that Wi-Fi. Check the name, and that it isn't too far away"
    return "The robot couldn't join that Wi-Fi"


class Setup:
    """What is behind the three values. pairing: pairing.Pairing. addresses: () -> where the robot can be reached once it is in."""

    def __init__(self, pairing, addresses, join=join):
        self.pairing, self.addresses, self.join = pairing, addresses, join
        self.nonce, self.got, self.key = secrets.token_urlsafe(12), b"", None
        self.now = {"state": "waiting", "why": "", "at": []}
        self.done = asyncio.Event()
        self._work = None

    def hello(self) -> bytes:
        return json.dumps({"id": self.pairing.id, "nonce": self.nonce, "v": 1}).encode()

    def ask(self, piece: bytes):
        if not piece or self._work and not self._work.done():
            return
        self.got += piece[1:]
        if len(self.got) > MOST:
            self.got = b""
        if piece[0] != 1:
            return
        raw, self.got = self.got, b""
        for s in [*self.pairing.secrets_now(), *(p["key"] for p in self.pairing.phones.values())]:
            key = key_of(s, self.nonce)
            v = unseal(key, raw, YOURS)
            if v is not None:
                break
        else:
            self.pairing.wrong += 1
            return  # it learns nothing
        ssid, password = str(v.get("ssid", "")), str(v.get("password", ""))
        self.key = key
        if not 0 < len(ssid.encode()) <= 32 or ssid.startswith("-") or password and not 8 <= len(password) <= 63:
            self.now = {"state": "failed", "why": "That can't be a Wi-Fi's name and password", "at": []}
            return
        self.now = {"state": "joining", "why": "", "at": []}
        self._work = asyncio.ensure_future(self._join(ssid, password))

    async def _join(self, ssid, password):
        why = await asyncio.to_thread(self.join, ssid, password)
        at = [] if why else list(self.addresses())
        self.now = {"state": "failed" if why else "joined", "why": why, "at": at}
        if not why:
            self.done.set()

    def answer(self) -> bytes:
        return seal(self.key, self.now, MINE) if self.key else b""


async def offer(pairing, addresses, seconds=None, bus=None, join=join) -> bool:
    """Puts it on the air until the robot has joined, or nobody may pair any more. Returns whether it has joined."""
    from . import bluez
    from .pairing import OPEN_S

    s = Setup(pairing, addresses, join)
    async with bluez.Peripheral(f"Robot {pairing.id[:4]}", SERVICE, {HELLO: s.hello, ANSWER: s.answer}, {ASK: s.ask}, bus=bus):
        try:
            await asyncio.wait_for(s.done.wait(), seconds or OPEN_S)
        except asyncio.TimeoutError:
            return False
        await asyncio.sleep(8)  # the phone still has to read where the robot is now
    return True
