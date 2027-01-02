"""Bringing the robot into the Wi-Fi over Bluetooth: the encrypted talk, and the real D-Bus calls against a made-up BlueZ. No radio is involved."""
import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("aiohttp"), pytest.importorskip("cryptography")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from homebot.app import wifi_setup as w  # noqa: E402
from homebot.app.pairing import Pairing, b64  # noqa: E402


def pieces(raw, n=180):
    cut = [raw[i:i + n] for i in range(0, len(raw), n)]
    return [bytes([k == len(cut) - 1]) + c for k, c in enumerate(cut)]


def secret_of(p):
    from urllib.parse import parse_qs, urlparse

    return parse_qs(urlparse(p.let_in()).query)["s"][0]


def test_only_who_scanned_the_code_can_set_the_wifi(tmp_path):
    async def go():
        p, asked = Pairing(tmp_path), []
        p.started -= 1e4  # switched on long ago: the sticker no longer counts

        def join(ssid, password):
            asked.append((ssid, password))
            return "" if password == "right password" else "The password isn't right"

        s = w.Setup(p, lambda: ["10.0.0.5:8131"], join)
        hello = json.loads(s.hello())
        secret = secret_of(p)

        async def say(secret, **v):
            key = w.key_of(secret, hello["nonce"])
            for x in pieces(w.seal(key, v, w.YOURS)):
                s.ask(x)
            for _ in range(100):
                if s._work is None or s._work.done():
                    break
                await asyncio.sleep(0.01)
            return w.unseal(key, s.answer(), w.MINE)

        assert await say(b64(b"x" * 24), ssid="Home", password="right password") is None and p.wrong == 1 and not asked
        assert (await say(secret, ssid="Home", password="wrong password"))["why"] == "The password isn't right"
        assert (await say(secret, ssid="--ask", password="right password"))["state"] == "failed" and len(asked) == 1
        got = await say(secret, ssid="Wi-Fi " + "ü" * 10, password="right password")
        assert got == {"state": "joined", "why": "", "at": ["10.0.0.5:8131"]} and s.done.is_set()
        assert b"right" not in s.answer()
        for _ in range(w.MOST):  # somebody who only sends and sends
            s.ask(b"\0" + b"x" * 100)
        assert len(s.got) <= w.MOST

    asyncio.run(go())


def test_the_same_numbers_as_the_app():
    """app/test/wifi_test.dart has the same ones."""
    key = w.key_of(b64(bytes(range(24))), "a-nonce")
    assert b64(key) == KEY
    assert w.unseal(key, w.unb64(SEALED), w.YOURS) == {"ssid": "Home", "password": "right password"}


KEY = "YCcpjuNkI-NLaqku3iRF1L-WCwNuO-kv1-q0wJeC3zE"
SEALED = "AAECAwQFBgcICQoLGnLLJgRrACi2beXvtyEQq56tkxQxaCOvtVYSiWgKaVCfz3p8ljTfZMgMGL0QZM1Tt1xO7E-1N3zWONM"


@pytest.mark.skipif(shutil.which("dbus-daemon") is None, reason="no dbus-daemon")
def test_through_a_made_up_bluez(tmp_path):
    pytest.importorskip("dbus_fast")
    from dbus_fast import Variant
    from dbus_fast.aio import MessageBus
    from dbus_fast.constants import PropertyAccess
    from dbus_fast.service import ServiceInterface, dbus_method, dbus_property

    told = {}

    class Adapter(ServiceInterface):
        on = False

        def __init__(self):
            super().__init__("org.bluez.Adapter1")

        @dbus_property(access=PropertyAccess.READWRITE)
        def Powered(self) -> "b":  # noqa: F821
            return self.on

        @Powered.setter
        def Powered(self, v: "b"):  # noqa: F821
            told["on"] = self.on = v

    class Gatt(ServiceInterface):
        def __init__(self):
            super().__init__("org.bluez.GattManager1")

        @dbus_method()
        def RegisterApplication(self, application: "o", options: "a{sv}"):  # noqa: F722, F821
            told["app"] = application

        @dbus_method()
        def UnregisterApplication(self, application: "o"):  # noqa: F821
            told["gone"] = application

    class Adverts(ServiceInterface):
        def __init__(self):
            super().__init__("org.bluez.LEAdvertisingManager1")

        @dbus_method()
        def RegisterAdvertisement(self, advertisement: "o", options: "a{sv}"):  # noqa: F722, F821
            told["advert"] = advertisement

        @dbus_method()
        def UnregisterAdvertisement(self, advertisement: "o"):  # noqa: F821
            pass

    class Objects(ServiceInterface):
        def __init__(self):
            super().__init__("org.freedesktop.DBus.ObjectManager")

        @dbus_method()
        def GetManagedObjects(self) -> "a{oa{sa{sv}}}":  # noqa: F722, F821
            return {"/org/bluez/hci0": {"org.bluez.Adapter1": {"Powered": Variant("b", False)}, "org.bluez.GattManager1": {}, "org.bluez.LEAdvertisingManager1": {}}}

    d = subprocess.Popen(["dbus-daemon", "--session", "--nofork", f"--address=unix:path={tmp_path}/bus", "--print-address=1"], stdout=subprocess.PIPE, text=True)
    at = d.stdout.readline().strip()

    async def go():
        blue = await MessageBus(bus_address=at).connect()
        blue.export("/", Objects())
        for x in (Adapter(), Gatt(), Adverts()):
            blue.export("/org/bluez/hci0", x)
        await blue.request_name("org.bluez")
        p = Pairing(tmp_path / "hub")
        secret = secret_of(p)
        robot = asyncio.ensure_future(w.offer(p, lambda: ["10.0.0.5:8131"], 20, bus=at, join=lambda *a: ""))
        for _ in range(200):
            if "advert" in told:
                break
            await asyncio.sleep(0.02)
        assert told["on"] and told["app"] == "/org/homebot"
        # now as BlueZ does it for a phone: find the values by their number, read and write them
        who = [n for n in await names(blue) if await has(blue, n, told["app"])][0]
        iface = lambda path, name: proxy(blue, who, path, name)  # noqa: E731
        tree = await (await iface(told["app"], "org.freedesktop.DBus.ObjectManager")).call_get_managed_objects()
        by = {i["org.bluez.GattCharacteristic1"]["UUID"].value: path for path, i in tree.items() if "org.bluez.GattCharacteristic1" in i}
        advert = await iface(told["advert"], "org.bluez.LEAdvertisement1")
        assert await advert.get_service_uui_ds() == [w.SERVICE] and len(await advert.get_local_name()) <= 10

        async def read(uuid):
            c = await iface(by[uuid], "org.bluez.GattCharacteristic1")
            a = bytes(await c.call_read_value({}))
            return a[:20] + bytes(await c.call_read_value({"offset": Variant("q", 20)}))  # in pieces, as over a narrow line

        key = w.key_of(secret, json.loads(await read(w.HELLO))["nonce"])
        ask = await iface(by[w.ASK], "org.bluez.GattCharacteristic1")
        for x in pieces(w.seal(key, {"ssid": "Home", "password": "right password"}, w.YOURS), 50):
            await ask.call_write_value(x, {})
        for _ in range(50):
            got = w.unseal(key, await read(w.ANSWER), w.MINE)
            if got["state"] == "joined":
                break
            await asyncio.sleep(0.05)
        assert got["at"] == ["10.0.0.5:8131"]
        assert await robot is True and told["gone"] == "/org/homebot"

    async def proxy(bus, who, path, name):
        return bus.get_proxy_object(who, path, await bus.introspect(who, path)).get_interface(name)

    async def names(bus):
        return [n for n in await (await proxy(bus, "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus")).call_list_names() if n.startswith(":") and n != bus.unique_name]

    async def has(bus, who, path):
        try:
            return "ObjectManager" in str([i.name for i in (await asyncio.wait_for(bus.introspect(who, path), 2)).interfaces])
        except Exception:  # noqa: BLE001
            return False

    try:
        asyncio.run(go())
    finally:
        d.terminate()
