"""A Bluetooth LE peripheral with a few values to read and write, through the system's own Bluetooth service (BlueZ, over D-Bus).

    async with Peripheral("Robot 1f2e", SERVICE, {UUID: () -> bytes}, {UUID: (bytes) -> None}):
        ...

Needs `pip install dbus-fast`, and on a Raspberry Pi nothing else. Nobody is paired in Bluetooth's own sense: what crosses has to be encrypted already.
"""

# No "from __future__ import annotations" here: dbus-fast reads the annotations as D-Bus types
from dbus_fast import BusType, Variant
from dbus_fast.aio import MessageBus
from dbus_fast.constants import PropertyAccess
from dbus_fast.service import ServiceInterface, dbus_method, dbus_property

BLUEZ, ROOT = "org.bluez", "/org/homebot"


class _Objects(ServiceInterface):
    def __init__(self, what):
        super().__init__("org.freedesktop.DBus.ObjectManager")
        self.what = what

    @dbus_method()
    def GetManagedObjects(self) -> "a{oa{sa{sv}}}":  # noqa: F722, F821
        return self.what


class _Service(ServiceInterface):
    def __init__(self, uuid):
        super().__init__("org.bluez.GattService1")
        self.uuid = uuid

    @dbus_property(access=PropertyAccess.READ)
    def UUID(self) -> "s":  # noqa: F821
        return self.uuid

    @dbus_property(access=PropertyAccess.READ)
    def Primary(self) -> "b":  # noqa: F821
        return True


class _Value(ServiceInterface):
    def __init__(self, uuid, read=None, write=None):
        super().__init__("org.bluez.GattCharacteristic1")
        self.uuid, self.read, self.write, self.last = uuid, read, write, b""
        self.flags = ["read"] if read else ["write"]

    @dbus_property(access=PropertyAccess.READ)
    def UUID(self) -> "s":  # noqa: F821
        return self.uuid

    @dbus_property(access=PropertyAccess.READ)
    def Service(self) -> "o":  # noqa: F821
        return ROOT + "/service0"

    @dbus_property(access=PropertyAccess.READ)
    def Flags(self) -> "as":  # noqa: F722, F821
        return self.flags

    @dbus_method()
    def ReadValue(self, options: "a{sv}") -> "ay":  # noqa: F722, F821
        at = options["offset"].value if "offset" in options else 0
        if at == 0:  # a long value is read in pieces, which have to fit together
            self.last = self.read() if self.read else b""
        return bytes(self.last[at:])

    @dbus_method()
    def WriteValue(self, value: "ay", options: "a{sv}"):  # noqa: F722, F821
        if self.write:
            self.write(bytes(value))


class _Advert(ServiceInterface):
    def __init__(self, name, uuid):
        super().__init__("org.bluez.LEAdvertisement1")
        self.name_, self.uuid = name, uuid

    @dbus_property(access=PropertyAccess.READ)
    def Type(self) -> "s":  # noqa: F821
        return "peripheral"

    @dbus_property(access=PropertyAccess.READ)
    def ServiceUUIDs(self) -> "as":  # noqa: F722, F821
        return [self.uuid]

    @dbus_property(access=PropertyAccess.READ)
    def LocalName(self) -> "s":  # noqa: F821
        return self.name_

    @dbus_method()
    def Release(self):
        pass


class Peripheral:
    def __init__(self, name, service, readable, writable, bus=None):
        """bus: another D-Bus address than the system's, for tests."""
        self.name, self.service, self.address = name, service, bus
        self.values = [*(_Value(u, read=f) for u, f in readable.items()), *(_Value(u, write=f) for u, f in writable.items())]

    async def __aenter__(self):
        self.bus = await (MessageBus(bus_address=self.address) if self.address else MessageBus(bus_type=BusType.SYSTEM)).connect()
        try:
            await self._start()
        except BaseException:
            self.bus.disconnect()
            raise
        return self

    async def _of(self, path, interface):
        return self.bus.get_proxy_object(BLUEZ, path, await self.bus.introspect(BLUEZ, path)).get_interface(interface)

    async def _start(self):
        found = await (await self._of("/", "org.freedesktop.DBus.ObjectManager")).call_get_managed_objects()
        path = next((p for p, i in found.items() if "org.bluez.LEAdvertisingManager1" in i and "org.bluez.GattManager1" in i), None)
        if path is None:
            raise OSError("This computer has no Bluetooth that can be found by a phone")
        await (await self._of(path, "org.freedesktop.DBus.Properties")).call_set("org.bluez.Adapter1", "Powered", Variant("b", True))
        at, service = ROOT + "/service0", _Service(self.service)
        tree = {at: {service.name: {"UUID": Variant("s", self.service), "Primary": Variant("b", True)}}}
        self.bus.export(at, service)
        for k, v in enumerate(self.values):
            self.bus.export(f"{at}/char{k}", v)
            tree[f"{at}/char{k}"] = {v.name: {"UUID": Variant("s", v.uuid), "Service": Variant("o", at), "Flags": Variant("as", v.flags)}}
        self.bus.export(ROOT, _Objects(tree))
        self.bus.export(ROOT + "/advert", _Advert(self.name, self.service))
        self.gatt, self.adverts = await self._of(path, "org.bluez.GattManager1"), await self._of(path, "org.bluez.LEAdvertisingManager1")
        await self.gatt.call_register_application(ROOT, {})
        await self.adverts.call_register_advertisement(ROOT + "/advert", {})

    async def __aexit__(self, *a):
        try:
            await self.adverts.call_unregister_advertisement(ROOT + "/advert")
            await self.gatt.call_unregister_application(ROOT)
        finally:
            self.bus.disconnect()
