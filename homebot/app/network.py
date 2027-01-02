"""Finding each other in the home network: the robot and the helper announce themselves the way printers do (mDNS, DNS-SD).

    a = Announce("_homebot._tcp.local.", "Robot", 8131, {"id": "1a2b3c4d"}); await a.start(); ...; await a.stop()
    await find("_homebot-helper._tcp.local.", 3.0)       # [{"name", "at": ["192.168.1.30:7410"], "id", ...}]

Guest Wi-Fi and some mesh routers block this, as does a Docker container without the host's own network: then the address in the QR code or a typed one works.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import sys


def addresses() -> list:
    """This computer's own addresses in the home network, the one it talks to the world with first."""
    out = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # sends nothing: only asks which way it would go
            out.append(s.getsockname()[0])
        except OSError:
            pass
    try:
        import ifaddr  # comes with zeroconf

        more = [i.ip for a in ifaddr.get_adapters() for i in a.ips if i.is_IPv4]
    except (ImportError, OSError):
        more = []
    for x in more:
        x = str(x)
        if x not in out and ipaddress.ip_address(x).is_private and not x.startswith(("127.", "169.254.", "172.17.")):
            out.append(x)
    return out


class Announce:
    def __init__(self, kind, name, port, facts):
        self.kind, self.name, self.port, self.facts, self.z = kind, name, port, facts, None

    async def start(self):
        try:
            from zeroconf import ServiceInfo
            from zeroconf.asyncio import AsyncZeroconf
        except ImportError:
            print("Not announced in the network: pip install zeroconf", flush=True)
            return
        try:
            self.z = AsyncZeroconf()
            self.info = ServiceInfo(self.kind, f"{self.name} {self.facts.get('id', '')}.{self.kind}", port=self.port, properties=self.facts,
                                    addresses=[socket.inet_aton(a) for a in addresses() or ["127.0.0.1"]], server=f"homebot-{self.facts.get('id', 'x')}.local.")
            await self.z.async_register_service(self.info)
        except OSError as e:
            print(f"Not announced in the network: {e}", flush=True)

    async def stop(self):
        if self.z is not None:
            await self.z.async_unregister_all_services()
            await self.z.async_close()


async def find(kind, seconds=3.0) -> list:
    from zeroconf import ServiceStateChange
    from zeroconf.asyncio import AsyncServiceBrowser, AsyncServiceInfo, AsyncZeroconf

    z, seen = AsyncZeroconf(), set()
    b = AsyncServiceBrowser(z.zeroconf, kind, handlers=[lambda zeroconf, service_type, name, state_change: state_change is ServiceStateChange.Added and seen.add(name)])
    await asyncio.sleep(seconds)
    out = []
    for name in sorted(seen):
        i = AsyncServiceInfo(kind, name)
        if await i.async_request(z.zeroconf, 1500):
            facts = {k.decode(): (v or b"").decode() for k, v in i.properties.items()}
            out.append({"name": name.split(".")[0], "at": [f"{a}:{i.port}" for a in i.parsed_addresses()], **facts})
    await b.async_cancel()
    await z.async_close()
    return out


async def _say_until_closed(kind, name, port, *facts):
    """For robot/compute/link.py: announces something until the program that started this one ends."""
    a = Announce(kind, name, int(port), dict(f.split("=", 1) for f in facts))
    await a.start()
    await asyncio.to_thread(sys.stdin.read)
    await a.stop()


if __name__ == "__main__":
    asyncio.run(_say_until_closed(*sys.argv[1:]))
