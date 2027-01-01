"""A bad Wi-Fi between the robot and the helper, to try chores with: passes everything on, but slowly, late, and with breaks.

    python sim/compute/bad_wifi.py --to 127.0.0.1:7410 --port 7411 --rate 1.5 --delay 0.05 --every 60 --gone 15
    HOMEBOT_HELPER=127.0.0.1:7411 python ...           # the chore

During a break nothing arrives and nobody is told, as when the robot drives out of reach. Data then waits, and comes after it.
"""

from __future__ import annotations

import argparse
import queue
import random
import socket
import threading
import time


class Air:
    """What all connections share."""

    def __init__(self, rate, delay, every, gone, seed=0):
        self.rate, self.delay, self.every, self.gone = rate * 1e6, delay, every, gone
        self.lock, self.start, self.rng, self.bytes, self.breaks = threading.Lock(), time.monotonic(), random.Random(seed), 0, 0
        self.forced = False  # a test sets this to cut everything off

    def wait(self):
        while self.forced or (self.gone and (time.monotonic() - self.start) % (self.every + self.gone) > self.every):
            time.sleep(0.05)

    def carry(self, n):
        with self.lock:
            self.wait()
            self.bytes += n
            time.sleep(n / self.rate)


def pipe(a, b, air):
    late: queue.Queue = queue.Queue(64)

    def out():
        while (x := late.get()) is not None:
            at, data = x
            time.sleep(max(at - time.monotonic(), 0))
            air.carry(len(data))
            try:
                b.sendall(data)
            except OSError:
                break
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    threading.Thread(target=out, daemon=True).start()
    while True:
        try:
            data = a.recv(1 << 14)
        except OSError:
            data = b""
        late.put((time.monotonic() + air.delay * air.rng.uniform(0.5, 2.0), data) if data else None)
        if not data:
            return


def serve(to, port, air):
    s = socket.create_server(("127.0.0.1", port))

    def accept():
        while True:
            a, _ = s.accept()

            def join(a=a):
                try:
                    air.wait()
                    b = socket.create_connection(to, timeout=5)
                    b.settimeout(None)
                except OSError:
                    return a.close()
                for x, y in ((a, b), (b, a)):
                    threading.Thread(target=pipe, args=(x, y, air), daemon=True).start()
            threading.Thread(target=join, daemon=True).start()
    threading.Thread(target=accept, daemon=True).start()
    return s.getsockname()[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", default="127.0.0.1:7410")
    ap.add_argument("--port", type=int, default=7411)
    ap.add_argument("--rate", type=float, default=1.5, help="MB/s, for everything together")
    ap.add_argument("--delay", type=float, default=0.05, help="s each way, half to double of it")
    ap.add_argument("--every", type=float, default=60.0, help="s between breaks")
    ap.add_argument("--gone", type=float, default=0.0, help="s a break lasts")
    a = ap.parse_args()
    host, _, port = a.to.rpartition(":")
    serve((host, int(port)), a.port, Air(a.rate, a.delay, a.every, a.gone))
    print(f"listening on 127.0.0.1:{a.port}", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
