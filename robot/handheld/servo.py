"""Feetech STS servos over a serial port: the few commands that the handheld gripper needs.

Registers from Waveshare's memory table for the ST series:
https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation
"""
import time

PING, READ, WRITE = 1, 2, 3
ID, MODE, TORQUE_ON, ACCEL, GOAL, TORQUE_LIMIT, LOCK, STATE = 5, 33, 40, 41, 42, 48, 55, 56
CENTRE = 128                    # written to TORQUE_ON: "call the present position 2048"
FAULTS = {0: "voltage", 1: "angle sensor", 2: "too hot", 3: "too much current", 5: "overload"}


class NoAnswer(IOError):
    pass


def packet(servo, *body):
    """Header, number, length, body, checksum."""
    rest = [servo, len(body) + 1, *body]
    return bytes([0xFF, 0xFF, *rest, ~sum(rest) & 0xFF])


def signed(value, bit=15):
    return -(value & ((1 << bit) - 1)) if value >> bit & 1 else value


def coded(value, bit=15):
    return -value | 1 << bit if value < 0 else value


class Bus:
    """port: anything with write(bytes), read(n) and reset_input_buffer(), such as serial.Serial."""

    def __init__(self, port, tries=3):
        self.port, self.tries = port, tries

    def _ask(self, servo, *body, answer=0):
        for _ in range(self.tries):
            self.port.reset_input_buffer()
            self.port.write(packet(servo, *body))
            got = self._answer(servo, answer)
            if got is not None:
                return got
        raise NoAnswer(f"servo {servo} doesn't answer")

    def _answer(self, servo, n):
        buf = self.port.read(n + 6)
        while len(buf) >= n + 6:
            i = buf.find(bytes([0xFF, 0xFF, servo, n + 2]))
            if i < 0:
                return None
            if len(buf) < i + n + 6:    # it started late: some noise came first
                buf += self.port.read(i + n + 6 - len(buf))
                if len(buf) < i + n + 6:
                    return None
            p = buf[i:i + n + 6]
            if ~sum(p[2:-1]) & 0xFF == p[-1]:
                return p[5:-1]
            buf = buf[i + 1:]
        return None

    def ping(self, servo):
        try:
            self._ask(servo, PING)
            return True
        except NoAnswer:
            return False

    def read(self, servo, address, n):
        return self._ask(servo, READ, address, n, answer=n)

    def write8(self, servo, address, value):
        self._ask(servo, WRITE, address, value)

    def write16(self, servo, address, value):
        self._ask(servo, WRITE, address, value & 0xFF, value >> 8 & 0xFF)

    # --- what the gripper uses ---
    def position(self, servo):
        return signed(int.from_bytes(self.read(servo, STATE, 2), "little"))

    def state(self, servo):
        """Position, speed, load (share of full torque), volts, degrees C, faults, amps."""
        b = self.read(servo, STATE, 15)
        w = lambda i: b[i] | b[i + 1] << 8  # noqa: E731
        return dict(position=signed(w(0)), speed=signed(w(2)), load=signed(w(4), 10) / 1000, volts=b[6] / 10, temp=b[7],
                    faults=[name for bit, name in FAULTS.items() if b[9] >> bit & 1], amps=signed(w(13)) * 0.0065)

    def goal(self, servo, position):
        self.write16(servo, GOAL, coded(int(round(position))))

    def torque(self, servo, on):
        self.write8(servo, TORQUE_ON, int(on))

    def limit(self, servo, share):
        self.write16(servo, TORQUE_LIMIT, int(round(1000 * min(1.0, max(0.0, share)))))

    def centre(self, servo):
        """Calls the present position 2048, the middle of the range. The servo remembers it."""
        self.write8(servo, TORQUE_ON, CENTRE)
        time.sleep(0.05)
        self.write8(servo, TORQUE_ON, 0)

    def renumber(self, old, new):
        self.write8(old, LOCK, 0)
        self._ask(old, WRITE, ID, new) if old == new else self._renumber(old, new)
        self.write8(new, LOCK, 1)

    def _renumber(self, old, new):
        self.port.reset_input_buffer()
        self.port.write(packet(old, WRITE, ID, new))    # may answer under either number
        time.sleep(0.05)
        if not self.ping(new):
            raise NoAnswer(f"servo {old} didn't take the number {new}")
