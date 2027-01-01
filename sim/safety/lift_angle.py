"""How much force shows in the lift motor's lag behind its steps, read by an encoder on the shaft. A few seconds.

    python sim/safety/lift_angle.py

A stepper gives way like a spring: torque = holding torque x sin(50 x lag). The lift's motor data aren't published, so a common 3 N·m motor of the
same size. Errors: a 14-bit magnetic encoder (noise and eccentric magnet), and the driver's microsteps, which land up to 5% of a full step off. The
last two repeat with every turn, so they can be mapped; `left` is the share that stays after mapping.
"""

import numpy as np

HOLD, POLES, R = 3.0, 50, 0.075 / (2 * np.pi)  # N·m, pole pairs, m
LSB, NOISE, ROUND, MICRO = 360 / 2 ** 14, 0.06, 0.8, 0.05 * 1.8  # degrees: one count, rms noise of a reading, once a turn, microstep error
rng = np.random.default_rng(0)


def read(force, hold, left, n=20000, average=8):
    """N the robot believes, for a true force on the belt."""
    steps = rng.uniform(0, 360, n)
    lag = np.degrees(np.arcsin(force * R / hold) / POLES)
    wrong = left * (ROUND * np.sin(np.radians(steps) + 1) + MICRO * np.sin(np.radians(steps * 200)))
    seen = np.mean([np.round((steps - lag + wrong + rng.normal(0, NOISE, n)) / LSB) * LSB for _ in range(average)], 0)
    return hold * np.sin(np.radians(np.clip(steps - seen, -1.8, 1.8)) * POLES) / R


if __name__ == "__main__":
    print(f"20 N is {np.degrees(np.arcsin(20 * R / HOLD) / POLES):.3f} degrees of lag at full current, {np.degrees(np.arcsin(20 * R / (HOLD / 2)) / POLES):.3f} at half; "
          f"one count of the encoder is {LSB:.3f} degrees; the motor slips at {HOLD / R:.0f} N")
    for share in (1.0, 0.5):
        for left in (1.0, 0.2, 0.1):
            e = read(30.0, HOLD * share, left) - 30.0
            print(f"current {share:.0%}, {left:.0%} of the repeating errors left: reads 30 N within {np.percentile(np.abs(e), 95):.0f} N, 19 times out of 20 (spread {e.std():.1f} N)")
