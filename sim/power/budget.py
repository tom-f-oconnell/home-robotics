"""Battery size from the simulated power (energy.py) and the loads the simulator doesn't have.

    python sim/power/budget.py
"""

CHORE_MIN = {"load and start": 57, "unload": 57}  # longest seen: loading 45 + starting 11.5; unloading 57
MOVING = 58           # W, highest average of any run (energy.py), lifts at full current all the time
ELECTRONICS = {"tall_onepost": 27, "pitch_onepost": 37}  # W, est.: servo standby, ODrive, drivers, cameras, hub; idle arm motors
COMPUTER = {"small (Jetson or mini PC)": 28, "PC with RTX 5060": 235}  # W at the battery, est.: 25 / 0.9 and 200 / 0.85
ERROR = 1.3           # allowance for the estimate being low
USABLE = 0.8 * 0.8    # leave 20% in the battery, and allow for 20% ageing
BATTERIES = {"AhaRobot, 294 Wh (paper)": 294, "AhaRobot, 24 V x 20 Ah": 480, "24 V 50 Ah LiFePO4": 1280}

for robot, elec in ELECTRONICS.items():
    for name, comp in COMPUTER.items():
        watts = MOVING + elec + comp
        one = watts * max(CHORE_MIN.values()) / 60
        need = {k: one * k * ERROR / USABLE for k in (1.5, 2, 4)}
        print(f"{robot}, {name}: {watts} W, {one:.0f} Wh a chore; battery for 1.5 / 2 / 4 chores: "
              + " / ".join(f"{v:.0f}" for v in need.values()) + " Wh; hours on a new battery to 20%: "
              + ", ".join(f"{b} {0.8 * wh / watts:.1f}" for b, wh in BATTERIES.items()))
