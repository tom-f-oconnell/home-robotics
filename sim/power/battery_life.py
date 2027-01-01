"""Rough years until the battery is down to 80% of its capacity, and what that costs per year.

    python sim/power/battery_life.py

Ageing = calendar + cycles, added up in a straight line. Powers are budget.py's averages for pitch_onepost, the thirstier robot.
"""

WATTS = {"small computer": 123, "PC with RTX 5060": 330}
HOURS = {"small computer": (2, 4, 6, 12), "PC with RTX 5060": (2, 4, 6, 8)}  # away from the dock, per day
CALENDAR = 2.5  # % a year, from 0.2 points a month at 25 C for LFP cells, doi 10.1149/2.0411609jes
CHARGER = 205   # W into the battery, est.
BATTERIES = {   # Wh, price, full cycles to 80%: cautious, hopeful
    "Power Queen 50 Ah": (1280, 268, 2000, 4000),  # below the 2,500 to 9,000 of osti.gov 1650174; the maker's figure
    "LGECOLFP 50 Ah": (1280, 189, 1000, 2000),     # a guess: half of the above for an unknown brand
}

for battery, (wh, price, low, high) in BATTERIES.items():
    for computer, watts in WATTS.items():
        for h in HOURS[computer]:
            day = watts * h / wh  # full cycles a day
            y = [20 / (CALENDAR + 20 * day * 365 / n) for n in (low, high)]
            print(f"{battery}, {computer}, {h} h/day: {day:.2f} cycles/day, {y[0]:.1f} to {y[1]:.1f} years, "
                  f"${price / y[1]:.0f} to ${price / y[0]:.0f} a year, {watts * h / CHARGER:.1f} h charging")
