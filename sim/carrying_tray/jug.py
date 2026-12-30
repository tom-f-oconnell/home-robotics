"""Detergent containers, as boxes with a bar to hold on top."""

# length along the handle, width, height (m), full weight (kg)
SHAPES = {
    "big": (0.234, 0.155, 0.281),    # 154 fl oz Tide: 9.2 x 6.1 x 11.08 in, 11.33 lb (ontimesupplies.com listing)
    "small": (0.18, 0.10, 0.25),     # a bottle of about 1.5 L (est.)
}
WEIGHT = {"big": 5.14, "small": 1.6}


def HANDLE_Z(size):
    """Height of the handle's centre over the jug's bottom."""
    return SHAPES[size][2] - 0.0125
