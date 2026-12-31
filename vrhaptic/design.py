"""The four recording codes and inclusive frequency bins in the analysis."""

from itertools import combinations

CONDITIONS = {
    "1_8": "Real+Prop",
    "2_8": "VR+Prop",
    "3_8": "VR+NoHaptic",
    "4_8": "VR+Vibration",
}
PAIRS = tuple(combinations(CONDITIONS, 2))
COMPONENTS = ("component1", "component2", "component3")
BANDS = {
    "delta": (1, 4),
    "theta": (4, 7),
    "alpha": (8, 12),
    "beta": (13, 30),
    "gamma": (31, 50),
}
