"""Honest evaluation of strawberry quality models under controlled-atmosphere (CA) storage."""

__version__ = "0.2.0"

FEATURES = ["storage_days", "o2_pct", "co2_pct"]
TARGETS = ["decay_pct", "firmness_g", "vitamin_c_mg100g", "off_flavor", "color_a"]

# Kim (1998): air control + O2 {3, 8}% x CO2 {10, 15, 20}%, all at 2 °C.
CONDITIONS = [(21, 0), (3, 10), (3, 15), (3, 20), (8, 10), (8, 15), (8, 20)]

LABELS = {
    "decay_pct": "Decay (%)",
    "firmness_g": "Firmness (g)",
    "vitamin_c_mg100g": "Vitamin C (mg/100 g)",
    "off_flavor": "Off-flavour (score)",
    "color_a": "Colour a*",
}


def condition_label(o2, co2):
    if (o2, co2) == (21, 0):
        return "Air (21/0)"
    return f"O2 {o2:g} / CO2 {co2:g}"
