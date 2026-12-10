"""Measured stock properties for aqueous preparation, before MNP addition.

Density units: g/mL (= mg/uL). Enter measured values at the operating
temperature. None intentionally prevents an uncalibrated hardware run.
Surfactant stocks must be aqueous, salt-free, and 1 wt% active surfactant.
NaCl stock must be 10 wt% NaCl with no surfactant.
"""

rou1 = None  # 1 wt% LDEA stock
rou2 = None  # 1 wt% ODEA stock
rou3 = None  # 1 wt% CDEA stock
rou4 = None  # 10 wt% NaCl stock
rou_water = None  # Pure water density at preparation temperature

# Explicit deck changes: plate 6 A5 = pure water; B5 = 10 wt% NaCl stock.
# Other former salt wells are no longer used for aqueous preparation.
WATER_WELL = "A5"
SALT_STOCK_WELL = "B5"
SURFACTANT_WELLS = {"LDEA": "B4", "ODEA": "A4", "CDEA": "C4"}
TARGET_TRANSFER_SUM_UL = 250.0  # 200 uL delivered; nominal 50 uL source reserve
MIN_TRANSFER_UL = 1.0
MAX_BATCH_UL = 300.0  # Headroom in a nominal 360-uL well


def get_densities():
    return {"LDEA": rou1, "ODEA": rou2, "CDEA": rou3,
            "NaCl": rou4, "water": rou_water}
