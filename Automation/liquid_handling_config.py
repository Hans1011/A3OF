"""Shared PC/OT-2 settings. Flow-rate units are uL/s, viscosity units cSt."""
CHIP_WATER_UL = 200.0
CHIP_OIL_UL = 200.0
PREDETECTION_UL = 20.0
DEFAULT_FLOW_UL_S = 10.0
P300_MOUNT = "right"
P300_TIPRACK_SLOT = "8"  # Load a full 300-uL rack here before starting.
OT2_ACTION_TIMEOUT_SECONDS = 1200.0  # Includes slow oil handling plus motion.

OIL_TYPES = ("PMX-10", "PMX-20", "PMX-50", "PMX-100", "PMX-200",
             "PMX-350", "PMX-500", "PMX-1000", "PMX-30000", "PMX-60000",
             "7500", "FC-40", "PFPE", "mineral")


def oil_flow_rate(oil):
    if oil not in OIL_TYPES:
        raise ValueError("Unknown oil type for flow-rate selection")
    if oil.startswith("PMX-"):
        viscosity = float(oil[4:])
        if viscosity > 1000:
            return 1.5
        if viscosity > 500:
            return 5.0
    return DEFAULT_FLOW_UL_S


def set_flow_rates(pipette, value):
    pipette.flow_rate.aspirate = value
    pipette.flow_rate.dispense = value
    pipette.flow_rate.blow_out = value
