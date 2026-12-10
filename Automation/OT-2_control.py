"""
OT-2 liquid-handling control script for A3OF.

Run this on the OT-2 Raspberry Pi. It receives commands forwarded by ESP32
over serial, executes pipetting, dilution, and dispensing actions, and returns
"DONE_OT2" after each action.
"""
import opentrons.execute
from opentrons import protocol_api, types
import serial
import time
import glob
import re
import math
from aqueous_preparation import split_transfer
from liquid_handling_config import (
    CHIP_WATER_UL, CHIP_OIL_UL, PREDETECTION_UL, DEFAULT_FLOW_UL_S,
    P300_MOUNT, P300_TIPRACK_SLOT, oil_flow_rate, set_flow_rates,
)

print("\n============================================")
print("[System startup] A3OF OT-2 automation script v2.0")
print("============================================")

# =====================================================================
# OT-2 setup
# =====================================================================
print("[1/4] Loading OT-2 protocol API 2.19. This may take 30-50 seconds...")
protocol = opentrons.execute.get_protocol_api("2.19")

print("[2/4] Homing all axes. The gantry will move over a large range.")
protocol.home()
print("Homing complete. Stepper motors are ready.")

print("[3/4] Mapping labware and pipette...")
plate_1 = protocol.load_labware("corning_96_wellplate_360ul_flat", location="1")
plate_3 = protocol.load_labware("corning_96_wellplate_360ul_flat", location="3")
plate_4 = protocol.load_labware("corning_96_wellplate_360ul_flat", location="4")
plate_5 = protocol.load_labware("corning_96_wellplate_360ul_flat", location="5")
plate_6 = protocol.load_labware("corning_96_wellplate_360ul_flat", location="6")

tiprack_9 = protocol.load_labware("opentrons_96_tiprack_20ul", location="9")

left_pipette = protocol.load_instrument(
    "p20_single_gen2", mount="left", tip_racks=[tiprack_9]
)
left_pipette.starting_tip = tiprack_9["A9"]
tiprack_300 = protocol.load_labware("opentrons_96_tiprack_300ul", location=P300_TIPRACK_SLOT)
right_pipette = protocol.load_instrument(
    "p300_single_gen2", mount=P300_MOUNT, tip_racks=[tiprack_300]
)
right_pipette.starting_tip = tiprack_300["A1"]
print("P20 tips start at A9; P300 tips start at A1 in slot " + P300_TIPRACK_SLOT)

# =====================================================================
# Serial setup
# =====================================================================
print("[4/4] Searching for the ESP32 connected to OT-2...")

possible_ports = glob.glob('/dev/ttyUSB*') + glob.glob('/dev/ttyACM*')
ser = None

if not possible_ports:
    print("FATAL: no USB serial device was detected. Check that the ESP32 is connected.")
else:
    print(f"Detected serial ports: {possible_ports}")
    for port in possible_ports:
        try:
            print(f"   -> Trying {port} ...")
            ser = serial.Serial(port, baudrate=115200, timeout=1)
            print(f"Connected to ESP32 on {port}.")
            break
        except Exception as e:
            print(f"   -> Failed to connect to {port}: {e}")
            ser = None

if ser is None:
    raise RuntimeError("Serial connection failed. Reconnect the ESP32 and try again.")

print("\n[Ready] OT-2 is listening for wireless commands from the main controller...")

# Starting at A9 leaves 32 tips. Reloading requires operator confirmation.
tips_remaining = 32
p300_tips_remaining = 96
current_oil = None

def pick_fresh_tip():
    global tips_remaining
    if tips_remaining <= 0:
        raise RuntimeError("Tip supply exhausted; physically reload and send tips_reset")
    left_pipette.pick_up_tip()
    tips_remaining -= 1


def pick_p300_tip():
    global p300_tips_remaining
    if p300_tips_remaining <= 0:
        raise RuntimeError("P300 tips exhausted; replace rack and send tips_reset_p300")
    right_pipette.pick_up_tip()
    p300_tips_remaining -= 1


def set_oil_rate(pipette):
    if current_oil is None:
        raise RuntimeError("Send oiltype|<oil> before handling oil")
    set_flow_rates(pipette, oil_flow_rate(current_oil))


def prepare_mass_balanced(cmd):
    if cmd.startswith("mix|"):
        set_oil_rate(left_pipette)
    else:
        set_flow_rates(left_pipette, DEFAULT_FLOW_UL_S)
    parts = cmd.split("|")
    if (parts[0] == "aq" and len(parts) != 8) or (parts[0] == "mix" and len(parts) != 6):
        raise ValueError("Malformed mass-balanced preparation command")
    target = parts[1]
    sources = [(parts[i], float(parts[i+1])) for i in range(2, len(parts), 2)]
    wells = [target] + [w for w, _ in sources]
    if any(re.fullmatch(r"[A-H](?:[1-9]|1[0-2])", w) is None for w in wells):
        raise ValueError("Invalid well")
    if len(set(wells)) != len(wells):
        raise ValueError("Preparation wells must differ")
    if any(not math.isfinite(v) or v < 0 for _, v in sources):
        raise ValueError("Invalid transfer volume")
    sources = [(w, v) for w, v in sources if v > 0]
    total = sum(v for _, v in sources)
    if not 20 <= total <= 300:
        raise ValueError("Batch volume outside 20-300 uL")
    aliquots = [(w, split_transfer(v)) for w, v in sources]
    if len(aliquots) > tips_remaining:
        raise RuntimeError("Insufficient tips for entire preparation; reload before continuing")
    # One fresh tip per source; do not immerse in the mixture between aliquots.
    for well, volumes in aliquots:
        pick_fresh_tip()
        for volume in volumes:
            left_pipette.aspirate(volume, plate_6[well].bottom(1))
            left_pipette.dispense(volume, plate_6[target].top(2))
            left_pipette.blow_out(plate_6[target].top(2))
        if well == aliquots[-1][0]:
            left_pipette.mix(5, 15, plate_6[target].bottom(1))
        left_pipette.drop_tip()


def perform_action(cmd):
    global tips_remaining, p300_tips_remaining, current_oil
    print(f"\nReceived command: [{cmd}]. Starting action...")
    if cmd.startswith("oiltype|"):
        value = cmd.split("|", 1)[1]
        oil_flow_rate(value)  # Validate before changing active oil.
        current_oil = value
        return
    if cmd == "tips_reset_p300":
        if right_pipette.has_tip:
            raise RuntimeError("Remove attached P300 tip before resetting rack")
        right_pipette.reset_tipracks()
        right_pipette.starting_tip = tiprack_300["A1"]
        p300_tips_remaining = 96
        return
    if cmd == "tips_reset":
        if left_pipette.has_tip:
            raise RuntimeError("Remove attached tip before resetting rack")
        left_pipette.reset_tipracks()
        left_pipette.starting_tip = tiprack_9["A1"]
        tips_remaining = 96
        return
    if cmd.startswith(("aq|", "mix|")):
        prepare_mass_balanced(cmd)
        return

    match_water = re.match(r"water_(.+)_home_to_1_left_&_(yes|no)_home", cmd)
    match_oil = re.match(r"oil_(.+)_home_to_1_right_&_(yes|no)_home", cmd)
    match_MNP = re.match(r"MNP_home_to_1_left_&_(yes|no)_home", cmd)
    match_shiguan_oil = re.match(r"(.+)_shiguan_oil_&_(yes|no)_home", cmd)
    match_shiguan_surfactant = re.match(r"(.+)_shiguan_surfactant_&_(yes|no)_home", cmd)

    if cmd == "home":
        protocol.home()
        print("Action complete: all axes homed.")

    elif cmd == "pick":
        pick_fresh_tip()
        print("Action complete: tip picked up.")

    elif cmd == "drop":
        left_pipette.drop_tip()
        print("Action complete: tip dropped.")

    elif match_water:
        well_name = match_water.group(1)
        need_home = match_water.group(2)

        set_flow_rates(right_pipette, DEFAULT_FLOW_UL_S)
        pick_p300_tip()
        asp_loc = plate_6[well_name].bottom(1)
        right_pipette.aspirate(CHIP_WATER_UL, asp_loc)
        print(f"Action complete: aspirated water-phase liquid from well {well_name}.")

        safe_up_loc = plate_6["H10"].top().move(types.Point(x=0, y=-25, z=134))
        right_pipette.move_to(safe_up_loc)
        safe_up_loc = plate_4["H1"].top().move(types.Point(x=50, y=-25, z=134))
        right_pipette.move_to(safe_up_loc)
        safe_across_loc = plate_1["E6"].top().move(types.Point(x=2, y=4, z=134))
        right_pipette.move_to(safe_across_loc)
        disp_loc = plate_1["E6"].top().move(types.Point(x=2, y=4, z=45))
        right_pipette.dispense(CHIP_WATER_UL, disp_loc)
        right_pipette.blow_out(disp_loc)
        print("Action complete: dispensed into the left chip inlet.")

        safe_across_loc = plate_1["E6"].top().move(types.Point(x=2, y=4, z=134))
        right_pipette.move_to(safe_across_loc)
        safe_up_loc = plate_4["H1"].top().move(types.Point(x=50, y=-25, z=134))
        right_pipette.move_to(safe_up_loc)
        safe_up_loc = plate_6["H12"].top().move(types.Point(x=0, y=-25, z=134))
        right_pipette.move_to(safe_up_loc)

        if need_home == "yes":
            protocol.home()
        right_pipette.drop_tip()
        print(f"Action complete: {match_water.group(0)}")

    elif match_oil:
        well_name = match_oil.group(1)
        need_home = match_oil.group(2)

        set_oil_rate(right_pipette)
        pick_p300_tip()
        asp_loc = plate_6[well_name].bottom(1)
        right_pipette.aspirate(CHIP_OIL_UL, asp_loc)
        print(f"Action complete: aspirated oil-phase liquid from well {well_name}.")

        safe_up_loc = plate_6["H10"].top().move(types.Point(x=0, y=-25, z=134))
        right_pipette.move_to(safe_up_loc)
        safe_up_loc = plate_4["H1"].top().move(types.Point(x=63, y=-25, z=134))
        right_pipette.move_to(safe_up_loc)
        safe_across_loc = plate_1["E6"].top().move(types.Point(x=14, y=4, z=134))
        right_pipette.move_to(safe_across_loc)
        disp_loc = plate_1["E6"].top().move(types.Point(x=14, y=4, z=45))
        right_pipette.dispense(CHIP_OIL_UL, disp_loc)
        right_pipette.blow_out(disp_loc)
        print("Action complete: dispensed into the right chip inlet.")

        safe_across_loc = plate_1["E6"].top().move(types.Point(x=14, y=4, z=134))
        right_pipette.move_to(safe_across_loc)
        safe_up_loc = plate_4["H1"].top().move(types.Point(x=63, y=-25, z=134))
        right_pipette.move_to(safe_up_loc)
        safe_up_loc = plate_6["H12"].top().move(types.Point(x=0, y=-25, z=134))
        right_pipette.move_to(safe_up_loc)

        if need_home == "yes":
            protocol.home()
        right_pipette.drop_tip()
        print(f"Action complete: {match_oil.group(0)}")

    elif match_MNP:
        need_home = match_MNP.group(1)

        set_flow_rates(left_pipette, DEFAULT_FLOW_UL_S)
        pick_fresh_tip()
        asp_loc = plate_6["H5"].bottom(1)
        left_pipette.aspirate(2, asp_loc)
        print("Action complete: aspirated MNP from well H5.")

        safe_up_loc = plate_6["H5"].top().move(types.Point(x=0, y=-25, z=134))
        left_pipette.move_to(safe_up_loc)
        safe_up_loc = plate_4["H1"].top().move(types.Point(x=50, y=-25, z=134))
        left_pipette.move_to(safe_up_loc)
        safe_across_loc = plate_1["E6"].top().move(types.Point(x=2, y=4, z=134))
        left_pipette.move_to(safe_across_loc)
        disp_loc = plate_1["E6"].top().move(types.Point(x=2, y=4, z=45))
        left_pipette.dispense(2, disp_loc)
        left_pipette.blow_out(disp_loc)
        print("Action complete: dispensed MNP into the left chip inlet.")

        safe_across_loc = plate_1["E6"].top().move(types.Point(x=2, y=4, z=134))
        left_pipette.move_to(safe_across_loc)
        safe_up_loc = plate_4["H1"].top().move(types.Point(x=50, y=-25, z=134))
        left_pipette.move_to(safe_up_loc)
        safe_up_loc = plate_6["H12"].top().move(types.Point(x=0, y=-25, z=134))
        left_pipette.move_to(safe_up_loc)

        if need_home == "yes":
            protocol.home()
        left_pipette.drop_tip()
        print(f"Action complete: {match_MNP.group(0)}")

    elif match_shiguan_oil:
        well_name = match_shiguan_oil.group(1)
        need_home = match_shiguan_oil.group(2)

        set_oil_rate(left_pipette)
        pick_fresh_tip()
        asp_loc = plate_6[well_name].bottom(1)
        left_pipette.aspirate(PREDETECTION_UL, asp_loc)
        print(f"Action complete: aspirated liquid from well {well_name}.")

        disp_loc = plate_5["D2"].top().move(types.Point(x=2, y=-4, z=35))
        left_pipette.dispense(PREDETECTION_UL, disp_loc)
        left_pipette.blow_out(disp_loc)
        print("Action complete: dispensed into the pre-detection tube.")

        safe_up_loc = plate_5["D2"].top().move(types.Point(x=2, y=-4, z=115))
        left_pipette.move_to(safe_up_loc)
        safe_across_loc = plate_6["D12"].top().move(types.Point(x=2, y=-4, z=115))
        left_pipette.move_to(safe_across_loc)

        if need_home == "yes":
            protocol.home()
        left_pipette.drop_tip()
        print(f"Action complete: {match_shiguan_oil.group(0)}")

    elif match_shiguan_surfactant:
        well_name = match_shiguan_surfactant.group(1)
        need_home = match_shiguan_surfactant.group(2)

        set_oil_rate(left_pipette)
        pick_fresh_tip()
        asp_loc = plate_6[well_name].bottom(1)
        left_pipette.aspirate(PREDETECTION_UL, asp_loc)
        print(f"Action complete: aspirated liquid from well {well_name}.")

        disp_loc = plate_5["D2"].top().move(types.Point(x=2, y=-4, z=35))
        left_pipette.dispense(PREDETECTION_UL, disp_loc)
        left_pipette.blow_out(disp_loc)
        print("Action complete: dispensed into the pre-detection tube.")

        safe_up_loc = plate_5["D2"].top().move(types.Point(x=2, y=-4, z=115))
        left_pipette.move_to(safe_up_loc)
        safe_across_loc = plate_6["D12"].top().move(types.Point(x=2, y=-4, z=115))
        left_pipette.move_to(safe_across_loc)

        if need_home == "yes":
            protocol.home()
        left_pipette.drop_tip()
        print(f"Action complete: {well_name}")

    else:
        raise ValueError(f"Unknown command: {cmd}")


# =====================================================================
# Main serial command loop
# =====================================================================
while True:
    if ser.in_waiting > 0:
        line = ser.readline().decode('utf-8').strip()

        prefix = "TO PC >>> "
        if line.startswith(prefix):
            actual_cmd = line[len(prefix):]
            try:
                perform_action(actual_cmd)
            except Exception as exc:
                print(f"Action failed: {exc}")
                ser.write(b"ERROR_OT2\n")
            else:
                ser.write(b"DONE_OT2\n")

    time.sleep(0.05)
