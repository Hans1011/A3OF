"""
A3OF master closed-loop controller.

This script coordinates Bayesian optimization, OT-2 liquid handling,
pre-detection computer vision, droplet characterization, and ESP32-driven
motion hardware.
"""

import os
import sys
import time
import math
import traceback
import json
from datetime import datetime, timezone
import aqueous_config as aq_config
import oil_config
import stopping_config
from stopping import ConvergenceMonitor
from aqueous_preparation import plan_aqueous, plan_oil, build_command, build_oil_command
import numpy as np
import pandas as pd
import serial
from communication_config import signal_path, PRE_DETECT_TIMEOUT_SECONDS
from liquid_handling_config import OT2_ACTION_TIMEOUT_SECONDS

# ============================================================================
# 0. Global configuration
# ============================================================================
CSV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "BO-test.csv")
MAX_ITERATIONS = 200
PRE_DETECT_SIGNAL = signal_path("pre_detect_signal.txt")
CHARA_SIGNAL = signal_path("chara_signal.txt")

# ============================================================================
# 1. Optimizer import and fallback
# ============================================================================
try:
    from Optimizer import build_bo_domain, bo_recommend, random_recommend
    BOFIRE_AVAILABLE = True
    print("Optimizer.py imported successfully.")
except ImportError as e:
    BOFIRE_AVAILABLE = False

    import random
    random.seed(0)
    # Fallback when Optimizer.py or BoFire cannot be imported.
    def random_recommend():
        import random
        surfactants_water = ["ODEA", "LDEA", "CDEA"]
        ratios = [0, 0.0002, 0.001, 0.005]
        oils = ["PMX-10","PMX-20","PMX-50","PMX-100","PMX-200",
                "PMX-500","PMX-1000","PMX-30000","PMX-60000",
                "7500","FC-40","PFPE","mineral","PMX-350"]
        surfactants_oil = ["AEO-5","Pico-surf","Perfluoro","TEGO-410"]
        ions = [0, 0.5, 1, 1.5, 2, 2.5, 3]
        row = {
            "SW": random.choice(surfactants_water),
            "Rwater": random.choice(ratios),
            "ROil": random.choice(ratios),
            "Oil": random.choice(oils),
            "SO": random.choice(surfactants_oil),
            "Ion": random.choice(ions),
        }
        return pd.DataFrame([row])

    def bo_recommend(csv_path):
        return random_recommend()


# ============================================================================
# 2. Plate map and valid recipe values
# ============================================================================
pure_oils = {
    "PMX-10": "A1", "PMX-20": "B1", "PMX-50": "C1", "PMX-100": "D1",
    "PMX-200": "E1", "PMX-500": "F1", "PMX-1000": "G1", "PMX-30000": "H1",
    "PMX-60000": "A2", "7500": "B2", "FC-40": "C2", "PFPE": "D2",
    "mineral": "E2", "PMX-350": "F2"
}
pure_so = {
    "AEO-5": "A3", "Pico-surf": "B3", "Perfluoro": "C3", "TEGO-410": "D3"
}
pure_sw = {
    "ODEA": "A4", "LDEA": "B4", "CDEA": "C4"
}
ion_waters = {
    0.0: "A5", 0.5: "B5", 1.0: "C5", 1.5: "D5",
    2.0: "E5", 2.5: "F5", 3.0: "G5"
}
valid_ratios = [0.0, 0.0002, 0.001, 0.005]

# A6 through H12 provide 56 dilution wells.
dilution_wells = [f"{row}{col}" for row in "ABCDEFGH" for col in range(6, 13)]

# ============================================================================
# 3. Serial port configuration
# ============================================================================
PORT_MOTOR = 'COM3'   # linear-stage and gripper ESP32
PORT_MNP   = 'COM6'   # MNP transport ESP32
PORT_OT2   = 'COM7'   # PC ESP32 bridge via ESP-NOW to OT-2
BAUD_RATE  = 115200

ser_motor = None
ser_mnp = None
ser_ot2 = None


def connect_hardware():
    global ser_motor, ser_mnp, ser_ot2
    try:
        ser_motor = serial.Serial(PORT_MOTOR, BAUD_RATE, timeout=1)
        ser_mnp   = serial.Serial(PORT_MNP, BAUD_RATE, timeout=1)
        ser_ot2   = serial.Serial(PORT_OT2, BAUD_RATE, timeout=1)
        time.sleep(2)
    except Exception as e:
        raise


def disconnect_hardware():
    for ser, name in [(ser_motor, "COM3-linear-stage"), (ser_mnp, "COM6-MNP"), (ser_ot2, "COM7-OT2")]:
        if ser and ser.is_open:
            try:
                ser.close()
            except:
                pass


# ============================================================================
# 4. Communication helpers
# ============================================================================
def send_cmd(ser, command, wait_time):
    ser.reset_input_buffer()
    ser.write((command + '\n').encode('utf-8'))
    print(f"  [{time.strftime('%H:%M:%S')}] PC -> {ser.port}: {command}")
    if wait_time > 0:
        time.sleep(wait_time)
    ser.reset_input_buffer()


def send_cmd_wait_done(ser, command, timeout=OT2_ACTION_TIMEOUT_SECONDS):
    ser.reset_input_buffer()
    ser.write((command + '\n').encode('utf-8'))
    print(f"  [{time.strftime('%H:%M:%S')}] PC -> {ser.port}: {command} (waiting for DONE...)")

    start_time = time.time()
    while True:
        if ser.in_waiting > 0:
            response = ser.readline().decode('utf-8', errors='ignore').strip()
            if "DONE_OT2" in response:
                elapsed = time.time() - start_time
                print(f"  [{time.strftime('%H:%M:%S')}] DONE received after {elapsed:.1f}s.")
                break
            elif "ERROR_OT2" in response:
                raise RuntimeError(f"OT-2 rejected command: {response}")
            elif response != "":
                print(f"    [OT-2 response]: {response}")
        if time.time() - start_time > timeout:
            raise TimeoutError(f"OT-2 did not complete {command!r} within {timeout}s")
        time.sleep(0.05)


def ask_cv_for_result(signal_file=PRE_DETECT_SIGNAL, timeout=PRE_DETECT_TIMEOUT_SECONDS):
    """Request compatibility screening; a worker fault is not incompatibility."""
    with open(signal_file, 'w', encoding="utf-8") as f:
        f.write("CHECK_NOW")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with open(signal_file, encoding="utf-8") as f:
                status = f.read().strip()
        except OSError:
            status = ""
        if status.startswith("ERROR_"):
            raise RuntimeError("Pre-detection failed: " + status)
        if status in ("RESULT_TRUE", "RESULT_FALSE"):
            with open(signal_file, 'w', encoding="utf-8") as f:
                f.write("WAITING")
            return status == "RESULT_TRUE"
        time.sleep(0.2)
    raise TimeoutError(f"Pre-detection did not respond within {timeout}s; check camera and worker")


def ask_chara_for_reward(signal_file=CHARA_SIGNAL, timeout=120):
    """Failed acquisition is an error, not a measured reward of zero."""
    with open(signal_file, 'w') as f:
        f.write("EVALUATE")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with open(signal_file) as f:
                status = f.read().strip()
        except OSError:
            status = ""
        if status.startswith("ERROR_") or status == "RESULT_FAIL":
            raise RuntimeError("Characterization failed: " + status)
        if status.startswith("RESULT_"):
            reward = float(status[len("RESULT_"):])
            if not math.isfinite(reward):
                raise ValueError("Nonfinite characterization reward")
            with open(signal_file, 'w') as f:
                f.write("WAITING")
            return reward
        time.sleep(0.2)
    raise TimeoutError("Characterization worker did not return a result")


def emit_stop():
    """Emergency-stop all motor controllers."""
    if ser_motor:
        send_cmd(ser_motor, "s", 0.5)
    if ser_mnp:
        send_cmd(ser_mnp, "stop", 0.5)
    print("Emergency stop command sent.")


# ============================================================================
# 5. Single experiment workflow
# ============================================================================

def execute_single_experiment(params, cycle, csv_file, row_index, dilution_index):

    print(f"\n{'='*60}")
    print(f"Starting experiment cycle {cycle}")
    print(f"Recipe: {params}")
    print(f"{'='*60}")

    target_oil_well = pure_oils.get(params["OT"])
    stock = oil_config.stocks.get((params["OT"], params["SO"]), {})
    target_so_well = stock.get("well")
    target_sw_well  = pure_sw.get(params["SW"])
    target_ion_well = ion_waters.get(params["Ion"])
    sco_value = params["SCO"]
    scw_value = params["SCW"]

    errors = []
    if not target_oil_well: errors.append(f"Unknown oil phase: {params['OT']}")
    if sco_value != 0 and not target_so_well:
        errors.append("Set the loaded 1 wt% oil-stock well in oil_config.py")
    if not target_sw_well:  errors.append(f"Unknown water-phase surfactant: {params['SW']}")
    if not target_ion_well: errors.append(f"Unknown ion concentration: {params['Ion']}")
    if sco_value not in valid_ratios: errors.append(f"Invalid SCO value: {sco_value}")
    if scw_value not in valid_ratios: errors.append(f"Invalid SCW value: {scw_value}")

    if errors:
        raise ValueError("Invalid recipe/configuration: " + "; ".join(errors))

    aqueous_plan = plan_aqueous(
        params["SW"], scw_value, params["Ion"], aq_config.get_densities(),
        aq_config.TARGET_TRANSFER_SUM_UL, aq_config.MIN_TRANSFER_UL,
        aq_config.MAX_BATCH_UL)
    oil_plan = plan_oil(params["OT"], params["SO"], sco_value, stock,
                        oil_config.rho_oil.get(params["OT"]),
                        aq_config.TARGET_TRANSFER_SUM_UL,
                        aq_config.MIN_TRANSFER_UL, aq_config.MAX_BATCH_UL)
    needed_wells = 1 + (oil_plan is not None)
    if dilution_index + needed_wells > len(dilution_wells):
        raise RuntimeError("Mixing wells exhausted. Replace/validate plate before a new run; no automatic reuse.")
    final_water_well = dilution_wells[dilution_index]
    aqueous_cmd = build_command(aqueous_plan, final_water_well,
                               aq_config.SURFACTANT_WELLS[params["SW"]],
                               aq_config.SALT_STOCK_WELL, aq_config.WATER_WELL)
    final_oil_well = target_oil_well
    oil_cmd = None
    if oil_plan is not None:
        if target_so_well in dilution_wells or target_so_well in set(pure_oils.values()) | set(pure_sw.values()) | {aq_config.WATER_WELL, aq_config.SALT_STOCK_WELL, "H5"}:
            raise ValueError("Oil-stock well overlaps another reagent or reserved mixing well")
        loaded = [(key, val) for key, val in oil_config.stocks.items() if val.get("well") == target_so_well]
        if len(loaded) != 1:
            raise ValueError("Multiple oil stocks assigned to the same loaded well")
        final_oil_well = dilution_wells[dilution_index + 1]
        oil_cmd = build_oil_command(oil_plan, final_oil_well, target_so_well, target_oil_well)
    preparation_log = os.path.join(os.path.dirname(csv_file), "preparation_log.jsonl")
    def record_preparation(status):
        with open(preparation_log, "a", encoding="utf-8") as log:
            log.write(json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(),
                                  "row_index": int(row_index), "cycle": cycle,
                                  "status": status, "aqueous": aqueous_plan,
                                  "oil": oil_plan, "commands": [aqueous_cmd, oil_cmd]}) + "\n")
    record_preparation("planned")
    # Tell OT-2 the carrier oil before any pure-oil, stock or mixture transfer.
    send_cmd_wait_done(ser_ot2, f"oiltype|{params['OT']}", timeout=OT2_ACTION_TIMEOUT_SECONDS)

    # ========================================================================
    # Stage 1: pre-detection
    # ========================================================================
    print(f"\n--- Stage 1: Pre-detection ---")
    is_separated = False
    if sco_value == 0.0:
        print("  SCO=0: skipping oil-surfactant pre-detection; continuing to phase preparation.")
    else:
        cmd = f"{target_oil_well}_shiguan_oil_&_no_home"
        send_cmd_wait_done(ser_ot2, cmd, timeout=OT2_ACTION_TIMEOUT_SECONDS)

        cmd = f"{target_so_well}_shiguan_surfactant_&_no_home"
        send_cmd_wait_done(ser_ot2, cmd, timeout=OT2_ACTION_TIMEOUT_SECONDS)

        is_separated = ask_cv_for_result()

    if is_separated:
        reward = 0
        print("  Pre-detection found clear phase separation; reward=0 and this cycle stops early.")

        df_update = pd.read_csv(csv_file)
        df_update.loc[row_index, 'reward'] = reward
        df_update.to_csv(csv_file, index=False)
        print(f"  reward={reward} written to {csv_file}, row {row_index}.")

        if cycle % 5 == 0:
            print(f"\nCycle {cycle} ended. Please manually replace or refill consumables.")
            input("   Press Enter after consumables are ready...")
            return 0.0, dilution_index
        else:
            send_cmd(ser_motor, "m 3 1 10000", 1)
            send_cmd(ser_motor, "m 2 1 9600", 2)
            send_cmd(ser_motor, "g 35", 3)
            send_cmd(ser_motor, "m 1 0 42400", 22)
            send_cmd(ser_motor, "m 3 0 10000", 9)
            send_cmd(ser_motor, "g 53", 1.5)
            send_cmd(ser_motor, "m 3 1 22000", 10)
            send_cmd(ser_motor, "m 1 1 36700", 18)

            if cycle % 5 == 1:
                send_cmd(ser_motor, "m 2 1 2000", 3.5)
                send_cmd(ser_motor, "m 3 0 12000", 10)
                send_cmd(ser_motor, "g 35", 2)
                send_cmd(ser_motor, "m 2 1 13500", 7.5)
                send_cmd(ser_motor, "m 3 0 8000", 5.5)
                send_cmd(ser_motor, "g 53", 2)
                send_cmd(ser_motor, "m 3 1 20000", 11)
                send_cmd(ser_motor, "m 2 0 15900", 8)
                send_cmd(ser_motor, "m 1 0 37000", 7)
                send_cmd(ser_motor, "m 3 0 16000", 12)
                send_cmd(ser_motor, "g 35", 2)
                send_cmd(ser_motor, "m 1 1 42700", 20)
                send_cmd(ser_motor, "m 2 0 9200", 6)
                send_cmd(ser_motor, "m 3 0 6000", 4)
            elif cycle % 5 == 2:
                send_cmd(ser_motor, "m 2 1 15900", 8)
                send_cmd(ser_motor, "m 3 0 12000", 10)
                send_cmd(ser_motor, "g 35", 2)
                send_cmd(ser_motor, "m 2 1 10000", 6)
                send_cmd(ser_motor, "m 3 0 8000", 6.5)
                send_cmd(ser_motor, "g 53", 1)
                send_cmd(ser_motor, "m 3 1 20000", 13)
                send_cmd(ser_motor, "m 2 0 26300", 10)
                send_cmd(ser_motor, "m 1 0 37000", 13.5)
                send_cmd(ser_motor, "m 3 0 16000", 12.5)
                send_cmd(ser_motor, "g 35", 2)
                send_cmd(ser_motor, "m 1 1 42700", 20)
                send_cmd(ser_motor, "m 2 0 9200", 6)
                send_cmd(ser_motor, "m 3 0 6000", 4)
            elif cycle % 5 == 3:
                send_cmd(ser_motor, "m 2 1 25800", 12)
                send_cmd(ser_motor, "m 3 0 12000", 10)
                send_cmd(ser_motor, "g 35", 2)
                send_cmd(ser_motor, "m 2 1 9800", 6.5)
                send_cmd(ser_motor, "m 3 0 8000", 6.5)
                send_cmd(ser_motor, "g 53", 1)
                send_cmd(ser_motor, "m 3 1 20000", 13)
                send_cmd(ser_motor, "m 2 0 36000", 15)
                send_cmd(ser_motor, "m 1 0 37000", 14)
                send_cmd(ser_motor, "m 3 0 16000", 12)
                send_cmd(ser_motor, "g 35", 1.5)
                send_cmd(ser_motor, "m 1 1 42700", 20)
                send_cmd(ser_motor, "m 2 0 9200", 6)
                send_cmd(ser_motor, "m 3 0 6000", 4)
            elif cycle % 5 == 4:
                send_cmd(ser_motor, "m 2 1 35700", 15)
                send_cmd(ser_motor, "m 3 0 12000", 10)
                send_cmd(ser_motor, "g 35", 2)
                send_cmd(ser_motor, "m 2 1 9700", 6)
                send_cmd(ser_motor, "m 3 0 8000", 6.5)
                send_cmd(ser_motor, "g 53", 0.5)
                send_cmd(ser_motor, "m 3 1 20000", 13)
                send_cmd(ser_motor, "m 2 0 45800", 20)
                send_cmd(ser_motor, "m 1 0 37000", 14)
                send_cmd(ser_motor, "m 3 0 16000", 12.5)
                send_cmd(ser_motor, "g 35", 1.5)
                send_cmd(ser_motor, "m 1 1 42700", 20)
                send_cmd(ser_motor, "m 2 0 9200", 6)
                send_cmd(ser_motor, "m 3 0 6000", 4)

            return 0.0, dilution_index

    if sco_value != 0.0:
        print("  Pre-detection passed; continuing the physical experiment.")

    if cycle % 5 != 0:

        send_cmd(ser_motor, "m 3 1 10000", 1)
        send_cmd(ser_motor, "m 2 1 9600", 2)
        send_cmd(ser_motor, "g 35", 4)
        send_cmd(ser_motor, "m 1 0 42400", 22)
        send_cmd(ser_motor, "m 3 0 10000", 9)
        send_cmd(ser_motor, "g 53", 1.5)
        send_cmd(ser_motor, "m 3 1 22000", 10)
        send_cmd(ser_motor, "m 1 1 36700", 18)

        if cycle % 5 == 1:
            send_cmd(ser_motor, "m 2 1 2000", 3.5)
            send_cmd(ser_motor, "m 3 0 12000", 10)
            send_cmd(ser_motor, "g 35", 2)
            send_cmd(ser_motor, "m 2 1 13500", 7.5)
            send_cmd(ser_motor, "m 3 0 8000", 5.5)
            send_cmd(ser_motor, "g 53", 2)
            send_cmd(ser_motor, "m 3 1 20000", 11)
            send_cmd(ser_motor, "m 2 0 15900", 8)
            send_cmd(ser_motor, "m 1 0 37000", 7)
            send_cmd(ser_motor, "m 3 0 16000", 12)
            send_cmd(ser_motor, "g 35", 2)
        elif cycle % 5 == 2:
            send_cmd(ser_motor, "m 2 1 15900", 8)
            send_cmd(ser_motor, "m 3 0 12000", 10)
            send_cmd(ser_motor, "g 35", 2)
            send_cmd(ser_motor, "m 2 1 10000", 6)
            send_cmd(ser_motor, "m 3 0 8000", 6.5)
            send_cmd(ser_motor, "g 53", 1)
            send_cmd(ser_motor, "m 3 1 20000", 13)
            send_cmd(ser_motor, "m 2 0 26300", 10)
            send_cmd(ser_motor, "m 1 0 37000", 13.5)
            send_cmd(ser_motor, "m 3 0 16000", 12.5)
            send_cmd(ser_motor, "g 35", 2)
        elif cycle % 5 == 3:
            send_cmd(ser_motor, "m 2 1 25800", 12)
            send_cmd(ser_motor, "m 3 0 12000", 10)
            send_cmd(ser_motor, "g 35", 2)
            send_cmd(ser_motor, "m 2 1 9800", 6.5)
            send_cmd(ser_motor, "m 3 0 8000", 6.5)
            send_cmd(ser_motor, "g 53", 1)
            send_cmd(ser_motor, "m 3 1 20000", 13)
            send_cmd(ser_motor, "m 2 0 36000", 15)
            send_cmd(ser_motor, "m 1 0 37000", 14)
            send_cmd(ser_motor, "m 3 0 16000", 12)
            send_cmd(ser_motor, "g 35", 1.5)
        elif cycle % 5 == 4:
            send_cmd(ser_motor, "m 2 1 35700", 15)
            send_cmd(ser_motor, "m 3 0 12000", 10)
            send_cmd(ser_motor, "g 35", 2)
            send_cmd(ser_motor, "m 2 1 9700", 6)
            send_cmd(ser_motor, "m 3 0 8000", 6.5)
            send_cmd(ser_motor, "g 53", 0.5)
            send_cmd(ser_motor, "m 3 1 20000", 13)
            send_cmd(ser_motor, "m 2 0 45800", 20)
            send_cmd(ser_motor, "m 1 0 37000", 14)
            send_cmd(ser_motor, "m 3 0 16000", 12.5)
            send_cmd(ser_motor, "g 35", 1.5)

    # ========================================================================
    # Stage 2: reagent dilution
    # ========================================================================
    print(f"\n--- Stage 2: Reagent dilution ---")

    send_cmd_wait_done(ser_ot2, aqueous_cmd, timeout=OT2_ACTION_TIMEOUT_SECONDS)
    dilution_index += 1
    if oil_cmd is not None:
        send_cmd_wait_done(ser_ot2, oil_cmd, timeout=OT2_ACTION_TIMEOUT_SECONDS)
        dilution_index += 1
    record_preparation("prepared")

    # ========================================================================
    # Stage 3: chip dispensing
    # ========================================================================
    print(f"\n--- Stage 3: Chip dispensing ---")
    send_cmd_wait_done(ser_ot2, f"water_{final_water_well}_home_to_1_left_&_no_home", timeout=OT2_ACTION_TIMEOUT_SECONDS)
    send_cmd_wait_done(ser_ot2, f"oil_{final_oil_well}_home_to_1_right_&_no_home", timeout=OT2_ACTION_TIMEOUT_SECONDS)
    send_cmd_wait_done(ser_ot2, "MNP_home_to_1_left_&_no_home", timeout=OT2_ACTION_TIMEOUT_SECONDS)

    if cycle % 5 == 0:
        send_cmd(ser_motor, "m 3 1 10000", 1)
        send_cmd(ser_motor, "m 2 1 9600", 2)
        send_cmd(ser_motor, "g 35", 4)
        send_cmd(ser_motor, "m 1 0 42400", 22)
        send_cmd(ser_motor, "m 3 0 10000", 9)

    # ========================================================================
    # Stage 4: MNP transport and imaging
    # ========================================================================
    print(f"\n--- Stage 4: MNP transport and imaging ---")

    send_cmd(ser_motor, "m 2 1 37000", 12)
    send_cmd(ser_mnp, "R10000", 1)
    send_cmd(ser_motor, "m 3 1 15000", 4)
    send_cmd(ser_motor, "m 1 0 30000", 17)
    send_cmd(ser_motor, "g 82", 3)

    send_cmd(ser_motor, "m 3 1 9000", 6.5)
    send_cmd(ser_motor, "m 1 1 28500", 14)
    send_cmd(ser_motor, "m 3 0 14800", 12)
    send_cmd(ser_mnp, "L10000", 1)
    send_cmd(ser_motor, "g 5", 1.5)

    send_cmd(ser_motor, "m 3 1 6000", 4)
    send_cmd(ser_motor, "m 2 0 40500", 14)
    send_cmd(ser_motor, "m 1 0 31700", 14)
    send_cmd(ser_motor, "m 3 0 2500", 3.5)
    send_cmd(ser_motor, "g 25", 2)

    send_cmd(ser_motor, "m 3 1 14000", 2)
    send_cmd(ser_motor, "m 1 1 13600", 7)
    send_cmd(ser_motor, "m 2 1 18500", 9)
    send_cmd(ser_motor, "m 1 1 19200", 7)
    send_cmd(ser_motor, "m 2 1 12500", 8)

    # ========================================================================
    # Stage 5: CV scoring
    # ========================================================================
    print(f"\n--- Stage 5: CV droplet-quality scoring ---")
    time.sleep(1)
    reward = ask_chara_for_reward()

    try:
        df_update = pd.read_csv(csv_file)
        df_update.loc[row_index, 'reward'] = reward
        df_update.to_csv(csv_file, index=False)
        print(f"  reward={reward} written to {csv_file}, row {row_index}.")
    except Exception as e:
        print(f"  ERROR: failed to write CSV: {e}")

    # ========================================================================
    # Stage 6: camera reset and chip replacement
    # ========================================================================
    print(f"\n--- Stage 6: Camera reset and chip replacement ---")

    send_cmd(ser_motor, "m 2 0 12500", 5)
    send_cmd(ser_motor, "m 1 0 19200", 10)
    send_cmd(ser_motor, "m 2 0 18500", 9)
    send_cmd(ser_motor, "m 1 0 13600", 1)
    send_cmd(ser_motor, "m 3 0 14000", 11.5)
    send_cmd(ser_motor, "g 5", 1)

    if cycle % 5 == 1:
        send_cmd(ser_motor, "m 1 1 55000", 6)
        send_cmd(ser_motor, "m 3 0 5000", 12)
        send_cmd(ser_motor, "g 35", 1)
        send_cmd(ser_motor, "m 2 1 53500", 27)
        send_cmd(ser_motor, "m 3 0 10000", 9)
        send_cmd(ser_motor, "g 82", 2)
        send_cmd(ser_motor, "m 3 1 25000", 14)
        send_cmd(ser_motor, "m 2 1 4500", 4)
        send_cmd(ser_motor, "m 1 0 52000", 18)
        send_cmd(ser_motor, "m 2 0 17700", 10)
        send_cmd(ser_motor, "m 3 0 6800", 7)
        send_cmd(ser_motor, "g 35", 2)
        send_cmd(ser_motor, "m 1 1 29000", 8)
        send_cmd(ser_motor, "m 3 0 9000", 7.5)
        send_cmd(ser_motor, "g 82", 2)
        send_cmd(ser_motor, "m 3 1 15500", 10.5)
        send_cmd(ser_motor, "m 1 1 23500", 4)
        send_cmd(ser_motor, "m 2 1 12800", 7)
        send_cmd(ser_motor, "m 3 0 25000", 19)
        send_cmd(ser_motor, "g 35", 2)
        send_cmd(ser_motor, "m 1 1 20400", 12)
        send_cmd(ser_motor, "m 2 0 58800", 16)
        send_cmd(ser_motor, "m 3 0 3400", 7)

    elif cycle % 5 == 2:
        send_cmd(ser_motor, "m 1 1 55000", 6)
        send_cmd(ser_motor, "m 3 0 5000", 12)
        send_cmd(ser_motor, "g 35", 1)
        send_cmd(ser_motor, "m 2 1 34500", 18)
        send_cmd(ser_motor, "m 3 0 10000", 8)
        send_cmd(ser_motor, "g 82", 2)
        send_cmd(ser_motor, "m 3 1 26000", 15)
        send_cmd(ser_motor, "m 2 1 23500", 13)
        send_cmd(ser_motor, "m 1 0 52100", 17)
        send_cmd(ser_motor, "m 3 0 2000", 1)
        send_cmd(ser_motor, "m 2 0 17700", 10)
        send_cmd(ser_motor, "m 3 0 5800", 6.5)
        send_cmd(ser_motor, "g 35", 1.5)
        send_cmd(ser_motor, "m 1 1 29100", 8)
        send_cmd(ser_motor, "m 3 0 9000", 7.5)
        send_cmd(ser_motor, "g 82", 1.5)
        send_cmd(ser_motor, "m 3 1 15500", 10.5)
        send_cmd(ser_motor, "m 1 1 23500", 4)
        send_cmd(ser_motor, "m 2 0 6000", 5)
        send_cmd(ser_motor, "m 3 0 25000", 19)
        send_cmd(ser_motor, "g 35", 2)
        send_cmd(ser_motor, "m 1 1 20400", 12)
        send_cmd(ser_motor, "m 2 0 40000", 16)
        send_cmd(ser_motor, "m 3 0 3400", 7)

    elif cycle % 5 == 3:
        send_cmd(ser_motor, "m 1 1 55000", 6)
        send_cmd(ser_motor, "m 3 0 5000", 12)
        send_cmd(ser_motor, "g 35", 1)
        send_cmd(ser_motor, "m 2 1 10500", 16)
        send_cmd(ser_motor, "m 3 0 10000", 8)
        send_cmd(ser_motor, "g 82", 2)
        send_cmd(ser_motor, "m 3 1 26000", 2)
        send_cmd(ser_motor, "m 2 1 47500", 20)
        send_cmd(ser_motor, "m 1 0 52200", 17)
        send_cmd(ser_motor, "m 3 0 2000", 1)
        send_cmd(ser_motor, "m 2 0 17700", 10)
        send_cmd(ser_motor, "m 3 0 5800", 6)
        send_cmd(ser_motor, "g 35", 1.5)
        send_cmd(ser_motor, "m 1 1 29200", 8)
        send_cmd(ser_motor, "m 3 0 9000", 7.5)
        send_cmd(ser_motor, "g 82", 2)
        send_cmd(ser_motor, "m 3 1 15500", 10.5)
        send_cmd(ser_motor, "m 1 1 23500", 4)
        send_cmd(ser_motor, "m 2 0 29800", 3)
        send_cmd(ser_motor, "m 3 0 25000", 19)
        send_cmd(ser_motor, "g 35", 2)
        send_cmd(ser_motor, "m 1 1 20400", 12)
        send_cmd(ser_motor, "m 2 0 16200", 10)
        send_cmd(ser_motor, "m 3 0 3400", 7)

    elif cycle % 5 == 4:
        send_cmd(ser_motor, "m 1 1 55000", 6)
        send_cmd(ser_motor, "m 3 0 5000", 12)
        send_cmd(ser_motor, "g 35", 1)
        send_cmd(ser_motor, "m 2 0 4500", 8)
        send_cmd(ser_motor, "m 3 0 10000", 9)
        send_cmd(ser_motor, "g 82", 2)
        send_cmd(ser_motor, "m 3 1 26000", 1)
        send_cmd(ser_motor, "m 2 1 62500", 30)
        send_cmd(ser_motor, "m 1 0 52200", 17)
        send_cmd(ser_motor, "m 3 0 2000", 1)
        send_cmd(ser_motor, "m 2 0 17900", 10)
        send_cmd(ser_motor, "m 3 0 5800", 6.5)
        send_cmd(ser_motor, "g 35", 1.5)
        send_cmd(ser_motor, "m 1 1 29200", 8)
        send_cmd(ser_motor, "m 3 0 9000", 7.5)
        send_cmd(ser_motor, "g 82", 1)
        send_cmd(ser_motor, "m 3 1 15500", 10.5)
        send_cmd(ser_motor, "m 1 1 23500", 4)
        send_cmd(ser_motor, "m 2 0 45000", 22)
        send_cmd(ser_motor, "m 3 0 25000", 19)
        send_cmd(ser_motor, "g 35", 2)
        send_cmd(ser_motor, "m 1 1 20400", 12)
        send_cmd(ser_motor, "m 2 0 800", 1)
        send_cmd(ser_motor, "m 3 0 3400", 7)

    elif cycle % 5 == 0:
        send_cmd(ser_motor, "m 1 1 75600", 22)
        send_cmd(ser_motor, "m 2 0 6100", 7)
        send_cmd(ser_motor, "g 90", 1)
        send_cmd(ser_motor, "m 3 0 12700", 2)

    print(f"\nExperiment cycle {cycle} completed. Reward = {reward:.4f}")

    if cycle % 5 == 0:
        input("\nPlease manually replace or refill consumables, then press Enter to continue...\n")

    return reward, dilution_index


# ============================================================================
# 6. Main loop
# ============================================================================

def main():
    print("\n" + "="*60)
    print("   A3OF Master Closed-Loop Controller")
    print("   Fully autonomous droplet microfluidic Bayesian optimization loop")
    print("="*60)

    if not os.path.exists(CSV_FILE):
        print(f"ERROR: cannot find {CSV_FILE}. Please make sure the data file exists.")
        sys.exit(1)

    df = pd.read_csv(CSV_FILE)
    initial_rows = len(df)
    print(f"Loaded {initial_rows} historical experiment records.")

    # Validate the user-supplied thresholds before any hardware connection.
    convergence = ConvergenceMonitor(stopping_config.HAMMING_THRESHOLD,
                                    stopping_config.REWARD_DISTANCE_THRESHOLD,
                                    stopping_config.REQUIRED_CONSECUTIVE)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    convergence_file = os.path.join(os.path.dirname(CSV_FILE), f"convergence_{run_id}.jsonl")
    stop_reason = "maximum_iterations"
    completed_cycles = 0
    connect_hardware()

    for sig_file in [PRE_DETECT_SIGNAL, CHARA_SIGNAL]:
        if not os.path.exists(sig_file):
            with open(sig_file, 'w') as f:
                f.write("WAITING")

    dilution_index = 0
    cycle = 1

    print("\n" + "="*60)
    print("   Closed-loop optimization started.")
    print("="*60)

    try:
        while cycle <= MAX_ITERATIONS:
            print(f"\n{'-'*40}")
            print(f"Cycle {cycle}: BO is analyzing data and recommending a recipe...")

            if BOFIRE_AVAILABLE:
                new_exp = bo_recommend(CSV_FILE)
            else:
                new_exp = random_recommend()

            df = pd.read_csv(CSV_FILE)
            df = pd.concat([df, new_exp], ignore_index=True)
            df.to_csv(CSV_FILE, index=False)

            new_row_index = len(df) - 1
            last_row = df.iloc[-1]
            params = {
                "SW":  str(last_row["SW"]).strip(),
                "SCW": float(last_row["Rwater"]),
                "SCO": float(last_row["ROil"]),
                "OT":  str(last_row["Oil"]).strip(),
                "SO":  str(last_row["SO"]).strip(),
                "Ion": float(last_row["Ion"]),
            }

            reward, dilution_index = execute_single_experiment(
                params, cycle, CSV_FILE, new_row_index, dilution_index
            )

            completed_cycles += 1
            state = convergence.update(params, reward, new_row_index)
            state.update(cycle=cycle, hamming_threshold=convergence.hamming_threshold,
                         reward_threshold=convergence.reward_threshold)
            with open(convergence_file, "a", encoding="utf-8") as log:
                log.write(json.dumps(state, ensure_ascii=False) + "\n")
            cycle += 1
            if state["stop"]:
                stop_reason = "consecutive_distance_thresholds"
                print("Convergence criteria met; no further experiment will be requested.")
                break

    except KeyboardInterrupt:
        stop_reason = "user_interrupted"
        print("\n\nUser interrupted the run. Exiting safely...")
        emit_stop()
    except Exception as e:
        stop_reason = "runtime_error"
        print(f"\nERROR: runtime exception: {e}")
        traceback.print_exc()
        emit_stop()
    finally:
        disconnect_hardware()
        with open(convergence_file + ".summary.json", "w", encoding="utf-8") as out:
            json.dump({"stop_reason": stop_reason, "completed_cycles": completed_cycles,
                       "best_new_trial": convergence.best}, out, indent=2)
        print(f"\nClosed-loop run ended after {completed_cycles} experiment cycles.")
        print(f"   Data saved to: {CSV_FILE}")


# ============================================================================
# 7. Entrypoint
# ============================================================================
if __name__ == "__main__":
    main()
