import cv2
import numpy as np
import mss
import win32gui
import math
import ctypes
import time
import os
from communication_config import signal_path

# ==========================================
# 1. Target window and crop settings
# ==========================================
WINDOW_TITLE = "LDPlayer"

CROP_TOP = 40
CROP_BOTTOM = 0
CROP_LEFT = 0
CROP_RIGHT = 0

def get_window_rect(window_title):
    hwnd = win32gui.FindWindow(None, window_title)
    if not hwnd or win32gui.IsIconic(hwnd): return None
    rect = win32gui.GetWindowRect(hwnd)
    return {"left": rect[0] + 2, "top": rect[1] + 30, "width": rect[2] - rect[0] - 4, "height": rect[3] - rect[1] - 32}


# ==========================================
# 2. Droplet scoring algorithm
# ==========================================
from cluster_scoring import score_frame

# Coordinates on the captured image after the window crop; None = central 600 x 600px (clipped to frame size).
SCORING_ROI = None

def run_cv_algorithm(frame):
    h, w = frame.shape[:2]
    rw, rh = min(600, w), min(600, h)
    roi = SCORING_ROI or ((w-rw)//2, (h-rh)//2, rw, rh)
    x,y,rw,rh = roi
    if x < 0 or y < 0 or rw <= 0 or rh <= 0 or x+rw > w or y+rh > h:
        raise ValueError("Scoring ROI outside captured frame")
    data, binary, corrected, white = score_frame(frame, roi)
    # Archive exact captured input, ROI and per-region metrics for reproducibility.
    import json
    from datetime import datetime
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scoring_records",
                          datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    os.makedirs(folder)
    if not cv2.imwrite(os.path.join(folder, "frame.png"), frame):
        raise IOError("Cannot save scoring frame")
    summary = dict(data)
    summary["regions"] = [{k: (v.item() if isinstance(v, np.generic) else v)
                           for k,v in r.items() if k not in ("contour", "hull")}
                          for r in data["regions"]]
    with open(os.path.join(folder, "score.json"), "w", encoding="utf-8") as out:
        json.dump(summary, out, indent=2)
    return frame.copy(), data


# ==========================================
# 3. File-based command loop
# ==========================================
SIGNAL_FILE = signal_path("chara_signal.txt")


def write_status(value):
    temporary = SIGNAL_FILE + ".worker.tmp"
    with open(temporary, "w", encoding="utf-8") as out:
        out.write(value)
    os.replace(temporary, SIGNAL_FILE)


def main():
    # ==========================================
    # 0. Windows DPI setup
    # ==========================================
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        ctypes.windll.user32.SetProcessDPIAware()
    
    
    sct = mss.mss()
    if not os.path.exists(SIGNAL_FILE):
        write_status("WAITING")
    
    print(f"\n[{time.strftime('%H:%M:%S')}] AutoChara background mode started. Monitoring window [{WINDOW_TITLE}] ...")
    print("Waiting for EVALUATE command from main program...")
    
    while True:
        try:
            with open(SIGNAL_FILE, 'r') as f:
                cmd = f.read().strip()
        except Exception:
            cmd = "WAITING"
    
        if cmd == "EVALUATE":
            print(f"\n[{time.strftime('%H:%M:%S')}] Received evaluation command. Capturing screen for scoring...")
            write_status("PROCESSING")
    
            try:
    
                monitor = get_window_rect(WINDOW_TITLE)
    
                if monitor:
                    screenshot = sct.grab(monitor)
                    frame = np.array(screenshot)
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    
                    h, w = frame.shape[:2]
                    if h > CROP_TOP + CROP_BOTTOM and w > CROP_LEFT + CROP_RIGHT:
                        frame = frame[CROP_TOP : h-CROP_BOTTOM, CROP_LEFT : w-CROP_RIGHT]
    
                        _, data = run_cv_algorithm(frame)
    
                        if data:
                            reward = data['reward']
                            print(f"[{time.strftime('%H:%M:%S')}] Scoring successful. Reward = {reward:.4f}")
                            write_status(f"RESULT_{reward:.17g}")
                        else:
                            print(f"[{time.strftime('%H:%M:%S')}] No valid droplet features extracted; returning FAIL.")
                            write_status("ERROR_Capture or analysis failed; check worker console")
                    else:
                        print("Screen size is abnormal.")
                        write_status("ERROR_Capture or analysis failed; check worker console")
                else:
                    print("Target window not found. Confirm it is running and not minimized.")
                    write_status("ERROR_Capture or analysis failed; check worker console")
    
            except Exception as e:
                print(f"Core analysis logic crashed: {e}")
                write_status("ERROR_Capture or analysis failed; check worker console")
    
        time.sleep(0.1)

if __name__ == "__main__":
    main()
