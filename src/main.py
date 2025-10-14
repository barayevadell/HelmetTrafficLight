import sys
import subprocess
import json
import time
from pathlib import Path

# ===== Traffic Light (OpenCV) =====
import cv2
import numpy as np
from traffic_light import TrafficLightFSM, draw_traffic_light

WINDOW_NAME = "Traffic Light Demo"

THIS_DIR = Path(__file__).resolve().parent         # src/
PROJECT_ROOT = THIS_DIR.parent                     # HelmetTrafficLight/
BRIDGE_FILE = PROJECT_ROOT / "runtime" / "decision.json"

# ---------- Read decision from JSON ----------
def read_allow_green() -> tuple[bool, bool]:
    """
    Reads runtime/decision.json if it exists.
    Returns (allow_green, has_real_data)
    If no file – returns (True, False), meaning green is allowed and there’s no real decision yet.
    """
    try:
        print(f"[DEBUG] Trying to read file: {BRIDGE_FILE.resolve()}")
        if not BRIDGE_FILE.exists():
            print("[WARNING] File does not exist yet – using default (True)")
            return True, False
        with open(BRIDGE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        allow = bool(data.get("allow_green", True))
        print(f"[DEBUG] allow_green = {allow}")
        return allow, True
    except Exception as e:
        print(f"[ERROR] Failed to read decision.json: {e}")
        return True, False

# ---------- Traffic Light Demo ----------
def run_traffic_light_demo(stop_when_proc_exits: subprocess.Popen | None = None):
    fsm = TrafficLightFSM()
    last_check = 0.0
    allow_green = True
    has_data = False

    while True:
        # Check every 0.2 seconds
        now = time.time()
        if now - last_check > 0.2:
            allow_green, has_data = read_allow_green()
            last_check = now

        block_reason = not allow_green
        print(f"[STATE] block_reason={block_reason}  →  fsm.state before: {fsm.state}")

        # Draw traffic light
        frame = np.full((360, 540, 3), 225, dtype=np.uint8)

        # Show text only if there is a real blocking decision from file
        if block_reason and has_data:
            cv2.putText(
                frame,
                "Helmet required - red light paused",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

        state = fsm.update(block_reason=block_reason)
        draw_traffic_light(frame, state)

        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord("q"):
            break
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()

# ---------- Launch helmet detection GUI ----------
DETECT_SCRIPT = THIS_DIR / "detect_gui_from_data.py"

def launch_detect_gui() -> subprocess.Popen | None:
    if not DETECT_SCRIPT.exists():
        print(f"[!] File not found: {DETECT_SCRIPT}")
        return None
    try:
        return subprocess.Popen([sys.executable, str(DETECT_SCRIPT)])
    except Exception as e:
        print(f"[!] Failed to launch detect_gui_from_data.py: {e}")
        return None

# ---------- Entry point ----------
def main():
    mode = (sys.argv[1].lower() if len(sys.argv) > 1 else "both").strip()
    proc = None
    try:
        if mode in ("both", "all", "b"):
            proc = launch_detect_gui()
            run_traffic_light_demo()
        elif mode in ("helmet", "detect", "yolo"):
            proc = launch_detect_gui()
            if proc is not None:
                proc.wait()
        elif mode in ("traffic", "tl", "light"):
            run_traffic_light_demo()
        else:
            print(f"[!] Unknown mode: {mode} — running 'both' as default")
            proc = launch_detect_gui()
            run_traffic_light_demo()
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

if __name__ == "__main__":
    main()
