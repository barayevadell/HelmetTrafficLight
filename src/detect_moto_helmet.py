import math
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
import json
import time

import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from supervision import Detections, BoxAnnotator, LabelAnnotator

# ===== Paths and Settings =====
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "src" / "data"
BRIDGE_FILE = PROJECT_ROOT / "runtime" / "decision.json"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

DISPLAY_MAX_W = 900
DISPLAY_MAX_H = 700

CONF_COCO = 0.25
CONF_HELMET = 0.25
REQUIRED_RATIO = 1.0

# ===== Geometry Helpers =====
def iou(a, b):
    xa1, ya1, xa2, ya2 = a
    xb1, yb1, xb2, yb2 = b
    inter = max(0, min(xa2, xb2) - max(xa1, xb1)) * max(0, min(ya2, yb2) - max(ya1, yb1))
    if inter <= 0:
        return 0.0
    area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
    area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
    union = area_a + area_b - inter + 1e-6
    return inter / union

def center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

def overlap_1d(a1, a2, b1, b2):
    return max(0, min(a2, b2) - max(a1, b1))

def top_head_box(person_xyxy, frac=0.35):
    x1, y1, x2, y2 = person_xyxy
    h = y2 - y1
    return [x1, y1, x2, y1 + frac * h]

def is_rider(person_box, bike_boxes):
    px1, py1, px2, py2 = person_box
    pw, ph = px2 - px1, py2 - py1
    for m in bike_boxes:
        mx1, my1, mx2, my2 = m
        mw, mh = mx2 - mx1, my2 - my1
        if iou(person_box, m) > 0.03:
            return True
        cx, cy = center(person_box)
        expand = 0.15
        ex1 = mx1 - expand * mw; ex2 = mx2 + expand * mw
        ey1 = my1 - expand * mh; ey2 = my2 + expand * mh
        if ex1 <= cx <= ex2 and ey1 <= cy <= ey2:
            return True
        horiz = overlap_1d(px1, px2, mx1, mx2)
        if horiz >= 0.35 * max(pw, mw) and abs(cy - (my1 + my2) / 2) < 0.25 * max(mh, ph):
            return True
    return False

def fit_to_box(pil_img: Image.Image, box_w: int, box_h: int, upscale=True, pad=True, bg=(233, 236, 239)):
    w, h = pil_img.size
    scale = min(box_w / w, box_h / h)
    if not upscale:
        scale = min(1.0, scale)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    if pad:
        canvas = Image.new("RGB", (box_w, box_h), bg)
        off = ((box_w - new_w) // 2, (box_h - new_h) // 2)
        canvas.paste(img, off)
        return ImageTk.PhotoImage(canvas)
    return ImageTk.PhotoImage(img)

# ===== Write Decision to Traffic Light =====
def write_decision_bridge(result: dict):
    BRIDGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    riders = int(result.get("riders_total", 0))
    with_h = int(result.get("riders_with_helmet", 0))
    req = float(result.get("required_ratio", REQUIRED_RATIO))

    if riders == 0:
        allow_green = False
    else:
        allow_green = (with_h / riders) >= req

    payload = {
        **result,
        "allow_green": bool(allow_green),
        "updated_at": time.time()
    }

    with open(BRIDGE_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("[DEBUG] Decision written:", payload)

# ===== Models and Image Analysis =====
def load_models():
    print("Loading models...")
    coco = YOLO("yolov8n.pt")
    helmet_path = hf_hub_download(repo_id="sharathhhhh/safetyHelmet-detection-yolov8", filename="best.pt")
    helmet = YOLO(helmet_path)
    print("Models loaded!")
    return coco, helmet

def analyze_image(path, yolo_coco, yolo_helmet):
    original = Image.open(path).convert("RGB")
    r_coco = yolo_coco.predict(path, conf=CONF_COCO, verbose=False)[0]
    names_coco = r_coco.names

    person_boxes = [b.xyxy[0].tolist() for b in r_coco.boxes if names_coco[int(b.cls)] == "person"]
    bike_boxes = [b.xyxy[0].tolist() for b in r_coco.boxes if names_coco[int(b.cls)] == "motorcycle"]

    rider_mask = [is_rider(p, bike_boxes) for p in person_boxes]
    riders_total = sum(rider_mask)

    r_helmet = yolo_helmet.predict(path, conf=CONF_HELMET, verbose=False)[0]
    names_h = r_helmet.names
    with_helmet_boxes = [b.xyxy[0].tolist() for b in r_helmet.boxes if "helmet" in names_h[int(b.cls)].lower()]

    riders_with_helmet = 0
    for i, p in enumerate(person_boxes):
        if rider_mask[i]:
            head = top_head_box(p)
            if any(iou(head, h) > 0.05 for h in with_helmet_boxes):
                riders_with_helmet += 1

    result = {
        "has_motorcycle": int(bool(bike_boxes)),
        "riders_total": riders_total,
        "riders_with_helmet": riders_with_helmet,
        "riders_without_helmet": riders_total - riders_with_helmet,
        "riders_ambiguous": 0,
        "required_ratio": REQUIRED_RATIO
    }
    return result, original, r_coco, r_helmet

# ===== GUI =====
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("זיהוי אופנועים וקסדות + רמזור")
        self.geometry("1400x900")

        self.yolo_coco, self.yolo_helmet = load_models()
        self.last_result = None

        self.listbox = tk.Listbox(self)
        self.listbox.pack(side="left", fill="y")
        self.listbox.bind("<Double-Button-1>", self.on_open_selected)
        self.panel = tk.Label(self)
        self.panel.pack(fill="both", expand=True)

        self.refresh_list()

    def refresh_list(self):
        self.listbox.delete(0, tk.END)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for f in sorted(DATA_DIR.glob("*")):
            if f.suffix.lower() in IMG_EXTS:
                self.listbox.insert(tk.END, f.name)

    def on_open_selected(self, event=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        fname = self.listbox.get(sel[0])
        path = DATA_DIR / fname
        self.process(path)

    def process(self, path):
        res, img, det1, det2 = analyze_image(str(path), self.yolo_coco, self.yolo_helmet)
        self.last_result = res  # <<< REQUIRED!
        write_decision_bridge(self.last_result)

        np_img = np.array(img)
        np_img = self.overlay(det1, np_img)
        np_img = self.overlay(det2, np_img)
        img_pil = Image.fromarray(np_img)
        tk_img = fit_to_box(img_pil, DISPLAY_MAX_W, DISPLAY_MAX_H)
        self.panel.configure(image=tk_img)
        self.panel.image = tk_img

    def overlay(self, det, base_img):
        if det and len(det.boxes) > 0:
            d = Detections(
                xyxy=det.boxes.xyxy.cpu().numpy(),
                class_id=det.boxes.cls.cpu().numpy().astype(int),
                confidence=det.boxes.conf.cpu().numpy()
            )
            labels = [det.names[c] for c in d.class_id]
            ba = BoxAnnotator()
            la = LabelAnnotator()
            out = ba.annotate(base_img, d)
            return la.annotate(out, d, labels=labels)
        return base_img

# ===== Entry Point =====
if __name__ == "__main__":
    app = App()
    app.mainloop()
