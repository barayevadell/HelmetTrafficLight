# detect_gui_from_data.py — Dual Display, NMS for People, Accurate Rider Detection, Full Counting + Decision Writing to Traffic Light
import math
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
import json
import time

import numpy as np
from PIL import Image, ImageTk

from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from supervision import Detections, BoxAnnotator, LabelAnnotator

# ===== General Settings =====
PROJECT_ROOT = Path(__file__).resolve().parents[1]   # Project folder
DATA_DIR = PROJECT_ROOT / "src" / "data"             # Image source
BRIDGE_DIR = PROJECT_ROOT / "runtime"                # Where the traffic light decision will be stored
BRIDGE_FILE = BRIDGE_DIR / "decision.json"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# Display
DISPLAY_MAX_W = 900
DISPLAY_MAX_H = 700

# Confidence thresholds
CONF_COCO = 0.25
CONF_HELMET = 0.25

# Required ratio of helmets to riders to allow green light:
# 1.0 = all must wear helmets; 0.5 = at least half; 0.0 = no requirement (demo)
REQUIRED_RATIO = 1.0


# ===== Geometry / Utility Helpers =====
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

def nms(boxes, scores, iou_thr=0.5):
    if not boxes:
        return []
    idxs = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []
    while idxs:
        i = idxs.pop(0)
        keep.append(i)
        idxs = [j for j in idxs if iou(boxes[i], boxes[j]) < iou_thr]
    return keep

def is_rider(person_box, bike_boxes):
    px1, py1, px2, py2 = person_box
    pw, ph = px2 - px1, py2 - py1
    for m in bike_boxes:
        mx1, my1, mx2, my2 = m
        mw, mh = mx2 - mx1, my2 - my1
        # 1) IoU
        xa1, ya1, xa2, ya2 = person_box
        xb1, yb1, xb2, yb2 = m
        inter = max(0, min(xa2, xb2) - max(xa1, xb1)) * max(0, min(ya2, yb2) - max(ya1, yb1))
        if inter > 0.03 * ((xa2 - xa1) * (ya2 - ya1) + (xb2 - xb1) * (yb2 - yb1) - inter + 1e-6):
            return True
        # 2) Person center inside expanded motorcycle area
        cx, cy = center(person_box)
        expand = 0.15
        ex1 = mx1 - expand * mw; ex2 = mx2 + expand * mw
        ey1 = my1 - expand * mh; ey2 = my2 + expand * mh
        if ex1 <= cx <= ex2 and ey1 <= cy <= ey2:
            return True
        # 3) Horizontal overlap + vertical proximity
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


# ===== Model Loading =====
def load_models():
    print("Loading models... (first time may download weights)")
    coco = YOLO("yolov8n.pt")  # COCO: person/motorcycle/...
    helmet_pt = hf_hub_download(repo_id="sharathhhhh/safetyHelmet-detection-yolov8", filename="best.pt")
    helmet = YOLO(helmet_pt)   # Helmet model
    print("Models loaded successfully!")
    return coco, helmet


# ===== Image Analysis =====
def analyze_image(path, yolo_coco, yolo_helmet):
    original = Image.open(path).convert("RGB")

    # --- COCO ---
    r_coco = yolo_coco.predict(path, conf=CONF_COCO, verbose=False)[0]
    names_coco = r_coco.names

    person_boxes_raw, person_scores = [], []
    bike_boxes = []
    for b in r_coco.boxes:
        cls_name = names_coco[int(b.cls)]
        box = b.xyxy[0].tolist()
        score = float(b.conf.item()) if hasattr(b.conf, "item") else float(b.conf)
        if cls_name == "person":
            person_boxes_raw.append(box)
            person_scores.append(score)
        elif cls_name == "motorcycle":
            bike_boxes.append(box)

    keep_idx = nms(person_boxes_raw, person_scores, iou_thr=0.5)
    person_boxes = [person_boxes_raw[i] for i in keep_idx]

    has_moto = len(bike_boxes) > 0
    persons_total = len(person_boxes)

    # --- Helmets ---
    r_helmet = yolo_helmet.predict(path, conf=CONF_HELMET, verbose=False)[0]
    names_h = r_helmet.names
    with_helmet_boxes, without_helmet_boxes = [], []
    for b in r_helmet.boxes:
        label = names_h[int(b.cls)].strip().lower().replace("_", " ")
        box = b.xyxy[0].tolist()
        if label == "helmet" or label.startswith("with helmet"):
            with_helmet_boxes.append(box)
        elif label.startswith("without helmet") or label == "no helmet":
            without_helmet_boxes.append(box)

    # --- Who is a rider? ---
    rider_mask = [False] * persons_total
    for i, p in enumerate(person_boxes):
        rider_mask[i] = is_rider(p, bike_boxes)
    riders_total = sum(rider_mask)

    # --- Helmet detection per rider (head area) ---
    riders_with_helmet = 0
    riders_without_helmet = 0
    riders_ambiguous = 0

    for i, p in enumerate(person_boxes):
        head = top_head_box(p, frac=0.35)
        pos = any(iou(head, h) > 0.05 for h in with_helmet_boxes)
        neg = any(iou(head, nh) > 0.05 for nh in without_helmet_boxes)
        if pos and not neg:
            if rider_mask[i]:
                riders_with_helmet += 1
        elif neg and not pos:
            if rider_mask[i]:
                riders_without_helmet += 1
        elif pos and neg:
            if rider_mask[i]:
                riders_ambiguous += 1
        else:
            # Not detected — count as without helmet (conservative)
            if rider_mask[i]:
                riders_without_helmet += 1

    # --- Text for display ---
    pretty_text = (
        f"אופנוע: {'נמצא' if has_moto else 'לא נמצא'}\n"
        f"א/נשים בסצנה: {persons_total} | רוכבים: {riders_total}\n"
        f"קסדות על רוכבים: {riders_with_helmet}/{riders_total}"
        + (f" | לא חד־משמעי: {riders_ambiguous}" if riders_ambiguous else "")
    )

    # --- Annotated image ---
    annotated_np = np.array(original.copy())

    def overlay(det, base_img):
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

    annotated_np = overlay(r_coco, annotated_np)
    annotated_np = overlay(r_helmet, annotated_np)
    annotated = Image.fromarray(annotated_np)

    # --- Result for traffic light system ---
    result_dict = {
        "has_motorcycle": int(has_moto),
        "riders_total": int(riders_total),
        "riders_with_helmet": int(riders_with_helmet),
        "riders_without_helmet": int(riders_without_helmet),
        "riders_ambiguous": int(riders_ambiguous),
        "required_ratio": float(REQUIRED_RATIO),
    }

    return result_dict, pretty_text, original, annotated

# ===== Write Decision to Traffic Light =====
def write_decision_bridge(result: dict):
    BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    riders = max(0, int(result.get("riders_total", 0)))
    with_h = max(0, int(result.get("riders_with_helmet", 0)))
    req = max(0.0, float(result.get("required_ratio", REQUIRED_RATIO)))
    allow_green = True
    if riders > 0:
        ratio = with_h / riders
        allow_green = ratio >= req
    payload = {
        **result,
        "allow_green": bool(allow_green),
        "updated_at": time.time()
    }
    with open(BRIDGE_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

# ===== GUI =====
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("זיהוי אופנוע + קסדה (מתיקיית data) — NMS לרוכבים וספירה מלאה")
        self.geometry("1400x950")
        self.configure(bg="#f7f7f8")

        try:
            self.yolo_coco, self.yolo_helmet = load_models()
        except Exception as e:
            messagebox.showerror("שגיאה", f"שגיאה בטעינת מודלים:\n{e}")
            raise

        top = tk.Frame(self, bg="#f7f7f8")
        top.pack(fill="x", padx=12, pady=8)
        tk.Button(top, text="בחר תמונה מתוך data…", command=self.pick_from_data, width=24).pack(side="left", padx=4)
        tk.Button(top, text="רענן רשימה", command=self.refresh_list).pack(side="left", padx=4)
        tk.Label(top, text=f"נתיב: {DATA_DIR.resolve()}", bg="#f7f7f8").pack(side="left", padx=12)

        mid = tk.Frame(self, bg="#f7f7f8"); mid.pack(fill="both", expand=True, padx=12, pady=8)
        left = tk.Frame(mid, bg="#f7f7f8"); left.pack(side="left", fill="y")
        tk.Label(left, text="קבצים ב-data:", bg="#f7f7f8").pack(anchor="w")
        self.listbox = tk.Listbox(left, width=40, height=36); self.listbox.pack(side="left", fill="y")
        self.listbox.bind("<Double-Button-1>", self.on_open_selected)
        sb = tk.Scrollbar(left, orient="vertical", command=self.listbox.yview); sb.pack(side="right", fill="y")
        self.listbox.config(yscrollcommand=sb.set)

        right = tk.Frame(mid, bg="#f7f7f8"); right.pack(side="left", fill="both", expand=True, padx=10)
        imgs = tk.Frame(right, bg="#f7f7f8"); imgs.pack(fill="both", expand=True)
        tk.Label(imgs, text="תמונה מקורית", bg="#f7f7f8", font=("Arial", 12, "bold")).grid(row=0, column=0, pady=(0, 6))
        tk.Label(imgs, text="תמונה מנותחת", bg="#f7f7f8", font=("Arial", 12, "bold")).grid(row=0, column=1, pady=(0, 6))
        self.panel_orig = tk.Label(imgs, bg="#e9ecef"); self.panel_anno = tk.Label(imgs, bg="#e9ecef")
        self.panel_orig.grid(row=1, column=0, padx=8, pady=8, sticky="nsew")
        self.panel_anno.grid(row=1, column=1, padx=8, pady=8, sticky="nsew")
        imgs.grid_columnconfigure(0, weight=1); imgs.grid_columnconfigure(1, weight=1); imgs.grid_rowconfigure(1, weight=1)

        self.lbl_result = tk.Label(self, text="תוצאה תופיע כאן", bg="#f7f7f8", font=("Arial", 14))
        self.lbl_result.pack(pady=6)

        bottom = tk.Frame(self, bg="#f7f7f8"); bottom.pack(fill="x", padx=12, pady=8)
        tk.Button(bottom, text="שמור JSON לתוצאה האחרונה", command=self.save_last_json).pack(side="left")

        self.last_result = None
        self.last_img_path = None

        self.refresh_list()

    def refresh_list(self):
        self.listbox.delete(0, tk.END)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        files = [f for f in DATA_DIR.iterdir() if f.suffix.lower() in IMG_EXTS]
        for f in sorted(files):
            self.listbox.insert(tk.END, f.name)

    def on_open_selected(self, event=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        fname = self.listbox.get(sel[0])
        self.open_and_analyze(DATA_DIR / fname)

    def pick_from_data(self):
        path = filedialog.askopenfilename(
            title="בחר תמונה מתוך data",
            initialdir=str(DATA_DIR.resolve()),
            filetypes=[("Images", "*.jpg;*.jpeg;*.png;*.webp")]
        )
        if path:
            self.open_and_analyze(Path(path))

    def open_and_analyze(self, path: Path):
        try:
            res, pretty, img_orig, img_anno = analyze_image(str(path), self.yolo_coco, self.yolo_helmet)
        except Exception as e:
            messagebox.showerror("שגיאה", f"נכשלה ניתוח תמונה:\n{e}")
            return

        self.last_result = res
        self.last_img_path = path

        # Write decision for traffic light
        write_decision_bridge(res)

        self.lbl_result.config(text=pretty)
        tk_img_orig = fit_to_box(img_orig, DISPLAY_MAX_W, DISPLAY_MAX_H, upscale=True, pad=True)
        tk_img_anno = fit_to_box(img_anno, DISPLAY_MAX_W, DISPLAY_MAX_H, upscale=True, pad=True)
        self.panel_orig.configure(image=tk_img_orig); self.panel_orig.image = tk_img_orig
        self.panel_anno.configure(image=tk_img_anno); self.panel_anno.image = tk_img_anno

    def save_last_json(self):
        if self.last_result is None or self.last_img_path is None:
            messagebox.showinfo("מידע", "אין תוצאה לשמירה עדיין.")
            return
        out_name = f"{self.last_img_path.stem}_result.json"
        out_path = filedialog.asksaveasfilename(
            title="שמור JSON", initialfile=out_name,
            defaultextension=".json", filetypes=[("JSON", "*.json")]
        )
        if not out_path:
            return
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.last_result, f, ensure_ascii=False, indent=2)
        messagebox.showinfo("נשמר", f"נשמר בהצלחה:\n{out_path}")


if __name__ == "__main__":
    app = App()
    app.mainloop()
