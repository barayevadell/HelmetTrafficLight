"""
טעינת תמונות מהדיסק (במקום מצלמה).
כולל פונקציות:
- load_image: טעינת תמונה אחת
- load_images_from_folder: טעינת כל התמונות בתיקייה
- letterbox: התאמת גודל עם שמירת יחס (רקע בצבע אחיד)
- load_and_fit: קיצור - טעינה + התאמה לקנבס

שימוש לדוגמה:
    from video_stream import load_and_fit
    frame = load_and_fit("data/test1.jpg", canvas_size=(360, 540))
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Generator, Tuple


def load_image(path: str) -> np.ndarray:
    """
    טוען תמונה אחת מהדיסק (BGR).
    :param path: נתיב לקובץ תמונה
    :return: np.ndarray (HxWx3)
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"לא נמצאה תמונה בנתיב: {p.as_posix()}")
    img = cv2.imread(p.as_posix(), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"נכשל לטעון את התמונה: {p.as_posix()}")
    return img


def load_images_from_folder(folder: str, patterns=("*.jpg", "*.png")) -> Generator[np.ndarray, None, None]:
    """
    גנרטור שמחזיר תמונות אחת־אחת מתוך תיקייה.
    :param folder: נתיב לתיקייה
    :param patterns: תבניות קבצים (סיומות)
    """
    root = Path(folder)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"תיקייה לא קיימת: {root.as_posix()}")

    paths = []
    for pat in patterns:
        paths.extend(root.glob(pat))
    paths = sorted(paths)

    if not paths:
        raise FileNotFoundError(f"לא נמצאו תמונות בתיקייה: {root.as_posix()}")

    for p in paths:
        img = cv2.imread(p.as_posix(), cv2.IMREAD_COLOR)
        if img is None:
            continue
        yield img


def letterbox(img: np.ndarray,
              out_size: Tuple[int, int],
              color=(225, 225, 225)) -> np.ndarray:
    """
    שינוי גודל עם שמירת יחס והוספת שוליים (Letterbox).
    :param img: תמונה מקורית
    :param out_size: (height, width) יעד סופי
    :param color: צבע הרקע (B, G, R)
    :return: np.ndarray בגודל out_size
    """
    in_h, in_w = img.shape[:2]
    out_h, out_w = out_size

    r = min(out_w / in_w, out_h / in_h)
    new_w, new_h = int(round(in_w * r)), int(round(in_h * r))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # קנבס
    canvas = np.full((out_h, out_w, 3), color, dtype=np.uint8)

    # מיקום מרכזי
    x1 = (out_w - new_w) // 2
    y1 = (out_h - new_h) // 2
    canvas[y1:y1 + new_h, x1:x1 + new_w] = resized
    return canvas


def load_and_fit(image_path: str,
                 canvas_size=(360, 540),
                 bg_color=(225, 225, 225)) -> np.ndarray:
    """
    טוען תמונה וממקם אותה יפה בקנבס בגודל נתון.
    :param image_path: נתיב לתמונה
    :param canvas_size: (height, width) יעד
    :param bg_color: צבע רקע
    """
    img = load_image(image_path)
    return letterbox(img, out_size=canvas_size, color=bg_color)
