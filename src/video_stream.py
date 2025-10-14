"""
Load images from disk (instead of a camera).
Includes functions:
- load_image: load a single image
- load_images_from_folder: load all images in a folder
- letterbox: resize with aspect ratio preservation (solid background)
- load_and_fit: shortcut – load + fit to canvas

Example usage:
    from video_stream import load_and_fit
    frame = load_and_fit("data/test1.jpg", canvas_size=(360, 540))
"""


def load_image(path: str) -> np.ndarray:
    """
    Loads a single image from disk (BGR).
    :param path: Path to image file
    :return: np.ndarray (HxWx3)
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found at path: {p.as_posix()}")
    img = cv2.imread(p.as_posix(), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to load image: {p.as_posix()}")
    return img


def load_images_from_folder(folder: str, patterns=("*.jpg", "*.png")) -> Generator[np.ndarray, None, None]:
    """
    Generator that yields images one by one from a folder.
    :param folder: Folder path
    :param patterns: File name patterns (extensions)
    """
    root = Path(folder)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Folder does not exist: {root.as_posix()}")

    paths = []
    for pat in patterns:
        paths.extend(root.glob(pat))
    paths = sorted(paths)

    if not paths:
        raise FileNotFoundError(f"No images found in folder: {root.as_posix()}")

    for p in paths:
        img = cv2.imread(p.as_posix(), cv2.IMREAD_COLOR)
        if img is None:
            continue
        yield img


def letterbox(img: np.ndarray,
              out_size: Tuple[int, int],
              color=(225, 225, 225)) -> np.ndarray:
    """
    Resize while preserving aspect ratio and add borders (Letterbox).
    :param img: Original image
    :param out_size: (height, width) target size
    :param color: Background color (B, G, R)
    :return: np.ndarray of size out_size
    """
    in_h, in_w = img.shape[:2]
    out_h, out_w = out_size

    r = min(out_w / in_w, out_h / in_h)
    new_w, new_h = int(round(in_w * r)), int(round(in_h * r))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Canvas
    canvas = np.full((out_h, out_w, 3), color, dtype=np.uint8)

    # Center position
    x1 = (out_w - new_w) // 2
    y1 = (out_h - new_h) // 2
    canvas[y1:y1 + new_h, x1:x1 + new_w] = resized
    return canvas


def load_and_fit(image_path: str,
                 canvas_size=(360, 540),
                 bg_color=(225, 225, 225)) -> np.ndarray:
    """
    Loads an image and places it nicely on a given canvas size.
    :param image_path: Path to image
    :param canvas_size: (height, width) target
    :param bg_color: Background color
    """
    img = load_image(image_path)
    return letterbox(img, out_size=canvas_size, color=bg_color)
