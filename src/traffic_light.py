from dataclasses import dataclass
import time
from typing import Dict
import cv2
import numpy as np


@dataclass
class TrafficLightConfig:
    red: float = 6.0
    red_yellow: float = 1.5
    green: float = 6.0
    yellow: float = 2.0


class TrafficLightFSM:
    def __init__(self, cfg: TrafficLightConfig | None = None):
        self.cfg = cfg or TrafficLightConfig()
        self.state = "RED"
        self.last_switch = time.time()
        self.durations: Dict[str, float] = {
            "RED": self.cfg.red,
            "RED_YELLOW": self.cfg.red_yellow,
            "GREEN": self.cfg.green,
            "YELLOW": self.cfg.yellow,
        }

    def reset(self, state: str = "RED"):
        self.state = state
        self.last_switch = time.time()

    def can_go_from_red(self, block_reason: bool) -> bool:
        return not block_reason

    def _elapsed(self) -> float:
        return time.time() - self.last_switch

    def update(self, block_reason: bool = False) -> str:
        elapsed = self._elapsed()

        if self.state == "RED":
            if elapsed >= self.durations["RED"] and self.can_go_from_red(block_reason):
                self.state = "RED_YELLOW"
                self.last_switch = time.time()

        elif self.state == "RED_YELLOW":
            if elapsed >= self.durations["RED_YELLOW"]:
                self.state = "GREEN"
                self.last_switch = time.time()

        elif self.state == "GREEN":
            if elapsed >= self.durations["GREEN"]:
                self.state = "YELLOW"
                self.last_switch = time.time()

        elif self.state == "YELLOW":
            if elapsed >= self.durations["YELLOW"]:
                self.state = "RED"
                self.last_switch = time.time()

        return self.state


def draw_traffic_light(frame: np.ndarray,
                       state: str,
                       center: tuple[int, int] | None = None,
                       radius: int = 28,
                       gap: int = 80) -> None:
    """
    Traffic light with normal spacing between bulbs.
    :param frame: np.ndarray of OpenCV
    :param state: "RED" | "RED_YELLOW" | "GREEN" | "YELLOW"
    :param center: Panel center (x, y). If None – center of the frame.
    :param radius: Bulb radius
    :param gap: Vertical distance between bulbs
    """
    H, W = frame.shape[:2]
    if center is None:
        cx, cy = W // 2, H // 2
    else:
        cx, cy = center

    # Colors
    off = (55, 55, 55)
    red = (0, 0, 255)
    yellow = (0, 215, 255)
    green = (0, 230, 0)

    # The yellow bulb is exactly at the center
    cy_y = cy
    cy_r = cy_y - gap
    cy_g = cy_y + gap
    cx_l = cx

    # Panel
    pad = 30
    panel_w = radius * 2 + pad
    panel_h = (radius * 2) * 3 + gap * 2 + pad
    x1 = cx - panel_w // 2
    y1 = cy_r - radius - pad // 2
    x2 = cx + panel_w // 2
    y2 = cy_g + radius + pad // 2

    overlay = frame.copy()

    # Panel body
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (40, 40, 40), -1)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (90, 90, 90), 2, cv2.LINE_AA)

    def draw_light(color_on, pos, is_on):
        color = color_on if is_on else off
        cv2.circle(overlay, pos, radius, color, -1, lineType=cv2.LINE_AA)
        if is_on:
            glow = frame.copy()
            cv2.circle(glow, pos, int(radius * 1.8), color, -1, lineType=cv2.LINE_AA)
            glow = cv2.GaussianBlur(glow, (41, 41), 25)
            cv2.addWeighted(glow, 0.4, overlay, 0.6, 0, overlay)

    draw_light(red, (cx_l, cy_r), state in ("RED", "RED_YELLOW"))
    draw_light(yellow, (cx_l, cy_y), state in ("YELLOW", "RED_YELLOW"))
    draw_light(green, (cx_l, cy_g), state == "GREEN")

    cv2.addWeighted(overlay, 1.0, frame, 0.0, 0, frame)
