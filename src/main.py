# src/main.py
import cv2
import numpy as np
from traffic_light import TrafficLightFSM, draw_traffic_light

WINDOW_NAME = "Traffic Light Demo"

def main():
    fsm = TrafficLightFSM()

    while True:
        # רקע אפור פשוט (בלי תמונה)
        frame = np.full((360, 540, 3), 225, dtype=np.uint8)

        # עדכון מצב הרמזור (כאן אין חסימה)
        state = fsm.update(block_reason=False)

        # ציור הרמזור במרכז הפריים
        draw_traffic_light(frame, state)

        cv2.imshow(WINDOW_NAME, frame)

        # יציאה: ESC או 'q' או סגירת החלון (X)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord('q'):
            break
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
