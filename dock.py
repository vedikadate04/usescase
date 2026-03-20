import cv2
import numpy as np
from config.config import *


class RedDockDetector:

    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_SOURCE)

        if not self.cap.isOpened():
            raise RuntimeError("Camera not opened")

        self.roi = (ROI_X, ROI_Y, ROI_W, ROI_H)

        self.closed_count = 0
        self.open_count = 0
        self.state = "UNKNOWN"

        print("✅ RED Dock Detector Started")

    # --------------------------------------------------
    def detect_red_region(self, roi):

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Red ranges
        lower_red1 = np.array([0, 80, MIN_V])
        upper_red1 = np.array([10, 255, 255])

        lower_red2 = np.array([170, 80, MIN_V])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

        mask = mask1 | mask2

        # remove noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:

            area = cv2.contourArea(cnt)

            if area < RED_MIN_AREA:
                continue

            return True, cnt, mask

        return False, None, mask

    # --------------------------------------------------
    def update_state(self, red_detected):

        if red_detected:
            self.closed_count += 1
            self.open_count = 0
        else:
            self.open_count += 1
            self.closed_count = 0

        if self.closed_count >= CLOSED_CONFIRM_FRAMES:
            self.state = "DOCK IS CLOSED"

        elif self.open_count >= OPEN_CONFIRM_FRAMES:
            self.state = "DOCK IS OPEN"

    # --------------------------------------------------
    def run(self):

        while True:

            ret, frame = self.cap.read()
            if not ret:
                break

            x, y, w, h = self.roi
            roi = frame[y:y+h, x:x+w]

            detected, cnt, mask = self.detect_red_region(roi)

            self.update_state(detected)

            # ROI box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            if cnt is not None:
                cv2.drawContours(roi, [cnt], -1, (0, 255, 0), 2)

            color = (0, 0, 255) if self.state == "DOCK IS CLOSED" else (0, 255, 0)

            cv2.putText(frame, self.state,
                        (40, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        color,
                        3)

            cv2.imshow("Dock Monitor", frame)
            cv2.imshow("Red Mask", mask)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    RedDockDetector().run()