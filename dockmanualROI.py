import cv2
import numpy as np
from config.config import *

drawing = False
ix, iy = -1, -1
roi_box = None


def draw_roi(event, x, y, flags, param):
    global ix, iy, drawing, roi_box

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            frame_copy = param.copy()
            cv2.rectangle(frame_copy, (ix, iy), (x, y), (255, 0, 0), 2)
            cv2.imshow("Select ROI", frame_copy)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        roi_box = (ix, iy, x - ix, y - iy)


class RedDockDetector:

    def __init__(self):

        self.cap = cv2.VideoCapture(CAMERA_SOURCE)

        if not self.cap.isOpened():
            raise RuntimeError("Camera not opened")

        ret, frame = self.cap.read()

        cv2.namedWindow("Select ROI")
        cv2.setMouseCallback("Select ROI", draw_roi, frame)

        print("🖱️ Drag mouse to select ROI and press ENTER")

        while True:
            temp = frame.copy()

            if roi_box:
                x, y, w, h = roi_box
                cv2.rectangle(temp, (x, y), (x + w, y + h), (255, 0, 0), 2)

            cv2.imshow("Select ROI", temp)

            key = cv2.waitKey(1) & 0xFF

            if key == 13 and roi_box:   # ENTER key
                break

        cv2.destroyWindow("Select ROI")

        self.roi = roi_box
        self.state = "UNKNOWN"
        self.prev_state = "UNKNOWN"

        print("✅ Dock Monitoring Started")
        print("Press q to exit")

    # --------------------------------------------------

    def detect_red_region(self, roi):

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        lower_red1 = np.array([0, 80, MIN_V])
        upper_red1 = np.array([10, 255, 255])

        lower_red2 = np.array([170, 80, MIN_V])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

        mask = mask1 | mask2

        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:

            area = cv2.contourArea(cnt)

            if area < RED_MIN_AREA:
                continue

            return True, cnt

        return False, None

    # --------------------------------------------------

    def run(self):

        while True:

            ret, frame = self.cap.read()

            if not ret:
                break

            x, y, w, h = self.roi
            roi = frame[y:y+h, x:x+w]

            detected, cnt = self.detect_red_region(roi)

            if detected:
                self.state = "DOCK CLOSED"
                color = (0,0,255)
            else:
                self.state = "DOCK OPEN"
                color = (0,255,0)

            if self.state != self.prev_state:

                if self.state == "DOCK CLOSED":
                    print("🚨 ALERT: Dock is CLOSED")

                elif self.state == "DOCK OPEN":
                    print("✅ INFO: Dock is OPEN")

                self.prev_state = self.state

            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)

            if cnt is not None:
                cv2.drawContours(roi,[cnt],-1,(0,255,0),2)

            cv2.putText(frame,
                        self.state,
                        (40,60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        color,
                        3)

            cv2.imshow("Dock Monitor",frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    RedDockDetector().run()
    