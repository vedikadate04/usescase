from ultralytics import YOLO
import cv2
import os
from datetime import datetime
import shutil
from config.config import MODEL_PATH, CONFIDENCE, CAMERA_SOURCE, OUTPUT_FOLDER


class PositionerDetector:

    def __init__(self):

        if os.path.exists(OUTPUT_FOLDER):
            shutil.rmtree(OUTPUT_FOLDER)

        os.makedirs(OUTPUT_FOLDER, exist_ok=True)

        self.model = YOLO(MODEL_PATH)
        self.confidence = CONFIDENCE
        self.camera_source = CAMERA_SOURCE
        self.output_folder = OUTPUT_FOLDER

        self.previous_state = "UNKNOWN"

        print("Model Classes:", self.model.names)
        print("System Started...\n")

    def run_realtime(self):

        cap = cv2.VideoCapture(self.camera_source)

        if not cap.isOpened():
            print("Camera not opened")
            return

        ret, frame = cap.read()

        print("Select ROI and press ENTER")
        roi = cv2.selectROI("Select ROI", frame, False)
        cv2.destroyWindow("Select ROI")

        x, y, w, h = roi

        print("Monitoring Started...")
        print("Press q to Quit\n")

        while True:

            ret, frame = cap.read()
            if not ret:
                break

            display_frame = frame.copy()

            # draw roi
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (255,0,0),2)

            cropped = frame[y:y+h, x:x+w]

            results = self.model(cropped, conf=self.confidence)
            boxes = results[0].boxes
            names = self.model.names

            positioner_found = False

            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0])
                    class_name = names[cls_id]

                    if class_name.lower() == "postioner":
                        positioner_found = True
                        break

            if positioner_found:
                current_state = "POSITIONER_OPEN"
                color = (0,255,0)
            else:
                current_state = "POSITIONER_CLOSED"
                color = (0,0,255)

            # Show status
            cv2.putText(display_frame,
                        current_state,
                        (30,60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        color,
                        3)

            # Alert only when state changes
            if current_state != self.previous_state:

                print("STATUS CHANGED:", current_state)

                annotated = results[0].plot()
                frame[y:y+h, x:x+w] = annotated

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{current_state}_{timestamp}.jpg"
                path = os.path.join(self.output_folder, filename)

                cv2.imwrite(path, frame)

                print("Image Saved:", path)

                self.previous_state = current_state

            cv2.imshow("Dock Monitoring", display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    detector = PositionerDetector()
    detector.run_realtime()