from ultralytics import YOLO
import cv2
import os
from datetime import datetime
import shutil
from config.config import MODEL_PATH, CONFIDENCE, CAMERA_SOURCE, OUTPUT_FOLDER


class PositionerDetector:

    def __init__(self):
        """Initialize model"""

        # Clear old output folder
        if os.path.exists(OUTPUT_FOLDER):
            shutil.rmtree(OUTPUT_FOLDER)

        os.makedirs(OUTPUT_FOLDER, exist_ok=True)

        self.model = YOLO(MODEL_PATH)
        self.confidence = CONFIDENCE
        self.camera_source = CAMERA_SOURCE
        self.output_folder = OUTPUT_FOLDER

        print("Model Classes:", self.model.names)
        print("Saving images to:", self.output_folder)
        print("System started...\n")

    def run_realtime(self):

        cap = cv2.VideoCapture(self.camera_source)

        if not cap.isOpened():
            print(f"Error: Could not open camera source {self.camera_source}")
            return

        # Read first frame for ROI
        ret, frame = cap.read()
        if not ret:
            print("Failed to read initial frame.")
            return

        # ROI Selection
        print("Select ROI and press ENTER or SPACE")
        roi = cv2.selectROI("Select ROI", frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select ROI")

        x, y, w, h = roi
        if w == 0 or h == 0:
            print("ROI not selected. Exiting.")
            return

        print(f"ROI Selected: {roi}")
        print("Press 'c' to Capture | 'q' to Quit\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            display_frame = frame.copy()

            # Draw ROI
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(display_frame,
                        "Press 'c' to Capture | 'q' to Quit",
                        (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2)

            cv2.imshow("Live Camera", display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('c'):
                print("Captured frame. Detecting...")

                cropped_frame = frame[y:y + h, x:x + w]

                results = self.model(cropped_frame, conf=self.confidence)
                boxes = results[0].boxes
                names = self.model.names

                best_box = None
                best_conf = 0.0

                # Select highest confidence box
                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        conf = float(box.conf[0])
                        if conf > best_conf:
                            best_conf = conf
                            best_box = box

                annotated_crop = cropped_frame.copy()
                positioner_found = False

                # Draw ONLY best box
                if best_box is not None:
                    cls_id = int(best_box.cls[0])
                    class_name = names[cls_id]

                    if class_name.lower() == "postioner":  # exact class name
                        positioner_found = True

                        x1, y1, x2, y2 = map(int, best_box.xyxy[0])
                        label = f"{class_name} {best_conf:.2f}"

                        cv2.rectangle(annotated_crop, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(annotated_crop, label,
                                    (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8,
                                    (0, 255, 0),
                                    2)

                # Status
                if positioner_found:
                    status_text = "POSITIONER_IS_OPENED"
                    color = (0, 255, 0)
                    print("✅ POSITIONER IS PRESENT")
                else:
                    status_text = "POSITIONER_IS_CLOSED"
                    color = (0, 0, 255)
                    print("❌ POSITIONER NOT PRESENT")

                # Put annotated ROI back
                result_frame = frame.copy()
                result_frame[y:y + h, x:x + w] = annotated_crop

                cv2.putText(result_frame,
                            status_text,
                            (30, 80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            color,
                            3)

                # Save image
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{status_text}_{timestamp}.jpg"
                output_path = os.path.join(self.output_folder, filename)

                cv2.imwrite(output_path, result_frame)
                print(f"Saved: {output_path}")

                cv2.imshow("Detection Result", result_frame)
                cv2.waitKey(2000)

            elif key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    detector = PositionerDetector()
    detector.run_realtime()