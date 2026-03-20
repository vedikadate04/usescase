from ultralytics import YOLO
import cv2
import os
from datetime import datetime
import shutil
from config.config import MODEL_PATH, CONFIDENCE, CAMERA_SOURCE, OUTPUT_FOLDER


class PositionerDetector:

    def __init__(self):
        """Initialize model"""

        # Clear previous output folder if exists
        if os.path.exists(OUTPUT_FOLDER):
            shutil.rmtree(OUTPUT_FOLDER)

        # Recreate fresh folder
        os.makedirs(OUTPUT_FOLDER, exist_ok=True)

        self.model = YOLO(MODEL_PATH)
        self.confidence = CONFIDENCE
        self.camera_source = CAMERA_SOURCE
        self.output_folder = OUTPUT_FOLDER

        print("Model Classes:", self.model.names)
        print("Saving images to:", self.output_folder)
        print("Old images deleted. Starting system...\n")

    def run_realtime(self):

        cap = cv2.VideoCapture(self.camera_source)

        if not cap.isOpened():
            print(f"Error: Could not open camera source {self.camera_source}")
            return

        # Capture first frame for ROI selection
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab initial frame.")
            return

        # ROI selection
        print("Select ROI and press ENTER or SPACE. Press C to cancel.")
        roi = cv2.selectROI("Select ROI", frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select ROI")

        x, y, w, h = roi

        if w == 0 or h == 0:
            print("No ROI selected. Exiting...")
            return

        print(f"ROI Selected: x={x}, y={y}, w={w}, h={h}")
        print("Press 'c' to capture and detect.")
        print("Press 'q' to quit.\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            display_frame = frame.copy()

            # Draw ROI rectangle
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            cv2.putText(display_frame,
                        "Press 'c' to Capture | 'q' to Quit",
                        (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2)

            cv2.imshow("Live Camera", display_frame)

            key = cv2.waitKey(1) & 0xFF

            # Capture and detect
            if key == ord('c'):

                print("Frame captured. Running detection...")

                cropped_frame = frame[y:y+h, x:x+w]

                results = self.model(cropped_frame, conf=self.confidence)
                boxes = results[0].boxes
                names = self.model.names

                positioner_found = False

                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        class_name = names[cls_id]

                        if class_name.lower() == "postioner":   # keep same as your model class name
                            positioner_found = True
                            break

                if positioner_found:
                    status_text = "POSITIONER_IS_OPENED"
                    color = (0, 255, 0)
                    print("✅ POSITIONER IS PRESENT")
                else:
                    status_text = "POSITIONER_IS_CLOSED"
                    color = (0, 0, 255)
                    print("❌ POSITIONER NOT PRESENT")

                # Annotate cropped result
                annotated_crop = results[0].plot()

                # Put annotated crop back into full frame
                result_frame = frame.copy()
                result_frame[y:y+h, x:x+w] = annotated_crop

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
                print(f"Saved image: {output_path}")

                cv2.imshow("Detection Result", result_frame)
                cv2.waitKey(2000)  # show result for 2 seconds

            elif key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    detector = PositionerDetector()
    detector.run_realtime()