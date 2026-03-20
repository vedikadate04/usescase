from ultralytics import YOLO
import cv2
import os
from config.config import MODEL_PATH, IMAGE_FOLDER, OUTPUT_FOLDER, CONFIDENCE


class PositionerDetector:

    def __init__(self):
        """Initialize model and folders"""
        self.model = YOLO(MODEL_PATH)
        self.image_folder = IMAGE_FOLDER
        self.output_folder = OUTPUT_FOLDER
        self.confidence = CONFIDENCE

        os.makedirs(self.output_folder, exist_ok=True)

        print("Model Classes:", self.model.names)
        print("Processing images...\n")

    def process_images(self):
        """Loop through all images in folder"""
        for filename in os.listdir(self.image_folder):

            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                image_path = os.path.join(self.image_folder, filename)
                self.process_single_image(image_path, filename)

        print("\nAll images processed successfully.")

    def process_single_image(self, image_path, filename):
        """Run detection on a single image"""

        results = self.model(image_path, conf=self.confidence)

        boxes = results[0].boxes
        names = self.model.names

        # Default status
        status_text = "POSITIONER IS CLOSED"
        color = (0, 0, 255)

        if boxes is not None and len(boxes) > 0:

            # Get highest confidence detection
            best_box = max(boxes, key=lambda x: float(x.conf[0]))

            cls_id = int(best_box.cls[0])
            confidence = float(best_box.conf[0])
            class_name = names[cls_id]

            print(f"{filename} -> Detected: {class_name}, positioner is opened | Conf: {confidence:.2f}")

            # Your model class name is "postioner"
            if class_name.lower() == "postioner":
                status_text = "POSITIONER IS OPENED"
                color = (0, 255, 0)

        else:
            print(f"{filename} -> No Detection, positioner is closed")

        # Annotated image
        annotated_frame = results[0].plot()

        # Put status text
        cv2.putText(
            annotated_frame,
            status_text,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            3
        )

        # Save output
        output_path = os.path.join(self.output_folder, filename)
        cv2.imwrite(output_path, annotated_frame)


# ================= MAIN =================

if __name__ == "__main__":
    detector = PositionerDetector()
    detector.process_images()