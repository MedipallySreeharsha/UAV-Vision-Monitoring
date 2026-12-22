
import cv2
import csv
import os
import time
from ultralytics import YOLO

# Project configuration
VIDEO_PATH = "input/aerial_video.mp4"
OUTPUT_PATH = "output/detected_video.mp4"
REPORT_PATH = "results/detection_report.csv"

# COCO class IDs
# 0 = person, 2 = car, 3 = motorcycle
# 5 = bus, 7 = truck
TARGET_CLASSES = [0, 2, 3, 5, 7]

CONFIDENCE = 0.35
IMAGE_SIZE = 960

def detect_objects():

    print("\n===== UAV VISION: OBJECT DETECTION =====")

    # Load lightweight YOLO model
    print("Loading YOLO11 Nano model...")
    model = YOLO("yolo11n.pt")

    # Open drone video
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("ERROR: Cannot open drone video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Resize video for faster inference
    output_width = 1280
    output_height = 720

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        OUTPUT_PATH,
        fourcc,
        fps,
        (output_width, output_height)
    )

    if not writer.isOpened():
        print("ERROR: Cannot create output video.")
        cap.release()
        return

    frame_number = 0
    total_detections = 0
    start_time = time.time()

    os.makedirs("results", exist_ok=True)

    with open(REPORT_PATH, "w", newline="") as file:

        csv_writer = csv.writer(file)

        csv_writer.writerow([
            "Frame",
            "Timestamp",
            "Object",
            "Confidence",
            "X1",
            "Y1",
            "X2",
            "Y2"
        ])

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            # Resize 4K frame to 720p
            frame = cv2.resize(
                frame,
                (output_width, output_height)
            )

            # Run object detection
            results = model.predict(
                frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                classes=TARGET_CLASSES,
                verbose=False
            )

            result = results[0]

            # Draw bounding boxes
            annotated_frame = result.plot()

            writer.write(annotated_frame)

            # Store detection information
            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                object_name = model.names[class_id]

                timestamp = frame_number / fps if fps > 0 else 0

                csv_writer.writerow([
                    frame_number,
                    round(timestamp, 2),
                    object_name,
                    round(confidence, 3),
                    x1, y1, x2, y2
                ])

                total_detections += 1

            if frame_number % 50 == 0:
                print(
                    f"Processed: {frame_number}/{total_frames}"
                )

    cap.release()
    writer.release()

    elapsed = time.time() - start_time

    processing_fps = (
        frame_number / elapsed if elapsed > 0 else 0
    )

    print("\n===== DETECTION COMPLETED =====")
    print("Frames processed:", frame_number)
    print("Total detections:", total_detections)
    print("Processing time:", round(elapsed, 2), "seconds")
    print("Processing FPS:", round(processing_fps, 2))
    print("Output video:", OUTPUT_PATH)
    print("CSV report:", REPORT_PATH)


if __name__ == "__main__":
    detect_objects()
