
import cv2
from ultralytics import YOLO
import time

# ==============================
# UAV VISION CONFIGURATION
# ==============================

VIDEO_PATH = "input/aerial_video.mp4"
OUTPUT_PATH = "results/tiled_test.jpg"

CONFIDENCE = 0.10
IMAGE_SIZE = 1280

TARGET_CLASSES = [0, 2, 3, 5, 7]

# COCO classes:
# 0 = Person
# 2 = Car
# 3 = Motorcycle
# 5 = Bus
# 7 = Truck


def main():

    print("\n===== UAV VISION: TILED DETECTION =====")

    # Load YOLO model
    print("Loading YOLO11 Nano model...")
    model = YOLO("yolo11n.pt")

    # Open drone video
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("ERROR: Cannot open drone video.")
        return

    # Read frame 150
    cap.set(cv2.CAP_PROP_POS_FRAMES, 150)

    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("ERROR: Cannot read video frame.")
        return

    height, width = frame.shape[:2]

    print("Original resolution:", width, "x", height)
    print("Detection method: 3 x 3 tiled inference")

    start_time = time.time()

    # ==============================
    # CREATE 9 OVERLAPPING TILES
    # ==============================

    tile_width = int(width * 0.40)
    tile_height = int(height * 0.40)

    x_positions = [
        0,
        int(width * 0.30),
        int(width * 0.60)
    ]

    y_positions = [
        0,
        int(height * 0.30),
        int(height * 0.60)
    ]

    all_boxes = []
    all_scores = []
    all_classes = []

    # ==============================
    # PROCESS EACH TILE
    # ==============================

    for row, y in enumerate(y_positions):

        for col, x in enumerate(x_positions):

            tile_number = row * 3 + col + 1

            x2 = min(x + tile_width, width)
            y2 = min(y + tile_height, height)

            tile = frame[y:y2, x:x2]

            print(f"Processing tile {tile_number}/9")

            results = model.predict(
                source=tile,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                classes=TARGET_CLASSES,
                verbose=False
            )

            result = results[0]

            for box in result.boxes:

                bx1, by1, bx2, by2 = (
                    box.xyxy[0].tolist()
                )

                # Convert tile coordinates
                # into original frame coordinates

                bx1 += x
                bx2 += x
                by1 += y
                by2 += y

                # Clip coordinates to frame
                bx1 = max(0, min(int(bx1), width - 1))
                by1 = max(0, min(int(by1), height - 1))
                bx2 = max(0, min(int(bx2), width - 1))
                by2 = max(0, min(int(by2), height - 1))

                if bx2 <= bx1 or by2 <= by1:
                    continue

                all_boxes.append([
                    bx1, by1, bx2, by2
                ])

                all_scores.append(
                    float(box.conf[0])
                )

                all_classes.append(
                    int(box.cls[0])
                )

    # ==============================
    # REMOVE DUPLICATE DETECTIONS
    # ==============================

    final_indices = []

    # Apply NMS separately for each object class
    for class_id in TARGET_CLASSES:

        class_indices = [
            i for i, c in enumerate(all_classes)
            if c == class_id
        ]

        if not class_indices:
            continue

        # OpenCV NMSBoxes expects x, y, width, height
        nms_boxes = []

        for i in class_indices:

            x1, y1, x2, y2 = all_boxes[i]

            nms_boxes.append([
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ])

        scores = [
            all_scores[i] for i in class_indices
        ]

        kept = cv2.dnn.NMSBoxes(
            nms_boxes,
            scores,
            CONFIDENCE,
            0.45
        )

        if len(kept) > 0:
            for index in kept.flatten():
                final_indices.append(
                    class_indices[int(index)]
                )

    # ==============================
    # DRAW FINAL DETECTIONS
    # ==============================

    counts = {}

    for i in final_indices:

        x1, y1, x2, y2 = all_boxes[i]

        class_id = all_classes[i]
        confidence = all_scores[i]

        label = model.names[class_id]

        counts[label] = counts.get(label, 0) + 1

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            frame,
            f"{label} {confidence:.2f}",
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Save output image
    cv2.imwrite(OUTPUT_PATH, frame)

    elapsed = time.time() - start_time

    # ==============================
    # DISPLAY RESULTS
    # ==============================

    print("\n===== DETECTION RESULTS =====")

    print("Tiles processed: 9")
    print("Raw detections:", len(all_boxes))
    print("Final detections:", len(final_indices))

    print("\nObject counts:")

    for label, count in counts.items():
        print(f"{label}: {count}")

    print("\nProcessing time:", round(elapsed, 2), "seconds")

    print("Output saved:", OUTPUT_PATH)

    print("\nTiled detection completed!")


if __name__ == "__main__":
    main()
