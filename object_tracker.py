
import os
import csv
import time

import cv2
import numpy as np
import supervision as sv

from ultralytics import YOLO
from trackers import ByteTrackTracker


# ============================================================
# UAV VISION - TILED OBJECT DETECTION AND TRACKING
# YOLO11 Nano + 9-Tile Inference + NMS + ByteTrack
# ============================================================

# ---------------- CONFIGURATION ----------------

VIDEO_PATH = "input/aerial_video.mp4"
MODEL_PATH = "yolo11n.pt"

OUTPUT_VIDEO = "output/tracked_video_v2.mp4"
OUTPUT_CSV = "results/tracking_report_v2.csv"

CONFIDENCE = 0.10
IMAGE_SIZE = 1280

# COCO classes:
# 0 = person, 2 = car, 3 = motorcycle,
# 5 = bus, 7 = truck
TARGET_CLASSES = [0, 2, 3, 5, 7]

TILE_SIZE_RATIO = 0.40
TILE_OFFSETS = [0.0, 0.30, 0.60]

NMS_THRESHOLD = 0.45

# ByteTrack configuration
TRACK_ACTIVATION_THRESHOLD = 0.10
MINIMUM_CONSECUTIVE_FRAMES = 1
LOST_TRACK_BUFFER = 30


# ---------------- CREATE DIRECTORIES ----------------

os.makedirs("output", exist_ok=True)
os.makedirs("results", exist_ok=True)


# ---------------- LOAD MODEL ----------------

print("\n===== UAV VISION TRACKING SYSTEM =====")
print("Loading YOLO11 Nano model...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded successfully!")


# ---------------- INITIALIZE TRACKER ----------------

tracker = ByteTrackTracker(
    track_activation_threshold=TRACK_ACTIVATION_THRESHOLD,
    minimum_consecutive_frames=MINIMUM_CONSECUTIVE_FRAMES,
    lost_track_buffer=LOST_TRACK_BUFFER,
)


# ---------------- OPEN VIDEO ----------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    fps = 30.0

print("\nVideo loaded successfully!")
print(f"Resolution: {width} x {height}")
print(f"FPS: {fps}")
print(f"Total frames: {total_frames}")
print("Detection method: 3 x 3 overlapping tiles")


# ---------------- VIDEO WRITER ----------------

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")


# ---------------- CLASS NAMES ----------------

class_names = model.names


def get_class_name(class_id):
    """Return readable class name."""
    return class_names.get(
        int(class_id),
        str(class_id)
    )


# ---------------- TILED DETECTION ----------------

def detect_objects_tiled(frame):
    """
    Divide the original frame into 9 overlapping tiles.
    Run YOLO inference on each tile.
    Convert tile coordinates into full-frame coordinates.
    """

    frame_height, frame_width = frame.shape[:2]

    tile_width = int(frame_width * TILE_SIZE_RATIO)
    tile_height = int(frame_height * TILE_SIZE_RATIO)

    all_boxes = []
    all_confidences = []
    all_class_ids = []

    tile_number = 0

    for y_ratio in TILE_OFFSETS:

        for x_ratio in TILE_OFFSETS:

            x1 = int(frame_width * x_ratio)
            y1 = int(frame_height * y_ratio)

            x2 = min(x1 + tile_width, frame_width)
            y2 = min(y1 + tile_height, frame_height)

            tile = frame[y1:y2, x1:x2]

            if tile.size == 0:
                continue

            tile_number += 1

            results = model.predict(
                source=tile,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                classes=TARGET_CLASSES,
                verbose=False
            )

            result = results[0]

            if result.boxes is None:
                continue

            for box in result.boxes:

                local_x1, local_y1, local_x2, local_y2 = (
                    box.xyxy[0].cpu().numpy()
                )

                confidence = float(
                    box.conf[0].cpu().numpy()
                )

                class_id = int(
                    box.cls[0].cpu().numpy()
                )

                # Convert tile coordinates to
                # original full-frame coordinates.

                global_x1 = local_x1 + x1
                global_y1 = local_y1 + y1
                global_x2 = local_x2 + x1
                global_y2 = local_y2 + y1

                all_boxes.append([
                    global_x1,
                    global_y1,
                    global_x2,
                    global_y2
                ])

                all_confidences.append(confidence)
                all_class_ids.append(class_id)

    # Return empty arrays when nothing is detected.

    if len(all_boxes) == 0:

        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int32)
        )

    return (
        np.array(all_boxes, dtype=np.float32),
        np.array(all_confidences, dtype=np.float32),
        np.array(all_class_ids, dtype=np.int32)
    )


# ---------------- CLASS-WISE NMS ----------------

def apply_nms(boxes, confidences, class_ids):
    """
    Apply Non-Maximum Suppression separately
    for each object class.
    """

    if len(boxes) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int32)
        )

    selected_indices = []

    for class_id in np.unique(class_ids):

        class_indices = np.where(
            class_ids == class_id
        )[0]

        class_boxes = boxes[class_indices]
        class_confidences = confidences[class_indices]

        # OpenCV NMSBoxes expects:
        # [x, y, width, height]

        xywh_boxes = []

        for box in class_boxes:

            x1, y1, x2, y2 = box

            xywh_boxes.append([
                float(x1),
                float(y1),
                float(x2 - x1),
                float(y2 - y1)
            ])

        indices = cv2.dnn.NMSBoxes(
            xywh_boxes,
            class_confidences.tolist(),
            CONFIDENCE,
            NMS_THRESHOLD
        )

        if len(indices) > 0:

            indices = np.array(indices).reshape(-1)

            selected_indices.extend(
                class_indices[indices].tolist()
            )

    if len(selected_indices) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int32)
        )

    selected_indices = np.array(
        selected_indices,
        dtype=np.int32
    )

    return (
        boxes[selected_indices],
        confidences[selected_indices],
        class_ids[selected_indices]
    )


# ---------------- DRAW TRACKED OBJECTS ----------------

def draw_tracks(frame, tracked_detections):

    boxes = tracked_detections.xyxy
    confidences = tracked_detections.confidence
    class_ids = tracked_detections.class_id
    tracker_ids = tracked_detections.tracker_id

    if tracker_ids is None:
        tracker_ids = np.full(
            len(boxes),
            -1,
            dtype=int
        )

    for index, box in enumerate(boxes):

        x1, y1, x2, y2 = map(int, box)

        confidence = (
            float(confidences[index])
            if confidences is not None
            else 0.0
        )

        class_id = (
            int(class_ids[index])
            if class_ids is not None
            else -1
        )

        track_id = int(tracker_ids[index])

        class_name = get_class_name(class_id)

        label = (
            f"{class_name} | ID: {track_id} "
            f"| {confidence:.2f}"
        )

        # Draw bounding box.

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Draw label background.

        text_y = max(y1 - 10, 25)

        cv2.putText(
            frame,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

    return frame


# ---------------- CSV REPORT ----------------

csv_file = open(
    OUTPUT_CSV,
    mode="w",
    newline="",
    encoding="utf-8"
)

csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    "Frame",
    "Timestamp",
    "Track_ID",
    "Object",
    "Confidence",
    "X1",
    "Y1",
    "X2",
    "Y2"
])


# ---------------- MAIN PROCESSING LOOP ----------------

frame_number = 0
unique_track_ids = set()
total_detections = 0

start_time = time.time()

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        timestamp = frame_number / fps

        # 1. Detect objects using 9 tiles.

        boxes, confidences, class_ids = (
            detect_objects_tiled(frame)
        )

        # 2. Remove duplicate detections.

        boxes, confidences, class_ids = apply_nms(
            boxes,
            confidences,
            class_ids
        )

        total_detections += len(boxes)

        # 3. Convert detections into Supervision format.

        detections = sv.Detections(
            xyxy=boxes,
            confidence=confidences,
            class_id=class_ids
        )

        # 4. Update ByteTrack.

        tracked = tracker.update(
            detections,
            timestamp=timestamp
        )

        # 5. Draw bounding boxes and tracking IDs.

        annotated_frame = draw_tracks(
            frame.copy(),
            tracked
        )

        # 6. Save tracking information.

        if tracked.tracker_id is not None:

            for index, track_id in enumerate(
                tracked.tracker_id
            ):

                track_id = int(track_id)

                # -1 means the tracker has not yet
                # confirmed an identity.

                if track_id < 0:
                    continue

                unique_track_ids.add(track_id)

                x1, y1, x2, y2 = (
                    tracked.xyxy[index]
                )

                confidence = (
                    float(tracked.confidence[index])
                    if tracked.confidence is not None
                    else 0.0
                )

                class_id = (
                    int(tracked.class_id[index])
                    if tracked.class_id is not None
                    else -1
                )

                csv_writer.writerow([
                    frame_number,
                    round(timestamp, 3),
                    track_id,
                    get_class_name(class_id),
                    round(confidence, 3),
                    round(float(x1), 2),
                    round(float(y1), 2),
                    round(float(x2), 2),
                    round(float(y2), 2)
                ])

        # 7. Add system information to video.

        cv2.putText(
            annotated_frame,
            f"UAV VISION | Frame: {frame_number}",
            (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Tracked IDs: {len(unique_track_ids)}",
            (30, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # 8. Save annotated frame.

        writer.write(annotated_frame)

        if frame_number % 10 == 0:

            print(
                f"Processed {frame_number}/{total_frames} "
                f"| Detections: {len(boxes)} "
                f"| Active tracks: {len(tracked)} "
                f"| Unique IDs: {len(unique_track_ids)}"
            )

finally:

    cap.release()
    writer.release()
    csv_file.close()


# ---------------- FINAL SUMMARY ----------------

end_time = time.time()

processing_time = end_time - start_time

processing_fps = (
    frame_number / processing_time
    if processing_time > 0
    else 0
)

print("\n===== TRACKING COMPLETED =====")

print(f"Frames processed: {frame_number}")
print(f"Total detections: {total_detections}")
print(f"Unique tracked IDs: {len(unique_track_ids)}")

print(f"Processing time: {processing_time:.2f} seconds")
print(f"Processing FPS: {processing_fps:.2f}")

print(f"\nOutput video: {OUTPUT_VIDEO}")
print(f"CSV report: {OUTPUT_CSV}")

print("\nUAV Vision tracking pipeline completed!")
