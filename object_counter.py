
import os
import csv
import time

import cv2
import numpy as np
import supervision as sv

from ultralytics import YOLO
from trackers import ByteTrackTracker


# ==========================================================
# UAV VISION - OBJECT COUNTING AND MOVEMENT ANALYTICS
# YOLO11 Nano + 9-Tile Detection + NMS + ByteTrack
# ==========================================================


# ---------------- CONFIGURATION ----------------

VIDEO_PATH = "input/aerial_video.mp4"
MODEL_PATH = "yolo11n.pt"

OUTPUT_VIDEO = "output/uav_counting_video.mp4"
EVENTS_CSV = "results/counting_events.csv"
SUMMARY_CSV = "results/counting_summary.csv"
DEBUG_CSV = "results/crossing_debug.csv"

CONFIDENCE = 0.10
IMAGE_SIZE = 1280

TARGET_CLASSES = [0, 2, 3, 5, 7]

TILE_SIZE_RATIO = 0.40
TILE_OFFSETS = [0.0, 0.30, 0.60]

NMS_THRESHOLD = 0.45

TRACK_ACTIVATION_THRESHOLD = 0.10
MINIMUM_CONSECUTIVE_FRAMES = 1
LOST_TRACK_BUFFER = 30

# Counting line
COUNTING_LINE_Y = 250

# Zero margin: detect crossing directly at Y=250
CROSSING_MARGIN = 0

# Prevent repeated counting of the same tracked object
COUNT_EACH_TRACK_ONCE = True


# ---------------- DIRECTORIES ----------------

os.makedirs("output", exist_ok=True)
os.makedirs("results", exist_ok=True)


# ---------------- LOAD MODEL ----------------

print("\n===== UAV OBJECT COUNTING SYSTEM =====")
print("Loading YOLO11 Nano...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded!")


# ---------------- INITIALIZE TRACKER ----------------

tracker = ByteTrackTracker(
    track_activation_threshold=TRACK_ACTIVATION_THRESHOLD,
    minimum_consecutive_frames=MINIMUM_CONSECUTIVE_FRAMES,
    lost_track_buffer=LOST_TRACK_BUFFER
)


# ---------------- OPEN VIDEO ----------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Cannot open video: {VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    fps = 30.0

if not 0 <= COUNTING_LINE_Y < height:
    cap.release()
    raise ValueError("Counting line is outside the video frame.")

print("\nVideo information:")
print(f"Resolution: {width} x {height}")
print(f"FPS: {fps}")
print(f"Frames: {total_frames}")
print(f"Counting line Y: {COUNTING_LINE_Y}")
print(f"Crossing margin: {CROSSING_MARGIN}")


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

    return class_names.get(
        int(class_id),
        str(class_id)
    )


# ---------------- TILED DETECTION ----------------

def detect_objects_tiled(frame):

    frame_height, frame_width = frame.shape[:2]

    tile_width = int(frame_width * TILE_SIZE_RATIO)
    tile_height = int(frame_height * TILE_SIZE_RATIO)

    all_boxes = []
    all_confidences = []
    all_class_ids = []

    for y_ratio in TILE_OFFSETS:

        for x_ratio in TILE_OFFSETS:

            x1 = int(frame_width * x_ratio)
            y1 = int(frame_height * y_ratio)

            x2 = min(x1 + tile_width, frame_width)
            y2 = min(y1 + tile_height, frame_height)

            tile = frame[y1:y2, x1:x2]

            if tile.size == 0:
                continue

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

                local_box = box.xyxy[0].cpu().numpy()

                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())

                bx1, by1, bx2, by2 = local_box

                all_boxes.append([
                    bx1 + x1,
                    by1 + y1,
                    bx2 + x1,
                    by2 + y1
                ])

                all_confidences.append(confidence)
                all_class_ids.append(class_id)

    if not all_boxes:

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


# ---------------- NON-MAXIMUM SUPPRESSION ----------------

def apply_nms(boxes, confidences, class_ids):

    if len(boxes) == 0:
        return boxes, confidences, class_ids

    selected_indices = []

    for class_id in np.unique(class_ids):

        class_indices = np.where(class_ids == class_id)[0]

        class_boxes = boxes[class_indices]
        class_confidences = confidences[class_indices]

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

    if not selected_indices:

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


# ---------------- COUNTING STATE ----------------

previous_positions = {}

counted_tracks = set()

counts = {}

events = []

debug_records = []


# ---------------- REGISTER CROSSING ----------------

def register_crossing(
    frame_number,
    timestamp,
    track_id,
    class_id,
    direction,
    confidence,
    previous_y,
    current_y
):

    class_name = get_class_name(class_id)

    key = (class_id, track_id)

    if COUNT_EACH_TRACK_ONCE and key in counted_tracks:
        return

    counted_tracks.add(key)

    if class_name not in counts:

        counts[class_name] = {
            "TOP_TO_BOTTOM": 0,
            "BOTTOM_TO_TOP": 0,
            "TOTAL": 0
        }

    counts[class_name][direction] += 1
    counts[class_name]["TOTAL"] += 1

    event = [
        frame_number,
        round(timestamp, 3),
        track_id,
        class_name,
        direction,
        round(confidence, 3)
    ]

    events.append(event)

    print(
        f"COUNTED: {class_name} | "
        f"ID: {track_id} | "
        f"Direction: {direction} | "
        f"Y: {previous_y:.1f}->{current_y:.1f}"
    )


# ---------------- DRAW COUNTING LINE ----------------

def draw_counting_line(frame):

    cv2.line(
        frame,
        (0, COUNTING_LINE_Y),
        (width, COUNTING_LINE_Y),
        (255, 0, 255),
        4
    )

    cv2.putText(
        frame,
        "COUNTING LINE Y=250",
        (30, max(COUNTING_LINE_Y - 15, 30)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 0, 255),
        2
    )


# ---------------- DRAW TRACKS ----------------

def draw_tracks(frame, tracked):

    if tracked.tracker_id is None:
        return frame

    for index, box in enumerate(tracked.xyxy):

        x1, y1, x2, y2 = map(int, box)

        track_id = int(tracked.tracker_id[index])

        if track_id < 0:
            continue

        class_id = int(tracked.class_id[index])

        confidence = (
            float(tracked.confidence[index])
            if tracked.confidence is not None
            else 0.0
        )

        class_name = get_class_name(class_id)

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.circle(
            frame,
            (center_x, center_y),
            5,
            (0, 0, 255),
            -1
        )

        label = (
            f"{class_name} ID:{track_id} "
            f"{confidence:.2f}"
        )

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

    return frame


# ---------------- MAIN PROCESSING ----------------

frame_number = 0
total_detections = 0

start_time = time.time()

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        timestamp = frame_number / fps

        # 1. Detect objects

        boxes, confidences, class_ids = detect_objects_tiled(frame)

        # 2. Remove duplicate detections

        boxes, confidences, class_ids = apply_nms(
            boxes,
            confidences,
            class_ids
        )

        total_detections += len(boxes)

        # 3. Convert to Supervision detections

        detections = sv.Detections(
            xyxy=boxes,
            confidence=confidences,
            class_id=class_ids
        )

        # 4. Update tracker

        tracked = tracker.update(
            detections,
            timestamp=timestamp
        )

        # 5. Process tracked centroids

        if tracked.tracker_id is not None:

            for index, box in enumerate(tracked.xyxy):

                track_id = int(tracked.tracker_id[index])

                if track_id < 0:
                    continue

                class_id = int(tracked.class_id[index])

                confidence = (
                    float(tracked.confidence[index])
                    if tracked.confidence is not None
                    else 0.0
                )

                x1, y1, x2, y2 = box

                center_x = float((x1 + x2) / 2)
                center_y = float((y1 + y2) / 2)

                key = (class_id, track_id)

                if key in previous_positions:

                    previous_x, previous_y = previous_positions[key]

                    crossed_down = (
                        previous_y < COUNTING_LINE_Y - CROSSING_MARGIN
                        and center_y >= COUNTING_LINE_Y + CROSSING_MARGIN
                    )

                    crossed_up = (
                        previous_y > COUNTING_LINE_Y + CROSSING_MARGIN
                        and center_y <= COUNTING_LINE_Y - CROSSING_MARGIN
                    )

                    if crossed_down or crossed_up:

                        direction = (
                            "TOP_TO_BOTTOM"
                            if crossed_down
                            else "BOTTOM_TO_TOP"
                        )

                        debug_records.append([
                            frame_number,
                            track_id,
                            get_class_name(class_id),
                            round(previous_y, 2),
                            round(center_y, 2),
                            direction
                        ])

                        register_crossing(
                            frame_number,
                            timestamp,
                            track_id,
                            class_id,
                            direction,
                            confidence,
                            previous_y,
                            center_y
                        )

                previous_positions[key] = (
                    center_x,
                    center_y
                )

        # 6. Draw tracks

        annotated = draw_tracks(frame.copy(), tracked)

        # 7. Draw counting line

        draw_counting_line(annotated)

        # 8. Display counting dashboard

        cv2.putText(
            annotated,
            "UAV OBJECT COUNTING",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 0),
            2
        )

        display_y = 100

        for class_name in sorted(counts):

            item = counts[class_name]

            text = (
                f"{class_name}: {item['TOTAL']} "
                f"(Down: {item['TOP_TO_BOTTOM']}, "
                f"Up: {item['BOTTOM_TO_TOP']})"
            )

            cv2.putText(
                annotated,
                text,
                (30, display_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2
            )

            display_y += 35

        # 9. Save output video

        writer.write(annotated)

        if frame_number % 10 == 0:

            total_crossings = sum(
                item["TOTAL"] for item in counts.values()
            )

            print(
                f"Processed {frame_number}/{total_frames} "
                f"| Detections: {len(boxes)} "
                f"| Crossings: {total_crossings}"
            )

finally:

    cap.release()
    writer.release()


# ---------------- SAVE EVENTS CSV ----------------

with open(
    EVENTS_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    csv_writer = csv.writer(file)

    csv_writer.writerow([
        "Frame",
        "Timestamp",
        "Track_ID",
        "Object",
        "Direction",
        "Confidence"
    ])

    csv_writer.writerows(events)


# ---------------- SAVE DEBUG CSV ----------------

with open(
    DEBUG_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    csv_writer = csv.writer(file)

    csv_writer.writerow([
        "Frame",
        "Track_ID",
        "Object",
        "Previous_Y",
        "Current_Y",
        "Direction"
    ])

    csv_writer.writerows(debug_records)


# ---------------- SAVE SUMMARY CSV ----------------

with open(
    SUMMARY_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    csv_writer = csv.writer(file)

    csv_writer.writerow([
        "Object",
        "Top_To_Bottom",
        "Bottom_To_Top",
        "Total"
    ])

    for class_name in sorted(counts):

        item = counts[class_name]

        csv_writer.writerow([
            class_name,
            item["TOP_TO_BOTTOM"],
            item["BOTTOM_TO_TOP"],
            item["TOTAL"]
        ])


# ---------------- FINAL REPORT ----------------

processing_time = time.time() - start_time

processing_fps = (
    frame_number / processing_time
    if processing_time > 0
    else 0
)

total_crossings = sum(
    item["TOTAL"] for item in counts.values()
)

print("\n===== COUNTING COMPLETED =====")

print(f"Frames processed: {frame_number}")
print(f"Total detections: {total_detections}")
print(f"Total crossing events: {total_crossings}")

print("\nObject counting summary:")

for class_name in sorted(counts):

    item = counts[class_name]

    print(
        f"{class_name}: {item['TOTAL']} "
        f"| Down: {item['TOP_TO_BOTTOM']} "
        f"| Up: {item['BOTTOM_TO_TOP']}"
    )

print(f"\nProcessing time: {processing_time:.2f} seconds")
print(f"Processing FPS: {processing_fps:.2f}")

print(f"\nOutput video: {OUTPUT_VIDEO}")
print(f"Events CSV: {EVENTS_CSV}")
print(f"Summary CSV: {SUMMARY_CSV}")
print(f"Debug CSV: {DEBUG_CSV}")

print("\nUAV object counting system completed!")
