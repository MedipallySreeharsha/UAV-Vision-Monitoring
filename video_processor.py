
import cv2
import os

VIDEO_PATH = "input/aerial_video.mp4"

def process_video():

    if not os.path.exists(VIDEO_PATH):
        print("ERROR: Drone video not found!")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("ERROR: Unable to open video!")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = total_frames / fps if fps > 0 else 0

    print("\n===== UAV VISION SYSTEM =====")
    print("Drone video loaded successfully!")
    print("Resolution:", width, "x", height)
    print("FPS:", fps)
    print("Total frames:", total_frames)
    print("Duration:", round(duration, 2), "seconds")

    frame_count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        if frame_count % 100 == 0:
            print("Processed frames:", frame_count)

    cap.release()

    print("\nVideo processing completed!")
    print("Total processed frames:", frame_count)


if __name__ == "__main__":
    process_video()
