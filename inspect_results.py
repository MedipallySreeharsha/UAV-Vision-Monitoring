
import cv2

# Extract a frame from the original video
source = cv2.VideoCapture("input/aerial_video.mp4")
source.set(cv2.CAP_PROP_POS_FRAMES, 150)

ret, frame = source.read()

if ret:
    cv2.imwrite("results/source_frame.jpg", frame)
    print("Original frame saved!")

source.release()

# Extract the corresponding detected frame
detected = cv2.VideoCapture("output/detected_video.mp4")
detected.set(cv2.CAP_PROP_POS_FRAMES, 150)

ret, frame = detected.read()

if ret:
    cv2.imwrite("results/detected_frame.jpg", frame)
    print("Detected frame saved!")

detected.release()
