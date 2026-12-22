# 🚁 UAV Vision – Drone-Based Object Detection and Monitoring

An AI-powered aerial video analysis system for detecting, tracking, and counting objects in drone footage using **Python, OpenCV, YOLO11 Nano, and ByteTrack**.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![YOLO](https://img.shields.io/badge/YOLO11-Nano-green)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-red)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.txt)

## 📌 Project Overview

UAV Vision is a computer vision prototype designed to analyze aerial video footage and monitor objects across video frames.

The system combines overlapping tiled inference to improve the detection of small objects, YOLO11 Nano for object detection, ByteTrack for object identity tracking, and virtual line-crossing logic for directional counting.

An interactive Streamlit dashboard presents tracking paths, counting results, video analytics, and system information.

## ✨ Key Features

- Aerial video loading and frame preprocessing.
- YOLO11 Nano object detection.
- Overlapping tiled inference for small-object detection.
- Non-Maximum Suppression (NMS) for duplicate removal.
- ByteTrack-based multi-object tracking.
- Persistent object tracking IDs.
- Virtual line-crossing detection.
- Directional object counting.
- Annotated video generation.
- CSV-based detection, tracking, and counting reports.
- Interactive Streamlit dashboard with tracking visualization and analytics.

## 🏗️ System Architecture

```text
          AERIAL VIDEO INPUT
                  |
                  v
          VIDEO PREPROCESSING
                  |
                  v
        OVERLAPPING TILED INFERENCE
                  |
                  v
          YOLO11 NANO DETECTION
                  |
                  v
       NON-MAXIMUM SUPPRESSION
                  |
                  v
          BYTETRACK TRACKING
                  |
                  v
        VIRTUAL LINE-CROSSING
                  |
                  v
         DIRECTIONAL COUNTING
                  |
          +-------+-------+
          |               |
          v               v
      CSV REPORTS    ANNOTATED VIDEO
          |               |
          +-------+-------+
                  |
                  v
        STREAMLIT DASHBOARD
```

## 🧰 Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Object Detection | YOLO11 Nano |
| Object Tracking | ByteTrack |
| Computer Vision | OpenCV |
| Numerical Processing | NumPy |
| Data Analysis | Pandas |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Reporting | CSV |

## 📊 Project Results

Tested on a recorded aerial video.

| Parameter | Result |
|---|---:|
| Video Resolution | 3840 × 2160 |
| Input Frame Rate | 30 FPS |
| Total Frames | 300 |
| Video Duration | 10 seconds |
| Total Tiled Detections | 6,452 |
| Tracking Records | 804 |
| Unique Class-ID Pairs | 13 |
| Counting Events | 4 |
| Top-to-Bottom Crossings | 3 |
| Bottom-to-Top Crossings | 1 |
| Measured Processing Speed | Approximately 0.29 FPS |

### Directional Counting Results

| Object | Top to Bottom | Bottom to Top | Total |
|---|---:|---:|---:|
| Person | 3 | 1 | 4 |

*These are prototype results from the tested video. They have not been independently validated against ground-truth annotations.*

## 🖥️ Dashboard Preview

The Streamlit dashboard provides an interactive interface for exploring object tracking and mission analytics.

### Mission Dashboard

![UAV Vision Dashboard](docs/screenshots/dashboard.png)

### Counting Output

![UAV Vision Counting Output](docs/screenshots/counting_output.png)

*Add both screenshots to `docs/screenshots/` using the filenames shown above.*

## 📂 Project Structure

```text
UAV-Vision-Monitoring/
│
├── input/
│   └── aerial_video.mp4
│
├── output/
│   ├── detected_video.mp4
│   ├── tracked_video_v2.mp4
│   └── uav_counting_video.mp4
│
├── results/
│   ├── detection_report.csv
│   ├── tracking_report_v2.csv
│   ├── counting_events.csv
│   └── counting_summary.csv
│
├── docs/
│   └── screenshots/
│       ├── dashboard.png
│       └── counting_output.png
│
├── video_processor.py
├── object_detector.py
├── object_tracker.py
├── object_counter.py
├── test_tiled_detection.py
├── dashboard.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE.txt
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd UAV-Vision-Monitoring
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```cmd
venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the input video

Place your aerial video at:

```text
input/aerial_video.mp4
```

### 5. Run video preprocessing

```bash
python video_processor.py
```

### 6. Run object detection

```bash
python object_detector.py
```

### 7. Run object tracking

```bash
python object_tracker.py
```

### 8. Run object counting

```bash
python object_counter.py
```

### 9. Launch the dashboard

```bash
python -m streamlit run dashboard.py
```

Open the dashboard:

```text
http://localhost:8501
```

Run the processing modules in the required order to generate the data and video files used by the dashboard.

## ⚠️ Limitations

- The current prototype processes recorded aerial video rather than a live drone camera stream.
- Processing speed was approximately 0.29 FPS in the tested tiled pipeline.
- Small-object detection and tracking may be affected by object size, camera angle, and detection confidence.
- Counting results have not yet been validated against independently annotated ground truth.
- The illustrative mission and aircraft visualizations are not live GPS telemetry.

## 🚀 Future Enhancements

- Optimize inference for edge devices.
- Improve small-object detection and tracking consistency.
- Integrate live UAV camera streams.
- Add GPS and telemetry integration.
- Develop real-time mission monitoring.
- Evaluate detection precision, recall, and counting accuracy using annotated datasets.
- Add automated tracking playback and mission alerts.

## 👨‍💻 Author

Sreeharsha Medipally

B.Tech – Computer Science and Engineering (Data Science)

Technical Interests: Computer Vision, Artificial Intelligence, Python, Full-Stack Development, and UAV Monitoring Systems.

---

*Developed as an aerial computer vision and AI prototype for object detection, tracking, and monitoring.*
