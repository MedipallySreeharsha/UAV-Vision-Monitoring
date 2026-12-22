# 🚁 UAV Vision – Drone-Based Object Detection and Monitoring

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)
![YOLO11](https://img.shields.io/badge/YOLO11-Nano-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)
![Project Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview

UAV Vision is a computer vision-based aerial video monitoring system designed to detect, track, and count objects in drone footage.

The system uses YOLO11 Nano with tiled inference to process high-resolution aerial video. ByteTrack is used for object tracking, while virtual line-crossing logic identifies object movement and generates counting reports.

An interactive Streamlit dashboard provides visual access to detection outputs, tracking analytics, and object-counting results.

Project scope: This implementation currently processes recorded aerial video. Live drone streaming and real-time edge deployment are planned future enhancements.

## 🎯 Project Objectives

- Detect objects in high-resolution aerial footage.
- Improve small-object detection using tiled inference.
- Track detected objects across video frames.
- Identify object movement and crossing direction.
- Count objects crossing a virtual monitoring line.
- Generate structured CSV reports.
- Visualize detection and tracking results through an interactive dashboard.

## ✨ Key Features

### 1. Object Detection
- YOLO11 Nano-based object detection.
- OpenCV-based video processing.
- Tiled inference for high-resolution aerial footage.
- Non-Maximum Suppression (NMS) to remove duplicate detections.

### 2. Object Tracking
- ByteTrack-based object tracking.
- Assigns tracking IDs to detected objects.
- Records object positions across video frames.
- Generates tracking analytics and CSV reports.

### 3. Object Counting
- Virtual line-crossing detection.
- Identifies top-to-bottom and bottom-to-top movement.
- Records object class, tracking ID, timestamp, and confidence.
- Generates counting event and summary reports.

### 4. Interactive Dashboard
- Streamlit-based monitoring interface.
- Detection and tracking analytics.
- Object movement visualization.
- Counting summaries.
- Processed video outputs.
- Interactive visualizations using Plotly.

## 🏗️ System Architecture

```text
             UAV Aerial Video
                    |
                    v
             Video Processing
                    |
                    v
              Frame Extraction
                    |
                    v
          Tiled Object Detection
              YOLO11 Nano
                    |
                    v
          Non-Maximum Suppression
                    |
                    v
             Object Tracking
                ByteTrack
                    |
                    v
          Virtual Line Crossing
                    |
                    v
             Object Counting
                    |
             +------+------+
             |             |
             v             v
         CSV Reports   Processed Videos
             |             |
             +------+------+
                    |
                    v
          Streamlit Dashboard
```

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming |
| OpenCV | Video and image processing |
| YOLO11 Nano | Object detection |
| Tiled Inference | High-resolution detection |
| Non-Maximum Suppression | Duplicate detection removal |
| ByteTrack | Object tracking |
| Pandas | Data processing and CSV reports |
| Streamlit | Interactive dashboard |
| Plotly | Data visualization |

## 📊 Project Results

The prototype was tested using a recorded aerial video.

### Input Video Specifications

| Parameter | Value |
|---|---:|
| Resolution | 3840 × 2160 |
| Frame Rate | 30 FPS |
| Total Frames | 300 |
| Duration | 10 seconds |

### Processing Results

| Metric | Result |
|---|---:|
| Total detections | 6,452 |
| Tracking records | 804 |
| Unique class-ID pairs | 13 |
| Counting events | 4 |
| Processing speed | Approximately 0.29 FPS |

### Object Counting Summary

| Object Class | Top to Bottom | Bottom to Top | Total |
|---|---:|---:|---:|
| Person | 3 | 1 | 4 |

### Counting Event Details

| Frame | Timestamp (s) | Track ID | Object | Direction |
|---:|---:|---:|---|---|
| 28 | 0.933 | 5 | Person | Top to Bottom |
| 53 | 1.767 | 1 | Person | Top to Bottom |
| 67 | 2.233 | 3 | Person | Top to Bottom |
| 209 | 6.967 | 11 | Person | Bottom to Top |

Note: These are prototype results from the tested video. Counting accuracy has not yet been validated against a ground-truth dataset. Processing speed is measured on the tested setup and is not real-time performance.

## 🖥️ Dashboard Screenshots

### UAV Vision Monitoring Dashboard

![UAV Vision Dashboard](docs/screenshots/dashboard.png)

### UAV Vision Counting Output

![UAV Vision Counting Output](docs/screenshots/counting_output.png)

## 📁 Project Structure

```text
UAV-Vision-Monitoring/
│
├── docs/
│   └── screenshots/
│       ├── dashboard.png
│       └── counting_output.png
│
├── results/
│   ├── detection_report.csv
│   ├── tracking_report_v2.csv
│   ├── counting_events.csv
│   ├── counting_summary.csv
│   └── crossing_debug.csv
│
├── analyze_crossings.py
├── config.py
├── counter.py
├── dashboard.py
├── inspect_crossings.py
├── inspect_results.py
├── main.py
├── object_counter.py
├── object_detector.py
├── object_tracker.py
├── test_tiled_detection.py
├── video_processor.py
│
├── requirements.txt
├── README.md
├── LICENSE.txt
└── .gitignore
```

### Folder and File Description

| File / Folder | Description |
|---|---|
| `docs/screenshots/` | Stores dashboard and counting screenshots |
| `results/` | Stores generated detection, tracking, and counting reports |
| `analyze_crossings.py` | Analyzes object crossing events |
| `config.py` | Contains project configuration settings |
| `counter.py` | Counting-related processing |
| `dashboard.py` | Streamlit monitoring dashboard |
| `inspect_crossings.py` | Inspects object crossing results |
| `inspect_results.py` | Examines generated reports |
| `main.py` | Main project execution script |
| `object_counter.py` | Object counting implementation |
| `object_detector.py` | Object detection implementation |
| `object_tracker.py` | Object tracking implementation |
| `test_tiled_detection.py` | Tests tiled object detection |
| `video_processor.py` | Video processing functionality |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |
| `LICENSE.txt` | Project license |
| `.gitignore` | Files excluded from Git tracking |


## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/MedipallySreeharsha/UAV-Vision-Monitoring.git
cd UAV-Vision-Monitoring
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

For Windows CMD:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Dashboard

```bash
python -m streamlit run dashboard.py
```

Open the dashboard:

```text
http://localhost:8501
```

Important: Ensure the required input video, model weights, dependencies, and generated result files are available. Run the processing modules in their required order before opening dashboard sections that depend on generated outputs.

## ⚠️ Current Limitations

- Currently processes recorded video rather than a live drone stream.
- Processing speed is approximately 0.29 FPS on the tested setup.
- Counting results require validation against annotated ground-truth data.
- Tracking coordinates represent video-frame positions, not GPS coordinates.
- Real-time edge-device deployment has not yet been implemented.

## 🚀 Future Enhancements

- Integrate live drone camera streams.
- Enable real-time processing on edge devices.
- Improve small-object detection accuracy.
- Integrate GPS-based object localization.
- Optimize multi-object tracking performance.
- Implement automated alert notifications.
- Evaluate performance using annotated aerial datasets.
- Improve inference speed for real-time deployment.

## 👨‍💻 Author

Sreeharsha Medipally

B.Tech – Computer Science and Engineering (Data Science)

- GitHub: [MedipallySreeharsha](https://github.com/MedipallySreeharsha)
- Portfolio: [Visit My Portfolio](https://my-portfolio-one-chi-xyx5xpvfht.vercel.app/)

---

⭐ If you find this project interesting, consider giving the repository a star!
