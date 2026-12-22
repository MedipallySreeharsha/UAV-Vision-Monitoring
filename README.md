\# UAV Vision – Drone-Based Object Detection and Monitoring



An AI-powered aerial video analysis prototype for detecting, tracking, and counting objects in drone footage using Python, OpenCV, YOLO11 Nano, and ByteTrack.



\## Project Overview



UAV Vision is a computer vision project that analyzes aerial video footage to identify and monitor objects across video frames.



The system uses overlapping tiled inference to improve the detection of small objects, ByteTrack to maintain object identities, and virtual line-crossing logic to count objects based on movement direction.



A Streamlit dashboard provides visual access to the generated video outputs, counting reports, and tracking analytics.



\## Key Features



\- Aerial video loading and frame processing.

\- YOLO11 Nano object detection.

\- Overlapping tiled inference for small-object detection.

\- Non-Maximum Suppression to remove duplicate detections.

\- ByteTrack-based object tracking.

\- Virtual line-crossing detection.

\- Directional object counting.

\- Annotated video generation.

\- CSV-based detection, tracking, and counting reports.

\- Interactive Streamlit monitoring dashboard.



\## Technology Stack



| Component | Technology |

|---|---|

| Programming | Python |

| Object Detection | YOLO11 Nano |

| Object Tracking | ByteTrack |

| Computer Vision | OpenCV |

| Numerical Processing | NumPy |

| Data Analysis | Pandas |

| Dashboard | Streamlit |

| Reporting | CSV |



\## System Architecture



```text

&#x20;                Aerial Video Input

&#x20;                        |

&#x20;                        v

&#x20;               Video Preprocessing

&#x20;                        |

&#x20;                        v

&#x20;            Overlapping Tiled Inference

&#x20;                        |

&#x20;                        v

&#x20;               YOLO11 Nano Detection

&#x20;                        |

&#x20;                        v

&#x20;            Non-Maximum Suppression

&#x20;                        |

&#x20;                        v

&#x20;                ByteTrack Tracking

&#x20;                        |

&#x20;                        v

&#x20;             Virtual Line-Crossing

&#x20;                        |

&#x20;                        v

&#x20;              Directional Counting

&#x20;                        |

&#x20;             +----------+----------+

&#x20;             |                     |

&#x20;             v                     v

&#x20;        CSV Reports          Annotated Video

&#x20;             |                     |

&#x20;             +----------+----------+

&#x20;                        |

&#x20;                        v

&#x20;               Streamlit Dashboard

```



\## Project Results



Tested using an aerial video with the following specifications:



| Parameter | Result |

|---|---:|

| Video resolution | 3840 × 2160 |

| Input frame rate | 30 FPS |

| Total frames | 300 |

| Video duration | 10 seconds |

| Total tiled detections | 6,452 |

| Tracking records | 804 |

| Unique class-ID pairs | 13 |

| Counting events | 4 |

| Top-to-bottom crossings | 3 |

| Bottom-to-top crossings | 1 |

| Measured processing speed | Approximately 0.29 FPS |



\### Directional Counting Results



| Object | Top to Bottom | Bottom to Top | Total |

|---|---:|---:|---:|

| Person | 3 | 1 | 4 |



These are results from the tested video and the implemented tracking pipeline, not independently verified ground-truth measurements.



\## Dashboard



The Streamlit dashboard includes:



\- Mission Control

\- AI Surveillance

\- Object Intelligence

\- Tracking Center

\- System Architecture



Dashboard screenshot:



!\[UAV Vision Dashboard](docs/screenshots/dashboard.png)



\## Project Structure



```text

UAV-Vision-Monitoring/

│

├── input/

├── output/

├── results/

├── docs/

│   └── screenshots/

│

├── video\_processor.py

├── object\_detector.py

├── object\_tracker.py

├── object\_counter.py

├── test\_tiled\_detection.py

├── dashboard.py

│

├── requirements.txt

├── README.md

└── .gitignore

```



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd UAV-Vision-Monitoring

```



\### 2. Create a virtual environment



```bash

python -m venv venv

```



Activate on Windows:



```bash

venv\\Scripts\\activate

```



\### 3. Install dependencies



```bash

python -m pip install -r requirements.txt

```



\### 4. Add input video



Place your aerial video at:



```text

input/aerial\_video.mp4

```



\### 5. Run video processing



```bash

python video\_processor.py

```



\### 6. Run object detection



```bash

python object\_detector.py

```



\### 7. Run object tracking



```bash

python object\_tracker.py

```



\### 8. Run object counting



```bash

python object\_counter.py

```



\### 9. Launch the dashboard



```bash

streamlit run dashboard.py

```



Open the local dashboard at:



```text

http://localhost:8501

```



Run the processing modules in the required order to generate their output files before opening the corresponding dashboard sections.



\## Limitations and Future Improvements



\### Current Limitations



\- The prototype uses recorded aerial video rather than a live drone camera.

\- Processing speed is approximately 0.29 FPS in the tested tiled pipeline.

\- Small-object detection and tracking can be affected by object size, camera angle, and detection confidence.

\- Counting results have not yet been validated against independently annotated ground truth.



\### Future Enhancements



\- Optimize inference for edge devices.

\- Improve small-object detection and tracking consistency.

\- Integrate live UAV camera streams.

\- Add GPS and telemetry integration.

\- Implement real-time mission monitoring.

\- Evaluate detection precision, recall, and counting accuracy using annotated datasets.



\## Author



\*\*Sreeharsha Medipally\*\*



Computer Science and Engineering (Data Science)



Technical Interests: Computer Vision, Artificial Intelligence, Python, Full-Stack Development, and UAV Monitoring Systems.



\---



\*Developed as a computer vision and AI prototype for aerial object detection, tracking, and monitoring.\*

