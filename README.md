
# AI-Based Predictive Collision Risk Detection and Pedestrian Safety System

**Status:** Phase 6 Complete — Integrated Python + Streamlit Prototype (Phases 1–6).

A lightweight, modular road-safety dashboard that accepts road video uploads (MP4/AVI), detects and tracks vehicles and pedestrians using YOLOv8n + OpenCV + ByteTrack, estimates collision risk (`0–100`) using pure-Python geometry, and triggers real-time visual and optional audio warning alerts with timestamped event history.

---

## Project Structure

```text
.
├── app.py                     # Main Streamlit application entry point
├── requirements.txt           # Python dependencies
├── README.md                  # Documentation, installation, and run guide
├── yolov8n.pt                 # Lightweight pretrained YOLOv8n weights
├── assets/
│   └── styles.css             # Custom blue, white, and dark-blue dashboard theme
└── modules/
    ├── __init__.py            # Package marker for project modules
    ├── detector.py            # YOLOv8n + OpenCV road-user detection (Phase 2)
    ├── tracker.py             # ByteTrack tracking & movement direction (Phase 3)
    ├── risk_analyzer.py       # Distance, speed, intersection, TTC & risk score (Phase 4)
    ├── alert_system.py        # Visual/audio alerts & timestamped event log (Phase 5)
    └── ui_components.py       # Integrated Streamlit UI & playback loop (Phases 1 & 6)
```

---

## Complete Feature Summary (Phases 1–6)

1. **Dashboard & Theme (Phase 1):** Professional dark-blue, blue, and white Streamlit interface with sidebar navigation (*Dashboard Overview*, *Video Upload*, *Risk Indicators*, *Alerts*, *About Project*).
2. **Video Input & YOLO Detection (Phase 2):** MP4/AVI video upload with clear empty-state notice, OpenCV frame processing, **Start Processing** / **Stop** controls, **Confidence** slider, and pretrained YOLOv8n detection for **cars**, **motorcycles**, **bicycles**, and **pedestrians**.
3. **Object Tracking & Movement Analysis (Phase 3):** ByteTrack assigns persistent IDs across frames, records previous and current positions with motion trails, estimates movement direction (*Left*, *Right*, *Approaching*, *Moving Away*, *Stationary*), and displays live + unique tracked vehicle/pedestrian counts.
4. **Collision Risk Estimation (Phase 4):** Lightweight pure-Python analysis computes relative distance (`px`), speed (`px/s`), potential path intersections (short-horizon CPA + bounding-box overlap), basic time-to-collision (TTC), and an experimental risk score (`0–100`):
   - **SAFE** (`0–34`, Green)
   - **CAUTION** (`35–64`, Yellow)
   - **HIGH RISK** (`65–100`, Red)
5. **Visual & Audio Warning System (Phase 5):** Real-time alert banner updates automatically with risk transitions:
   - **SAFE:** `Normal movement.`
   - **CAUTION:** `Pedestrian nearby – Be Alert!`
   - **HIGH RISK:** `Potential Collision – Slow Down!`
   - Optional in-memory WAV audio alerts (`660 Hz` single tone / `880 Hz` double beep) gated by transition-only triggers and a `3.0 s` cooldown to prevent repetitive frame-by-frame playback.
   - Recent timestamped warning event log (up to 10 events, in memory only).
6. **Final Integration & Performance (Phase 6):**
   - Full integration across all dashboard views (*Dashboard Overview* and *Video Upload* both update live KPIs and alerts).
   - Automatic state reset when switching between *Tracking (ByteTrack)* and *Detection Only* modes.
   - Explicit error handling for unreadable/empty video files.
   - Downscaled display rendering (max width `960 px`) for smoother browser playback without altering inference accuracy.
   - HTML diff caching to skip redundant Streamlit WebSocket updates.
   - Live processing FPS shown in the frame caption.

> **Scope & Disclaimer:** Experimental 2D video prototype without camera calibration, hardware, database, or cloud integration.

---

## Prerequisites

- Python 3.9+ (tested on Python 3.10.2)
- `pip`

---

## Installation

1. Open a terminal in the project folder.
2. (Optional) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # Windows (CMD)
   .venv\Scripts\activate.bat
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

---

## Running the Application

```bash
python -m streamlit run app.py
```

Open your browser at:

```text
http://localhost:8501
```

Press `Ctrl + C` in the terminal to stop the server.

---

## How to Use

1. Open **Dashboard Overview** (or **Video Upload**).
2. Upload an **MP4** or **AVI** road video file.
3. Choose **Processing Mode**:
   - **Tracking (ByteTrack)** — Full pipeline (detection + tracking + direction + risk score + alerts).
   - **Detection Only** — Phase 2 bounding-box detection and counts only.
4. Adjust the **Confidence** slider if needed (default: `0.35`).
5. Optionally enable **Enable Audio Warnings (CAUTION / HIGH RISK)**.
6. Click **Start Processing** to monitor live counts, tracking IDs, directions, risk score (`0–100`), status indicators, alerts, and recent timestamped events.
7. Click **Stop** anytime to pause while preserving the last annotated frame, counts, risk score, and warning log.
=======
# RoadGuard AI - Predictive Collision Risk Detection and Pedestrian Safety System

## Problem Statement

Pedestrians are at risk when vehicles approach crossings or shared road spaces. Traditional traffic monitoring often detects objects or records incidents but may not identify dangerous interactions early enough to warn road users. A system that analyzes movement and predicts possible conflicts can help provide earlier warnings and improve road safety.

## Description

RoadGuard AI is an AI-based road-safety system designed to predict potential collisions between vehicles and pedestrians before they occur. A camera captures the road environment, and a computer-vision model detects and tracks road users. The system analyzes their positions, speed, direction, and movement trajectories to estimate whether their paths may intersect. It classifies situations as Safe, Caution, or High Risk. When a high-risk situation is identified, a controller can activate warning devices such as flashing LEDs, buzzers, or electronic displays. An IoT dashboard can also be used to monitor detected events and risk levels.

## Key Features

- Real-time detection of vehicles, motorcycles, bicycles, and pedestrians.
- Object tracking across successive video frames.
- Movement analysis, including speed, direction, and relative distance.
- Trajectory prediction to identify potential collision situations.
- Collision risk classification into Safe, Caution, and High Risk.
- Automated warning alerts using LEDs, buzzers, and roadside displays.
- IoT dashboard for monitoring collision risks and detected events.

## Technologies Used

- **Programming Language:** Python
- **Computer Vision:** OpenCV
- **Object Detection:** YOLO
- **Deep Learning:** AI-based object detection and tracking
- **Edge AI Platform:** NVIDIA Jetson
- **Microcontroller:** ESP32
- **Sensors:** Camera, optional Radar, LiDAR, and Ultrasonic sensors
- **Communication:** Wi-Fi and IoT

## Tools Used

- **Visual Studio Code:** Code development and editing.
- **Git:** Version control.
- **GitHub:** Source code hosting and team collaboration.
- **Figma:** UI/UX design and dashboard prototyping.
- **Postman:** Backend API testing.

## Team Members

| Name | Roll Number | Role |
|---|---|---|
| RAJIVPRASANTH B | 7376251CS356 | Team Lead, Backend |
| SANTHOSH M | 7376251CS388 | Frontend |
| SASWAANTH KJ | 7376251CS392 | Backend |
| DARSHAN K | 7376251CS142 | Database Management |
| DEEPIKA S | 7376251CS143 | UI/UX |
| KAREN VINTILA F | 7376251CS239 | UI/UX |

## How to Run

To be added.

Setup and execution instructions will be updated after the project code, dependencies, and hardware configuration are finalized.
 52985e0876707a1c27ccd41c2e8ffe23bd6cb079
