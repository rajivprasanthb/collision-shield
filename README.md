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
