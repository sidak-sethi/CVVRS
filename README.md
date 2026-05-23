# CVVRS — Cab Video Railway Signal Compliance System

A computer vision pipeline for detecting and validating railway hand-signal compliance from locomotive cab videos using pose estimation, GPS alignment, OCR timestamp extraction, and signal-location mapping.

---

# About The Project

CVVRS is designed to automate the monitoring of railway hand-signal compliance inside locomotive cabins.

The system processes:
- Cab-view railway videos
- GPS trajectory logs
- Railway signal coordinate sheets

Using computer vision and temporal logic, the pipeline detects whether the Assistant Loco Pilot (ALP) performs mandatory hand-signal acknowledgements near railway signals.

The project combines:
- MediaPipe pose estimation
- GPS-video synchronization
- OCR timestamp extraction
- Gesture detection
- Temporal filtering
- Signal window mapping

The final outputs include:
- Annotated compliance videos
- Timestamp logs of detected signals
- Signal statistics

---

# Features

## Pose-Based Signal Detection
Detects railway hand signals using:
- Shoulder landmarks
- Wrist tracking
- Arm posture analysis
- Dynamic neck-line reference detection

---

## GPS + Video Synchronization
Aligns GPS logs with video timestamps to map real-world signal locations into the video timeline.

---

## OCR Timestamp Extraction
Automatically extracts timestamps burned into the video using Tesseract OCR.

Supports:
- Automatic synchronization
- Manual timestamp fallback

---

## Signal Window Mapping
Generates expected signal interaction windows using:
- GPS coordinates
- Signal coordinate sheets
- Nearest-point mapping

---

## Stop Detection
Detects train halt intervals using GPS speed thresholds and disables gesture detection during stops.

---

## Temporal Gesture Filtering
Reduces false positives using:
- Sustain thresholds
- Cooldown periods
- Frame sampling logic

---

## ALP-Focused Tracking
Tracks the most prominent cabin occupant and performs gesture analysis specifically on the ALP.

---

## Annotated Video Output
Generates videos with:
- Pose skeleton overlays
- Signal state indicators
- Expected signal zone display
- Detection counters

---

# Tech Stack

## Computer Vision
- OpenCV
- MediaPipe

## Data Processing
- NumPy
- Pandas

## OCR
- Tesseract OCR

## Video Processing
- OpenCV VideoWriter

---

# Pipeline Architecture

```text
Cab Video + GPS Logs + Signal Sheet
                │
                ▼
      OCR Timestamp Extraction
                │
                ▼
        GPS / Video Alignment
                │
                ▼
      Signal Window Generation
                │
                ▼
        Frame Sampling Engine
                │
                ▼
     MediaPipe Pose Estimation
                │
                ▼
     ALP Selection & Tracking
                │
                ▼
      Gesture Classification
                │
                ▼
    Temporal Filtering Logic
                │
                ▼
  Annotated Video + Timestamps
```

---

# Use Cases

- Railway safety compliance monitoring
- Driver behavior analysis
- Automated signal acknowledgement auditing
- Railway AI research
- Smart locomotive monitoring systems

---

# Future Improvements

- Gesture classification models
- Multi-camera cabin analysis
- Persistent identity tracking
- Action recognition networks
- Real-time deployment support
- Signal state integration

---

# Project Status

Currently under active development and experimentation.

Focus areas:
- False positive reduction
- Dense signal corridor handling
- Robust ALP identification
- Temporal gesture understanding

---