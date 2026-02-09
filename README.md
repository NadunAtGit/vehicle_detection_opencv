# 🚗 Vehicle Detection and Counting System (OpenCV)

This project implements a real-time vehicle detection and counting system
using classical computer vision techniques with OpenCV. The system processes
fixed-camera traffic videos, detects moving vehicles, and counts them when
they cross a predefined virtual line.

---

## 🔍 Features
- Background subtraction using MOG2
- Noise removal with morphological operations
- Contour-based vehicle detection
- Line-crossing logic to avoid double counting
- Real-time visualization

---

## 🧠 Technologies Used
- Python
- OpenCV
- NumPy

---

## ⚙️ How It Works
1. Capture frames from traffic video
2. Apply background subtraction
3. Remove noise using morphological filters
4. Detect vehicle contours
5. Track centroid crossing a virtual line
6. Increment vehicle count

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python src/vehicle_count.py
