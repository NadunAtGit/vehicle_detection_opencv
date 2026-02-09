"""
Vehicle Detection and Counting System
Author: Nadun Sooriyaarachchi
Description:
Detects and counts vehicles in traffic surveillance video using
background subtraction and contour-based tracking.
"""



import cv2
import numpy as np

# Load video
cap = cv2.VideoCapture("traffic.mp4")

if not cap.isOpened():
    print("Error opening video")
    exit()

# Background Subtractor
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=100,
    varThreshold=70,
    detectShadows=True
)

# Counting parameters
line_y = 350
offset = 6
vehicle_count = 0
detected_centers = []

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video")
        break

    # Preprocessing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    fg_mask = bg_subtractor.apply(blur)

    # Noise removal
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

    # Find contours
    contours, _ = cv2.findContours(
        fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Draw counting line
    cv2.line(
        frame,
        (0, line_y),
        (frame.shape[1], line_y),
        (0, 0, 255),
        2
    )

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area > 1000:
            x, y, w, h = cv2.boundingRect(cnt)

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Center point
            cx = x + w // 2
            cy = y + h // 2
            cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)

            # Line crossing check
            if (line_y - offset) < cy < (line_y + offset):
                if cx not in detected_centers:
                    vehicle_count += 1
                    detected_centers.append(cx)

    # Display vehicle count
    cv2.putText(
        frame,
        f"Vehicle Count: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    # Show frames
    cv2.imshow("Vehicle Detection", frame)
    # cv2.imshow("Foreground Mask", fg_mask)

    # Exit on 'q'
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
