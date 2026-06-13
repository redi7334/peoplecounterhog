"""
drawing.py
==========
All the visual overlays.

OpenCV uses BGR colour order, so (0, 255, 0) is pure green.
"""

import cv2

GREEN = (0, 255, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_detections(frame, detections):
    """Draw a green box and the SVM confidence around every detected person."""
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        conf = det["weight"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)

        label = f"{conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), GREEN, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 3), FONT, 0.5, BLACK, 1)

    return frame


def draw_count(frame, per_frame_count, running_max):
    """Top-left banner: detections in this frame plus the running maximum."""
    text = f"This frame: {per_frame_count}   Max so far: {running_max}"
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.7, 2)

    cv2.rectangle(frame, (10, 10), (20 + tw, 25 + th), BLACK, -1)
    cv2.putText(frame, text, (15, 18 + th), FONT, 0.7, WHITE, 2)
    return frame
