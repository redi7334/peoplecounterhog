"""
hog_detector.py
===============
HOG + SVM pedestrian detector.

A thin wrapper around OpenCV's built-in HOG descriptor and the default
pre-trained pedestrian SVM. There is no model file to download and no
training step required: the SVM weights are bundled inside OpenCV.

Give it a frame, get back the bounding boxes the classical detector found
for that frame. There is no notion of identity between frames, so the
counting layer for this app is simply "how many boxes were returned".
"""

import cv2

import config


class HOGPedestrianDetector:
    """Loads OpenCV's default HOG + SVM pedestrian detector once."""

    def __init__(self) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame):
        """
        Run the detector on one frame.

        Returns a list of dictionaries, one per detected pedestrian:
            {"box": (x1, y1, x2, y2), "weight": float}
        """
        boxes, weights = self.hog.detectMultiScale(
            frame,
            winStride=config.WIN_STRIDE,
            padding=config.PADDING,
            scale=config.SCALE,
        )

        detections = []
        for (x, y, w, h), conf in zip(boxes, weights):
            detections.append({
                "box": (int(x), int(y), int(x + w), int(y + h)),
                "weight": float(conf),
            })
        return detections
