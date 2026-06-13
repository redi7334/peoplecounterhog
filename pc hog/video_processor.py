"""
video_processor.py
==================
Orchestrator for the HOG + SVM pipeline.

The Streamlit interface calls process_video() with an input path. The
processor opens the video with OpenCV, runs HOG + SVM on every frame,
writes an annotated output video, and returns:
    - the output path
    - the maximum per-frame count observed
    - the average per-frame count
    - the wall-clock processing time
    - the processing fps (frames processed per wall-clock second)
    - the per-frame detection-count list

The maximum per-frame count is the closest estimate of unique people that
this classical pipeline can produce, because HOG has no notion of identity
across frames.
"""

from pathlib import Path
import time

import cv2

import config
from hog_detector import HOGPedestrianDetector
from drawing import draw_detections, draw_count


def process_video(input_path: str, progress_callback=None):
    detector = HOGPedestrianDetector()

    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open the video file: {input_path}")

    src_fps = capture.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0:
        src_fps = 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = (config.OUTPUT_DIR / ("hogsvm_" + Path(input_path).name)).with_suffix(".mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, src_fps, (width, height))

    per_frame_counts: list[int] = []
    running_max = 0
    frame_index = 0

    t_start = time.perf_counter()

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        # 1. Detect pedestrians in this frame
        detections = detector.detect(frame)
        n = len(detections)
        per_frame_counts.append(n)
        if n > running_max:
            running_max = n

        # 2. Draw boxes and the running maximum
        frame = draw_detections(frame, detections)
        frame = draw_count(frame, n, running_max)

        # 3. Save the annotated frame to the output video
        writer.write(frame)

        frame_index += 1
        if progress_callback and total_frames > 0:
            progress_callback(min(frame_index / total_frames, 1.0))

    t_elapsed = time.perf_counter() - t_start

    capture.release()
    writer.release()

    n_processed = len(per_frame_counts)
    avg_count = sum(per_frame_counts) / n_processed if n_processed else 0.0
    proc_fps = n_processed / t_elapsed if t_elapsed > 0 else 0.0

    return {
        "output_path": str(output_path),
        "frames_processed": n_processed,
        "max_per_frame": running_max,
        "avg_per_frame": avg_count,
        "elapsed_seconds": t_elapsed,
        "processing_fps": proc_fps,
        "per_frame_counts": per_frame_counts,
        "source_fps": src_fps,
        "width": width,
        "height": height,
    }
