"""
config.py
=========
Central settings for the HOG + SVM People-Counting App.

This file mirrors the structure of the YOLOv8 + ByteTrack project so that
the two apps look and behave the same way from the user's perspective.
The only meaningful difference is the detector inside the processing
engine, which is much simpler here: OpenCV's built-in HOG descriptor with
the default pre-trained pedestrian SVM (Dalal and Triggs, 2005).
"""

from pathlib import Path


# ---------------------------------------------------------------------------
# Project folders
# ---------------------------------------------------------------------------
# BASE_DIR is the folder this config.py file lives in (the project root).
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR   = BASE_DIR / "data"      # all video data lives under here
INPUT_DIR  = DATA_DIR / "input"     # uploaded videos are saved here
OUTPUT_DIR = DATA_DIR / "output"    # processed videos are written here


# ---------------------------------------------------------------------------
# Detector settings
# ---------------------------------------------------------------------------
# These are the exact parameters quoted in the case-study code listing
# (Section 7.2 of the thesis). Changing them changes how the SVM scans the
# image and therefore how many detections it returns.

WIN_STRIDE = (8, 8)   # sliding-window stride in pixels
PADDING    = (8, 8)   # extra context around each window
SCALE      = 1.05     # image-pyramid scale factor between levels


# ---------------------------------------------------------------------------
# Folder creation
# ---------------------------------------------------------------------------
def create_directories() -> None:
    """Make sure the input/output folders exist. Safe to call repeatedly."""
    for folder in (INPUT_DIR, OUTPUT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
