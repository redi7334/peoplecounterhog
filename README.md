# People Counter — HOG + SVM (classical baseline)

A small Streamlit application that detects pedestrians frame by frame using
**HOG features and a linear SVM** (Dalal and Triggs, 2005). It is the
classical-baseline counterpart to the YOLOv8 + ByteTrack people counter and
is used in the case-study comparison of the thesis *Using AI for Counting
People in a Video*.

The classical pipeline has no notion of identity between frames, so the
closest estimate of unique people it can produce is the maximum per-frame
detection count. The app reports that alongside the average per-frame count,
the wall-clock processing time and the processing fps. It also lets you
download an annotated video and a CSV with one row per frame.

## How it works

For every frame of the uploaded video the app does three things: it runs
OpenCV's HOG descriptor combined with the default pre-trained pedestrian
SVM, draws the resulting boxes onto the frame with their SVM confidence,
and writes the annotated frame into a new video. The summary numbers are
computed once at the end.

The HOG parameters (`winStride`, `padding`, `scale`) are fixed to the
values quoted in the case-study code listing in the thesis.

## Project structure

This is a flat layout: every file sits in one folder.

```
people-counter-hog/
├── app.py              # Streamlit interface (run this)
├── config.py           # settings + folder-creation logic
├── hog_detector.py     # OpenCV HOG + SVM wrapper
├── video_processor.py  # frame-by-frame loop with wall-clock timing
├── drawing.py          # draws boxes, confidences, and the count banner
├── requirements.txt    # Python libraries
├── packages.txt        # system libraries needed when deploying to the cloud
└── .gitignore          # files Git should ignore
```

The `data/input/` and `data/output/` folders are created automatically the
first time you run the app.

## Run it locally

You need Python 3.9 or newer installed.

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. install the libraries
pip install -r requirements.txt

# 3. start the app
streamlit run app.py
```

Streamlit opens a page in the browser (usually http://localhost:8501). Upload
a video, click **Run HOG + SVM**, and wait. The first run on a long clip can
take a while because the HOG sliding-window scan is sequential and CPU only.

## Deploy on Streamlit Community Cloud

1. Push this folder to a **public** GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose your repository, set the branch to `main`
   and the main file to `app.py`, then click **Deploy**.

`packages.txt` installs the two Linux system libraries OpenCV needs on the
free hosting image (`libgl1` and `libglib2.0-0t64`). Without it the build
fails with a `libGL.so.1` error.

The free tier is CPU only with about 1 GB of memory, which is the same
constraint described in the thesis. Test with short, low-resolution clips.

## Technologies

Python, [Streamlit](https://streamlit.io) for the web interface,
[OpenCV](https://opencv.org) for the HOG descriptor, the default pedestrian
SVM, video reading and writing, and the drawing primitives, and NumPy for
the underlying array operations.
