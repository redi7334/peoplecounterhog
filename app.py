"""
app.py
======
Streamlit interface for the HOG + SVM People Counter.

This is the classical-baseline counterpart to the YOLOv8 + ByteTrack app.
Same layout, same flow, same reporting fields, so the two can be
compared side by side on the same uploaded clip.

Run locally with:

    streamlit run app.py
"""

import csv
import io

import streamlit as st

import config
from video_processor import process_video


# ---------------------------------------------------------------------------
# 1. ONE-TIME SETUP
# ---------------------------------------------------------------------------
config.create_directories()

st.set_page_config(page_title="People Counter (HOG + SVM)", layout="centered")


# ---------------------------------------------------------------------------
# 2. PAGE HEADER
# ---------------------------------------------------------------------------
st.title("People Counter — HOG + SVM (classical baseline)")
st.write(
    "Upload a video and the app will detect pedestrians frame by frame using "
    "**HOG features with a linear SVM**, the classical method from Dalal and "
    "Triggs (2005). This is the classical-baseline counterpart to the YOLOv8 "
    "+ ByteTrack people counter, intended for the case-study comparison in "
    "the thesis."
)
st.info(
    "HOG + SVM has no notion of identity across frames. The closest estimate "
    "of unique people it can produce is the **maximum per-frame count**, "
    "shown in the results below."
)

# Sidebar: settings, read-only.
with st.sidebar:
    st.header("Settings")
    st.write("**Detector:** OpenCV HOG + default pedestrian SVM")
    st.write(f"**winStride:** {config.WIN_STRIDE}")
    st.write(f"**padding:** {config.PADDING}")
    st.write(f"**scale:** {config.SCALE}")
    st.caption(
        "These parameters match the case-study code listing in the thesis "
        "(Section 7.2)."
    )


# ---------------------------------------------------------------------------
# 3. FILE UPLOAD
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Choose a video file",
    type=["mp4", "avi", "mov", "mkv"],
)

if uploaded_file is not None:
    input_path = config.INPUT_DIR / uploaded_file.name
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.subheader("Original video")
    st.video(str(input_path))

    if st.button("Run HOG + SVM", type="primary"):

        progress_bar = st.progress(0.0, text="Starting...")

        def update_progress(fraction: float) -> None:
            percent = int(fraction * 100)
            progress_bar.progress(
                fraction, text=f"Processing... {percent}%"
            )

        with st.spinner("Analysing the video, please wait..."):
            result = process_video(
                input_path=str(input_path),
                progress_callback=update_progress,
            )

        progress_bar.progress(1.0, text="Done!")

        # ---------------------------------------------------------------
        # 4. RESULTS
        # ---------------------------------------------------------------
        st.success("Processing complete!")

        col1, col2, col3 = st.columns(3)
        col1.metric(
            label="Max per-frame count (≈ unique estimate)",
            value=result["max_per_frame"],
        )
        col2.metric(
            label="Average per-frame count",
            value=f"{result['avg_per_frame']:.2f}",
        )
        col3.metric(
            label="Processing speed (fps)",
            value=f"{result['processing_fps']:.2f}",
        )

        col4, col5, col6 = st.columns(3)
        col4.metric(
            label="Frames processed",
            value=result["frames_processed"],
        )
        col5.metric(
            label="Wall-clock time",
            value=f"{result['elapsed_seconds']:.2f} s",
        )
        col6.metric(
            label="Resolution",
            value=f"{result['width']}x{result['height']}",
        )

        st.subheader("Processed video")
        st.caption(
            "Each green box is a pedestrian the SVM accepted; the number "
            "next to it is the SVM confidence. Top-left banner shows the "
            "per-frame count and the running maximum."
        )
        st.video(result["output_path"])

        # Download the processed video
        with open(result["output_path"], "rb") as f:
            st.download_button(
                label="Download processed video",
                data=f,
                file_name="hogsvm_" + uploaded_file.name,
                mime="video/mp4",
            )

        # Download per-frame counts as CSV (for the thesis evidence)
        csv_buffer = io.StringIO()
        w = csv.writer(csv_buffer)
        w.writerow(["frame_index", "detections"])
        for i, c in enumerate(result["per_frame_counts"]):
            w.writerow([i, c])
        st.download_button(
            label="Download per-frame counts (CSV)",
            data=csv_buffer.getvalue(),
            file_name="hogsvm_" + uploaded_file.name.rsplit(".", 1)[0] + "_counts.csv",
            mime="text/csv",
        )
else:
    st.info("Upload a video file above to get started.")
