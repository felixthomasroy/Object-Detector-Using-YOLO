
import av
import cv2
import time
import streamlit as st

from datetime import datetime

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    WebRtcMode
)

from modules.detector import detect_objects


class WebcamProcessor(VideoProcessorBase):

    def __init__(self, model, lock, settings):

        self.model = model
        self.lock = lock
        self.settings = settings.copy()

        self.latest_detections = []
        self.fps = 0
        self.elapsed = 0

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        start = time.perf_counter()

        annotated, detections, elapsed = detect_objects(
            image,
            self.model,
            self.lock,
            **self.settings
        )

        self.elapsed = elapsed
        self.latest_detections = detections

        self.fps = 1 / max(
            time.perf_counter() - start,
            0.001
        )

        cv2.putText(
            annotated,
            f"FPS: {self.fps:.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated,
            f"Objects: {len(detections)}",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        return av.VideoFrame.from_ndarray(
            annotated,
            format="bgr24"
        )


def webcam_detection_page(model, lock, settings):

    st.subheader("Live Webcam Detection")

    st.caption(
        "Click START and allow camera access. "
        "Stop and restart the camera after changing settings."
    )

    context = webrtc_streamer(
        key="visiontrack-webcam",
        mode=WebRtcMode.SENDRECV,

        video_processor_factory=lambda: WebcamProcessor(
            model,
            lock,
            settings
        ),

        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480}
            },
            "audio": False
        },

        async_processing=True
    )

    if st.button("Save Current Detection Statistics"):

        processor = context.video_processor

        if processor is not None:

            detections = [
                d.copy()
                for d in processor.latest_detections
            ]

            st.session_state["latest_result"] = {
                "mode": "Webcam",
                "detections": detections,
                "elapsed": processor.elapsed,
                "fps": processor.fps
            }

            st.session_state["history"].append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Mode": "Webcam",
                "File": "Live Camera",
                "Detections": len(detections)
            })

            st.success("Webcam statistics saved to Analytics.")

        else:
            st.warning("Start the webcam first.")
