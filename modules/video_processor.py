
import cv2
import streamlit as st
import tempfile
import time
import subprocess
import imageio_ffmpeg

from pathlib import Path
from uuid import uuid4
from datetime import datetime

from modules.detector import detect_objects
from utils.helpers import convert_to_rgb, VIDEO_DIR


def video_detection_page(model, lock, settings):

    st.subheader("Video Object Detection")

    uploaded_file = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_file is None:
        st.info("Upload a video to begin detection.")
        return

    st.video(uploaded_file)

    if st.button(
        "Process Video",
        type="primary",
        use_container_width=True
    ):

        cap = None
        writer = None
        input_path = None
        raw_path = None

        try:
            suffix = Path(uploaded_file.name).suffix

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp:

                temp.write(uploaded_file.getbuffer())
                input_path = Path(temp.name)

            cap = cv2.VideoCapture(str(input_path))

            if not cap.isOpened():
                raise ValueError("Unable to open video.")

            source_fps = cap.get(cv2.CAP_PROP_FPS)

            if source_fps <= 0:
                source_fps = 25

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            st.caption(
                f"Resolution: {width} x {height} | "
                f"Source FPS: {source_fps:.2f} | "
                f"Frames: {total_frames}"
            )

            video_id = uuid4().hex

            raw_path = VIDEO_DIR / f"{video_id}_raw.mp4"
            output_path = VIDEO_DIR / f"{video_id}.mp4"

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                str(raw_path),
                fourcc,
                source_fps,
                (width, height)
            )

            if not writer.isOpened():
                raise ValueError("Unable to create output video.")

            progress = st.progress(0)
            preview = st.empty()
            status = st.empty()

            all_detections = []
            frame_count = 0

            start_time = time.perf_counter()

            while True:

                success, frame = cap.read()

                if not success:
                    break

                annotated, detections, elapsed = detect_objects(
                    frame,
                    model,
                    lock,
                    **settings
                )

                writer.write(annotated)

                frame_count += 1

                for detection in detections:
                    detection["Frame"] = frame_count

                all_detections.extend(detections)

                if frame_count == 1 or frame_count % 5 == 0:

                    preview.image(
                        convert_to_rgb(annotated),
                        use_container_width=True
                    )

                    status.text(
                        f"Processed frames: {frame_count}"
                    )

                    if total_frames > 0:
                        progress.progress(
                            min(frame_count / total_frames, 1.0)
                        )

            elapsed = time.perf_counter() - start_time

            cap.release()
            writer.release()

            if frame_count == 0:
                raise ValueError("No readable video frames.")

            processing_fps = frame_count / max(elapsed, 0.001)

            status.text("Preparing downloadable video...")

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i", str(raw_path),
                    "-i", str(input_path),
                    "-map", "0:v:0",
                    "-map", "1:a?",
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-movflags", "+faststart",
                    str(output_path)
                ],
                check=True,
                capture_output=True
            )

            progress.progress(1.0)

            preview.empty()
            status.empty()

            st.session_state["video_result"] = {
                "path": str(output_path),
                "frames": frame_count,
                "detections": all_detections,
                "fps": processing_fps,
                "elapsed": elapsed,
                "filename": uploaded_file.name
            }

            st.session_state["latest_result"] = {
                "mode": "Video",
                "detections": all_detections,
                "elapsed": elapsed,
                "fps": processing_fps
            }

            st.session_state["history"].append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Mode": "Video",
                "File": uploaded_file.name,
                "Detections": len(all_detections)
            })

            st.success("Video processing completed.")

        except Exception as error:
            st.error(f"Video processing failed: {error}")

        finally:
            if cap is not None:
                cap.release()

            if writer is not None:
                writer.release()

            if input_path is not None:
                input_path.unlink(missing_ok=True)

            if raw_path is not None:
                raw_path.unlink(missing_ok=True)

    result = st.session_state.get("video_result")

    if result and result["filename"] == uploaded_file.name:

        a, b, c = st.columns(3)

        a.metric("Frames Processed", result["frames"])

        b.metric(
            "Total Detections",
            len(result["detections"])
        )

        c.metric(
            "Processing FPS",
            f"{result['fps']:.2f}"
        )

        st.caption(
            "Total detections include repeated objects "
            "across different video frames."
        )

        st.video(result["path"])

        with open(result["path"], "rb") as file:

            st.download_button(
                "Download Processed Video",
                data=file.read(),
                file_name="detected_video.mp4",
                mime="video/mp4",
                use_container_width=True
            )
