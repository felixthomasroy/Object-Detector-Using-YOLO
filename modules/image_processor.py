
import streamlit as st
import pandas as pd

from datetime import datetime
from uuid import uuid4

from modules.detector import detect_objects

from utils.helpers import (
    read_uploaded_image,
    convert_to_rgb,
    image_to_bytes,
    IMAGE_DIR
)


def image_detection_page(model, lock, settings):

    st.subheader("Image Object Detection")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is None:
        st.info("Upload an image to begin detection.")
        return

    try:
        image = read_uploaded_image(uploaded_file)

        left, right = st.columns(2)

        with left:
            st.markdown("**Original Image**")
            st.image(
                convert_to_rgb(image),
                use_container_width=True
            )

        if st.button(
            "Detect Objects",
            type="primary",
            use_container_width=True
        ):
            with st.spinner("Detecting objects..."):

                annotated, detections, elapsed = detect_objects(
                    image,
                    model,
                    lock,
                    **settings
                )

                image_bytes = image_to_bytes(annotated)

                output_path = IMAGE_DIR / f"{uuid4().hex}.jpg"
                output_path.write_bytes(image_bytes)

                st.session_state["image_result"] = {
                    "image": annotated,
                    "detections": detections,
                    "elapsed": elapsed,
                    "bytes": image_bytes,
                    "filename": uploaded_file.name
                }

                st.session_state["latest_result"] = {
                    "mode": "Image",
                    "detections": detections,
                    "elapsed": elapsed,
                    "fps": None
                }

                st.session_state["history"].append({
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Mode": "Image",
                    "File": uploaded_file.name,
                    "Detections": len(detections)
                })

        result = st.session_state.get("image_result")

        if result and result["filename"] == uploaded_file.name:

            detections = result["detections"]

            with right:
                st.markdown("**Detected Objects**")

                st.image(
                    convert_to_rgb(result["image"]),
                    use_container_width=True
                )

            a, b, c = st.columns(3)

            a.metric("Total Objects", len(detections))

            b.metric(
                "Unique Classes",
                len({d["Object"] for d in detections})
            )

            c.metric(
                "Processing Time",
                f"{result['elapsed']:.2f}s"
            )

            if detections:
                st.dataframe(
                    pd.DataFrame(detections),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.warning("No objects detected.")

            st.download_button(
                "Download Annotated Image",
                data=result["bytes"],
                file_name="detected_image.jpg",
                mime="image/jpeg",
                use_container_width=True
            )

    except Exception as error:
        st.error(f"Image processing failed: {error}")
