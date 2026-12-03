
from pathlib import Path

import cv2
import time
import torch
import threading
import streamlit as st

from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction


MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


@st.cache_resource
def load_model(model_name="yolov8m.pt"):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_DIR / model_name))

    return model, threading.Lock()


@st.cache_resource
def load_sahi_model(model_name, confidence, device, image_size):

    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(MODEL_DIR / model_name),
        confidence_threshold=confidence,
        device=device,
        image_size=image_size
    )

    return detection_model, threading.Lock()


def get_devices():

    if torch.cuda.is_available():
        return ["cpu", "cuda:0"]

    return ["cpu"]


def draw_detection(image, detection, class_id):

    x1 = int(detection["X1"])
    y1 = int(detection["Y1"])
    x2 = int(detection["X2"])
    y2 = int(detection["Y2"])

    palette = [
        (60, 160, 255),
        (160, 80, 220),
        (70, 180, 70),
        (180, 100, 50),
        (180, 80, 180),
        (40, 190, 220)
    ]

    color = palette[class_id % len(palette)]

    label = (
        f"{detection['Object']} "
        f"{detection['Confidence']:.2f}"
    )

    thickness = max(
        2,
        int(min(image.shape[:2]) / 500)
    )

    font_scale = max(
        0.5,
        min(image.shape[:2]) / 1200
    )

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        thickness
    )

    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness
    )

    label_y = max(y1, text_height + baseline + 8)

    cv2.rectangle(
        image,
        (x1, label_y - text_height - baseline - 8),
        (x1 + text_width + 8, label_y),
        color,
        -1
    )

    cv2.putText(
        image,
        label,
        (x1 + 4, label_y - baseline - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


def sliced_detection(
    image,
    model_name,
    confidence,
    iou,
    image_size,
    device,
    classes,
    slice_size,
    overlap
):

    detection_model, lock = load_sahi_model(
        model_name,
        confidence,
        device,
        image_size
    )

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    height, width = image.shape[:2]

    with lock:

        result = get_sliced_prediction(
            rgb_image,
            detection_model,
            slice_height=min(slice_size, height),
            slice_width=min(slice_size, width),
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            perform_standard_pred=True,
            postprocess_type="GREEDYNMM",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=iou,
            postprocess_class_agnostic=False,
            verbose=0
        )

    annotated = image.copy()

    detections = []

    for prediction in result.object_prediction_list:

        class_id = int(prediction.category.id)

        if classes is not None and class_id not in classes:
            continue

        score = float(prediction.score.value)

        if score < confidence:
            continue

        x1, y1, x2, y2 = prediction.bbox.to_xyxy()

        detection = {
            "Object": prediction.category.name,
            "Confidence": round(score, 4),
            "X1": round(x1, 2),
            "Y1": round(y1, 2),
            "X2": round(x2, 2),
            "Y2": round(y2, 2)
        }

        detections.append(detection)

        draw_detection(
            annotated,
            detection,
            class_id
        )

    return annotated, detections


def detect_objects(
    image,
    model,
    lock,
    confidence=0.25,
    iou=0.50,
    image_size=960,
    device="cpu",
    classes=None,
    augment=False,
    use_sahi=False,
    model_name="yolov8m.pt",
    slice_size=640,
    overlap=0.25
):

    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    start_time = time.perf_counter()

    if use_sahi:

        annotated, detections = sliced_detection(
            image=image,
            model_name=model_name,
            confidence=confidence,
            iou=iou,
            image_size=image_size,
            device=device,
            classes=classes,
            slice_size=slice_size,
            overlap=overlap
        )

    else:

        with lock:

            results = model.predict(
                source=image,
                conf=confidence,
                iou=iou,
                imgsz=image_size,
                device=device,
                classes=classes,
                augment=augment,
                max_det=1000,
                agnostic_nms=False,
                verbose=False
            )

            result = results[0]

            annotated = result.plot(
                labels=True,
                conf=True
            )

            detections = []

            for box in result.boxes:

                class_id = int(box.cls.item())

                score = float(box.conf.item())

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append({
                    "Object": result.names[class_id],
                    "Confidence": round(score, 4),
                    "X1": round(x1, 2),
                    "Y1": round(y1, 2),
                    "X2": round(x2, 2),
                    "Y2": round(y2, 2)
                })

    detections.sort(
        key=lambda item: item["Confidence"],
        reverse=True
    )

    elapsed = time.perf_counter() - start_time

    return annotated, detections, elapsed
