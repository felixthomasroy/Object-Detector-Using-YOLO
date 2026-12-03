
import cv2
import numpy as np

from PIL import Image, ImageOps
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

IMAGE_DIR = BASE_DIR / "outputs" / "images"

VIDEO_DIR = BASE_DIR / "outputs" / "videos"


IMAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

VIDEO_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def read_uploaded_image(uploaded_file):

    uploaded_file.seek(0)

    with Image.open(uploaded_file) as image:

        image = ImageOps.exif_transpose(image)

        if (
            image.mode in ("RGBA", "LA")
            or "transparency" in image.info
        ):

            image = image.convert("RGBA")

            background = Image.new(
                "RGBA",
                image.size,
                (255, 255, 255, 255)
            )

            image = Image.alpha_composite(
                background,
                image
            )

        image = image.convert("RGB")

        image = np.array(image)

    return cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )


def image_to_bytes(image):

    success, buffer = cv2.imencode(
        ".jpg",
        image,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            98
        ]
    )

    if not success:

        raise ValueError(
            "Unable to encode image."
        )

    return buffer.tobytes()


def convert_to_rgb(image):

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )
