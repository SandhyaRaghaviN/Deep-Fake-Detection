"""
Face detection with the OpenCV Haar Cascade (Viola-Jones) frontal-face model.

IMPORTANT: Haar Cascade is a *face localisation* algorithm. It says nothing
about whether a face is real or manipulated. In this application it is used
only to find and crop the face region that is then passed to the detectors
(see ``research/robust.py``).

Finding zero faces is a normal outcome (profile views, occlusion, low
resolution, non-face images). The caller decides on a fallback; the
application uses the full image.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import cv2
import numpy as np

from utils.exceptions import FaceDetectionError

CASCADE_FILE = "haarcascade_frontalface_default.xml"
DETECTION_MAX_SIDE = 1024  # large images are downscaled for detection speed only

# Box colours (RGB) used when drawing
PRIMARY_BOX_COLOUR = (12, 163, 12)    # green: the face selected for classification
SECONDARY_BOX_COLOUR = (250, 178, 25)  # amber: other detected faces


@dataclass(frozen=True)
class FaceBox:
    """Axis-aligned bounding box in original-image pixel coordinates."""

    x: int
    y: int
    w: int
    h: int

    @property
    def area(self) -> int:
        return self.w * self.h

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


@dataclass
class FaceDetectionResult:
    boxes: list[FaceBox]          # sorted by area, largest first
    scale_factor: float
    min_neighbors: int
    min_size_px: int

    @property
    def num_faces(self) -> int:
        return len(self.boxes)

    @property
    def found(self) -> bool:
        return bool(self.boxes)

    def to_dict(self) -> dict:
        return {
            "detector": f"OpenCV Haar Cascade ({CASCADE_FILE})",
            "num_faces": self.num_faces,
            "boxes_xywh": [b.as_tuple() for b in self.boxes],
            "scale_factor": self.scale_factor,
            "min_neighbors": self.min_neighbors,
            "min_size_px": self.min_size_px,
        }


@lru_cache(maxsize=1)
def load_cascade() -> cv2.CascadeClassifier:
    """Load (once) the frontal-face cascade bundled with opencv-python."""
    path = cv2.data.haarcascades + CASCADE_FILE
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise FaceDetectionError(
            "The OpenCV face detector could not be loaded.",
            details=f"Cascade file not found or invalid: {path}. Reinstall opencv-python-headless.",
        )
    return cascade


def detect_faces(
    rgb: np.ndarray,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size_ratio: float = 0.05,
) -> FaceDetectionResult:
    """Detect frontal faces in an RGB uint8 image.

    Parameters
    ----------
    scale_factor
        Image-pyramid step of the Viola-Jones detector (must be > 1). Smaller
        values are slower but find more faces.
    min_neighbors
        Number of overlapping detections needed to accept a face. Higher
        values give fewer false positives.
    min_size_ratio
        Minimum face side as a fraction of the shorter image side (at least 24 px).
    """
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise FaceDetectionError("Face detection expects an RGB image (HxWx3).")
    if scale_factor <= 1.0:
        raise FaceDetectionError("scale_factor must be greater than 1.0.")

    cascade = load_cascade()
    h, w = rgb.shape[:2]

    # Downscale very large images for speed; boxes are mapped back afterwards.
    scale = min(1.0, DETECTION_MAX_SIDE / max(h, w))
    work = rgb if scale == 1.0 else cv2.resize(
        rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
    )
    gray = cv2.equalizeHist(cv2.cvtColor(work, cv2.COLOR_RGB2GRAY))
    min_side = max(24, int(min(gray.shape[:2]) * min_size_ratio))

    try:
        raw = cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(min_side, min_side),
        )
    except cv2.error as exc:
        raise FaceDetectionError("Face detection failed while running.", details=str(exc)) from exc

    boxes = [
        FaceBox(int(x / scale), int(y / scale), int(bw / scale), int(bh / scale))
        for (x, y, bw, bh) in (raw if len(raw) else [])
    ]
    boxes.sort(key=lambda b: b.area, reverse=True)
    return FaceDetectionResult(
        boxes=boxes,
        scale_factor=scale_factor,
        min_neighbors=min_neighbors,
        min_size_px=int(min_side / scale),
    )


def expand_box(box: FaceBox, image_shape: tuple[int, ...], margin: float = 0.2) -> FaceBox:
    """Grow a box by ``margin`` (a fraction of its size) on every side, clipped to the image.

    Haar boxes are tight around the eyes, nose and mouth. A margin keeps
    the jawline, hairline and blending boundary, where face-swap
    artefacts often appear.
    """
    if margin < 0:
        raise FaceDetectionError("Crop margin must be non-negative.")
    img_h, img_w = image_shape[:2]
    dx, dy = int(box.w * margin), int(box.h * margin)
    x0, y0 = max(0, box.x - dx), max(0, box.y - dy)
    x1, y1 = min(img_w, box.x + box.w + dx), min(img_h, box.y + box.h + dy)
    return FaceBox(x0, y0, x1 - x0, y1 - y0)


def crop_face(rgb: np.ndarray, box: FaceBox, margin: float = 0.2) -> np.ndarray:
    """Return a copy of the face region (with margin). The input is not modified."""
    b = expand_box(box, rgb.shape, margin)
    crop = rgb[b.y : b.y + b.h, b.x : b.x + b.w].copy()
    if crop.size == 0:
        raise FaceDetectionError("The face crop is empty.", details=str(asdict(b)))
    return crop


def draw_face_boxes(
    rgb: np.ndarray,
    boxes: list[FaceBox],
    primary_index: int | None = 0,
    margin: float | None = None,
) -> np.ndarray:
    """Return a copy of ``rgb`` with numbered boxes drawn on it.

    The primary face (the one sent to the classifier) is drawn in green and
    other faces in amber. If ``margin`` is given, the expanded crop region of
    the primary face is drawn as a thin outline.
    """
    out = rgb.copy()
    thickness = max(2, int(round(max(out.shape[:2]) / 300)))
    font_scale = max(0.5, max(out.shape[:2]) / 900)
    for i, b in enumerate(boxes):
        colour = PRIMARY_BOX_COLOUR if i == primary_index else SECONDARY_BOX_COLOUR
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), colour, thickness)
        label = f"Face {i + 1}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = max(th + base, b.y - 4)
        cv2.rectangle(out, (b.x, ty - th - base), (b.x + tw + 4, ty + base // 2), colour, -1)
        cv2.putText(out, label, (b.x + 2, ty - base // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), max(1, thickness // 2), cv2.LINE_AA)
        if margin is not None and i == primary_index:
            e = expand_box(b, out.shape, margin)
            cv2.rectangle(out, (e.x, e.y), (e.x + e.w, e.y + e.h), colour, max(1, thickness // 2),
                          lineType=cv2.LINE_AA)
    return out
