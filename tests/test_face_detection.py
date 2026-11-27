"""Tests for modules/face_detector.py (Haar Cascade face localisation)."""

from __future__ import annotations

import numpy as np
import pytest

from modules.face_detector import (
    FaceBox,
    crop_face,
    detect_faces,
    draw_face_boxes,
    expand_box,
    load_cascade,
)
from utils.exceptions import FaceDetectionError


def test_cascade_loads():
    assert not load_cascade().empty()


def test_single_face_detected(face_rgb):
    result = detect_faces(face_rgb)
    assert result.num_faces == 1
    b = result.boxes[0]
    # Sanity: the box lies inside the image and is a plausible face size.
    assert 0 <= b.x < face_rgb.shape[1] and 0 <= b.y < face_rgb.shape[0]
    assert 40 <= b.w <= 300


def test_multiple_faces_detected_and_sorted(face_rgb):
    # Two copies side by side -> two faces; the larger copy must come first.
    small = face_rgb[::2, ::2]
    canvas = np.zeros((512, 512 + 256, 3), dtype=np.uint8)
    canvas[:, :512] = face_rgb
    canvas[:256, 512:] = small
    result = detect_faces(canvas)
    assert result.num_faces == 2
    assert result.boxes[0].area >= result.boxes[1].area


def test_no_face_returns_empty_result(rgb_array):
    result = detect_faces(rgb_array)
    assert result.num_faces == 0
    assert result.found is False


def test_random_noise_no_face():
    noise = np.random.default_rng(0).integers(0, 256, (400, 400, 3), dtype=np.uint8)
    assert detect_faces(noise).num_faces == 0


def test_large_image_boxes_mapped_to_original_scale(face_rgb):
    big = np.kron(face_rgb, np.ones((4, 4, 1), dtype=np.uint8))  # 2048x2048, forces downscale
    result = detect_faces(big)
    assert result.num_faces >= 1
    assert result.boxes[0].w > 200  # in original (4x) coordinates


def test_invalid_input_raises():
    with pytest.raises(FaceDetectionError):
        detect_faces(np.zeros((50, 50), dtype=np.uint8))
    with pytest.raises(FaceDetectionError):
        detect_faces(np.zeros((50, 50, 3), dtype=np.uint8), scale_factor=1.0)


def test_expand_box_clipped_to_image():
    box = FaceBox(5, 5, 50, 50)
    e = expand_box(box, (100, 100, 3), margin=0.5)
    assert (e.x, e.y) == (0, 0)
    assert e.x + e.w <= 100 and e.y + e.h <= 100


def test_crop_is_copy(face_rgb):
    box = detect_faces(face_rgb).boxes[0]
    crop = crop_face(face_rgb, box, margin=0.2)
    original = face_rgb.copy()
    crop[:] = 0
    np.testing.assert_array_equal(face_rgb, original)
    assert crop.shape[0] > box.h and crop.shape[1] > box.w


def test_draw_boxes_does_not_modify_input(face_rgb):
    original = face_rgb.copy()
    out = draw_face_boxes(face_rgb, detect_faces(face_rgb).boxes, 0, margin=0.2)
    np.testing.assert_array_equal(face_rgb, original)
    assert not np.array_equal(out, face_rgb)
