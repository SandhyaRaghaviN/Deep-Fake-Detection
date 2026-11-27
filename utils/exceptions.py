"""
Custom exception hierarchy for the Deepfake Image Detection & Analysis System.

Every exception carries a ``user_message`` (safe to show in the UI) and an
optional ``details`` string (technical information for troubleshooting).
The Streamlit layer catches ``DeepfakeAppError`` and renders both parts, so
no raw tracebacks are ever shown to the user.
"""

from __future__ import annotations


class DeepfakeAppError(Exception):
    """Base class for all application-level errors."""

    def __init__(self, user_message: str, details: str | None = None) -> None:
        super().__init__(user_message if details is None else f"{user_message} ({details})")
        self.user_message = user_message
        self.details = details


# --------------------------------------------------------------------------- #
# Image input errors
# --------------------------------------------------------------------------- #
class ImageValidationError(DeepfakeAppError):
    """The uploaded file is not a usable image (empty, too large, too small...)."""


class UnsupportedFormatError(ImageValidationError):
    """The file extension or decoded format is not JPG/JPEG/PNG."""


class CorruptedImageError(ImageValidationError):
    """The file has a valid extension but cannot be decoded as an image."""


# --------------------------------------------------------------------------- #
# Processing errors
# --------------------------------------------------------------------------- #
class FaceDetectionError(DeepfakeAppError):
    """The face detector could not be loaded or failed while running.

    Note: *finding zero faces* is NOT an error - it is a valid result that the
    application handles with a full-image fallback.
    """


class ModelLoadError(DeepfakeAppError):
    """The pretrained Hugging Face model could not be downloaded or loaded."""


class ClassificationError(DeepfakeAppError):
    """The model was loaded but inference failed for a given input."""


class ExplainabilityError(DeepfakeAppError):
    """An explanation (occlusion sensitivity / Grad-CAM) could not be computed."""


class RobustnessError(DeepfakeAppError):
    """An image transformation or robustness evaluation failed."""


class ReportGenerationError(DeepfakeAppError):
    """A CSV or HTML report could not be generated or saved."""
