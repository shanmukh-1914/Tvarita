"""Art identification, classification, and visual similarity."""

from .embeddings import ClipEncoder, ImageInput
from .identify import DEFAULT_PROMPTS, ArtIdentifier, ArtPrediction, Identification

__all__ = [
    "ArtIdentifier", "ArtPrediction", "ClipEncoder", "DEFAULT_PROMPTS",
    "Identification", "ImageInput",
]
