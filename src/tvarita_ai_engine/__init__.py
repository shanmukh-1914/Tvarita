"""Shared AI inference foundations for Tvarita Arts Collective."""

from .config import ModelConfig
from .interfaces import InferencePipeline, ModelLoader
from .registry import ModelKey, ModelRegistry, model_registry
from .api import (
    chat, classify_art, configure, extract_cultural_knowledge,
    generate_product_listing, identify_art, predict_demand, recommend_artisans,
    recommend_artworks, recommend_workshops, search_by_image, search_by_text,
    semantic_search, stream_audio, synthesize_speech, transcribe_audio, translate_text,
)

__all__ = [
    "InferencePipeline",
    "ModelConfig",
    "ModelKey",
    "ModelLoader",
    "ModelRegistry",
    "model_registry",
    "configure", "identify_art", "classify_art", "search_by_image",
    "search_by_text", "semantic_search", "transcribe_audio", "translate_text",
    "synthesize_speech", "chat", "generate_product_listing",
    "extract_cultural_knowledge", "recommend_artworks", "recommend_artisans",
    "recommend_workshops", "predict_demand",
    "stream_audio",
]
