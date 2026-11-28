"""Language identification and translation interfaces."""

from .pipeline import LanguagePipeline, TranslationResult, detect_language, translate_text
from .capabilities import LANGUAGE_CAPABILITIES

__all__ = ["LanguagePipeline", "TranslationResult", "detect_language", "translate_text", "LANGUAGE_CAPABILITIES"]
