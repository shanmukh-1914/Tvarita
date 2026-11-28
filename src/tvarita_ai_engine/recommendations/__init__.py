"""Content-based artwork, artisan, and workshop recommendations."""
from .engine import Recommendation, recommend_artisans, recommend_artworks, recommend_workshops
__all__ = ["Recommendation", "recommend_artisans", "recommend_artworks", "recommend_workshops"]
