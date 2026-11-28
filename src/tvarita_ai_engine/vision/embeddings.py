"""Lazy CLIP embeddings for local images and text."""

from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Sequence

from ..config import ModelConfig
from ..registry import ModelKey, model_registry

if TYPE_CHECKING:
    from PIL.Image import Image

ImageInput = "str | Path | Image"


def load_rgb(image: "ImageInput"):
    """Read a local path or Pillow image and apply EXIF orientation."""
    from PIL import Image, ImageOps

    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    with Image.open(image) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def unit_rows(vectors):
    """Validate and normalize a nonempty embedding matrix."""
    import numpy as np

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not all(matrix.shape) or not np.isfinite(matrix).all():
        raise ValueError("Expected a nonempty matrix of finite embeddings")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Embeddings must have nonzero norm")
    return np.ascontiguousarray(matrix / norms, dtype=np.float32)


def pretrained_options(config: ModelConfig):
    return {
        "local_files_only": not config.allow_downloads,
        "cache_dir": config.cache_dir,
    }


class ClipEncoder:
    def __init__(
        self, model_id: str = "openai/clip-vit-base-patch32",
        config: ModelConfig | None = None,
    ):
        self.model_id = model_id
        self.config = config if config is not None else ModelConfig.from_env()

    def _load(self, config):
        from transformers import AutoProcessor, CLIPModel

        options = pretrained_options(config)
        processor = AutoProcessor.from_pretrained(self.model_id, **options)
        model = CLIPModel.from_pretrained(self.model_id, **options)
        return processor, model.to(config.device).eval(), Lock()

    def _encode(self, inputs, *, images: bool):
        import torch

        key = ModelKey(f"clip:{self.model_id}", self.config)
        processor, model, lock = model_registry.get_or_load(key, self._load)
        with lock, torch.inference_mode():
            if images:
                batch = processor(images=inputs, return_tensors="pt")
                features = model.get_image_features(pixel_values=batch.pixel_values.to(self.config.device))
            else:
                batch = processor(
                    text=inputs, padding=True, truncation=True, return_tensors="pt",
                ).to(self.config.device)
                features = model.get_text_features(
                    input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                )
            # Transformers versions return either the projected tensor or a model output.
            projected = getattr(features, "pooler_output", features)
            return unit_rows(projected.float().cpu().numpy())

    def embed_image(self, image: "ImageInput"):
        return self._encode([load_rgb(image)], images=True)[0]

    def embed_texts(self, texts: Sequence[str]):
        import numpy as np

        if len(texts) == 0:
            raise ValueError("At least one text is required")
        batch_size = 32
        batches = [
            self._encode(list(texts[start:start + batch_size]), images=False)
            for start in range(0, len(texts), batch_size)
        ]
        return np.concatenate(batches, axis=0)

    def embed_text(self, text: str):
        if not text.strip():
            raise ValueError("Text must be nonempty")
        return self.embed_texts([text])[0]
