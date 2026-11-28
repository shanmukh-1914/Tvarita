"""Multilingual E5 query and passage embeddings."""

from threading import Lock
from typing import Sequence

from ..config import ModelConfig
from ..registry import ModelKey, model_registry


class E5Encoder:
    def __init__(
        self, model_id: str = "intfloat/multilingual-e5-small",
        config: ModelConfig | None = None,
    ):
        self.model_id = model_id
        self.config = config if config is not None else ModelConfig.from_env()

    def _load(self, config):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            self.model_id,
            device=config.device,
            cache_folder=str(config.cache_dir) if config.cache_dir else None,
            local_files_only=not config.allow_downloads,
            trust_remote_code=False,
        )
        return model, Lock()

    def _encode(self, texts: Sequence[str], prefix: str):
        key = ModelKey(f"e5:{self.model_id}", self.config)
        model, lock = model_registry.get_or_load(key, self._load)
        with lock:
            return model.encode(
                [prefix + text for text in texts], normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )

    def embed_passages(self, texts: Sequence[str]):
        return self._encode(texts, "passage: ")

    def embed_query(self, query: str):
        return self._encode([query], "query: ")[0]
