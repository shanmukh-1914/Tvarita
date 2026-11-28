"""Thread-safe, process-local caching for lazily initialized models."""

from dataclasses import dataclass
from threading import RLock
from typing import TypeVar, cast

from .config import ModelConfig
from .interfaces import ModelLoader

Model = TypeVar("Model")


@dataclass(frozen=True, slots=True)
class ModelKey:
    """A model ID scoped to its adapter, including revision if applicable."""

    model_id: str
    config: ModelConfig = ModelConfig()


class ModelRegistry:
    """Cache one successful initialization per model key."""

    def __init__(self) -> None:
        self._models: dict[ModelKey, object] = {}
        self._lock = RLock()

    def get_or_load(self, key: ModelKey, loader: ModelLoader[Model]) -> Model:
        """Return the cached model or call its loader on first use.

        Callers must use a consistent loader and return type for each key.
        Initialization is serialized. Exceptions leave the key uncached.
        """
        with self._lock:
            if key not in self._models:
                self._models[key] = loader(key.config)
            return cast(Model, self._models[key])


model_registry = ModelRegistry()
