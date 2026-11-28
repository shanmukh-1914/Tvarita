"""Structural typing contracts for model adapters and inference pipelines."""

from typing import Protocol, TypeVar

from .config import ModelConfig

Input = TypeVar("Input", contravariant=True)
Output = TypeVar("Output", covariant=True)


class InferencePipeline(Protocol[Input, Output]):
    """An importable synchronous inference pipeline."""

    def predict(self, inputs: Input, /) -> Output:
        ...


class ModelLoader(Protocol[Output]):
    """A callable that initializes a model using the supplied settings."""

    def __call__(self, config: ModelConfig, /) -> Output:
        ...
