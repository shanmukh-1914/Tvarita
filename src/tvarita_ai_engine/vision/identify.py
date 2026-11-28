"""Zero-shot candidate ranking with configurable abstention."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

from .embeddings import ClipEncoder, ImageInput, unit_rows

# Classifier prompts are input hypotheses, not a catalog of cultural records.
DEFAULT_PROMPTS = MappingProxyType({
    "Kalamkari": ("a close-up of Kalamkari art on painted or printed textile",),
    "Cheriyal Scroll Painting": ("a painted scene from a Cheriyal narrative scroll",),
    "Warli": ("a Warli painting with geometric stick figures",),
    "Madhubani": ("a Madhubani painting with dense patterns and outlined figures",),
    "Pattachitra": ("a Pattachitra painting with ornamental borders and detailed figures",),
    "Gond": ("a Gond painting with patterned animals or trees",),
    "Dhokra": ("a photograph of a Dhokra cast metal sculpture",),
    "Tanjore Painting": ("a Tanjore painting with gold ornamentation",),
    "Phad": ("a wide Phad narrative painting with multiple figures",),
    "Pithora": ("a Pithora mural painting showing rows of painted figures and horses",),
    "Yakshagana": ("a photograph of Yakshagana makeup, headgear, or costume",),
})


def check_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")


@dataclass(frozen=True)
class ArtPrediction:
    label: str
    similarity: float


@dataclass(frozen=True)
class Identification:
    label: str
    is_unknown: bool
    predictions: tuple[ArtPrediction, ...]


class ArtIdentifier:
    def __init__(
        self,
        encoder: ClipEncoder | None = None,
        prompts: Mapping[str, Sequence[str]] = DEFAULT_PROMPTS,
        *,
        min_similarity: float | None = None,
        min_margin: float | None = None,
        unknown_label: str = "Unknown",
    ):
        if not prompts or any(
            not label.strip() or isinstance(values, str) or not values
            or any(not prompt.strip() for prompt in values)
            for label, values in prompts.items()
        ):
            raise ValueError("Provide one or more nonempty prompts per category")
        if min_similarity is not None and not -1 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between -1 and 1")
        if min_margin is not None and not 0 <= min_margin <= 2:
            raise ValueError("min_margin must be between 0 and 2")
        if min_margin and len(prompts) < 2:
            raise ValueError("A positive min_margin requires at least two categories")
        if not unknown_label.strip() or unknown_label in prompts:
            raise ValueError("unknown_label must be nonempty and distinct from category labels")
        self.encoder = encoder if encoder is not None else ClipEncoder()
        self.prompts = MappingProxyType({label: tuple(values) for label, values in prompts.items()})
        self.min_similarity = min_similarity
        self.min_margin = min_margin
        self.unknown_label = unknown_label

    @cached_property
    def _prototypes(self):
        texts = [prompt for prompts in self.prompts.values() for prompt in prompts]
        embeddings = unit_rows(self.encoder.embed_texts(texts))
        prototypes = []
        start = 0
        for prompts in self.prompts.values():
            end = start + len(prompts)
            prototypes.append(embeddings[start:end].mean(axis=0))
            start = end
        return unit_rows(prototypes)

    def embed_image(self, image: ImageInput):
        return self.encoder.embed_image(image)

    def identify_art(self, image: ImageInput, top_k: int = 3) -> Identification:
        check_top_k(top_k)
        vector = unit_rows([self.embed_image(image)])[0]
        scores = (self._prototypes @ vector).clip(-1, 1)
        ranked = sorted(
            (ArtPrediction(label, float(score)) for label, score in zip(self.prompts, scores)),
            key=lambda prediction: -prediction.similarity,
        )
        best = ranked[0]
        low_score = self.min_similarity is not None and best.similarity < self.min_similarity
        low_margin = (
            self.min_margin is not None and len(ranked) > 1
            and best.similarity - ranked[1].similarity < self.min_margin
        )
        unknown = low_score or low_margin
        return Identification(
            self.unknown_label if unknown else best.label, unknown, tuple(ranked[:top_k]),
        )
