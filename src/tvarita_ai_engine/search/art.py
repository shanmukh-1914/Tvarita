"""Local multimodal retrieval over caller-supplied artwork records."""

import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from ..config import ModelConfig
from ..vision.embeddings import ClipEncoder, ImageInput, unit_rows
from ..vision.identify import check_top_k
from .semantic import E5Encoder

MetadataValue = str | int | float | bool | None


@dataclass(frozen=True)
class ArtRecord:
    artwork_id: str
    title: str
    description: str = ""
    image_path: str | Path | None = None
    metadata: Mapping[str, MetadataValue] = field(default_factory=dict)

    def __post_init__(self):
        if not self.artwork_id.strip() or not self.title.strip():
            raise ValueError("Artwork ID and title must be nonempty")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def text(self) -> str:
        return " ".join((self.title, self.description)).strip()


@dataclass(frozen=True)
class SearchHit:
    record: ArtRecord
    similarity: float
    ranking_score: float


def _terms(text: str) -> set[str]:
    # Retain combining marks so words in Indic scripts stay intact.
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return set("".join(
        char if char.isalnum() or unicodedata.category(char).startswith("M") else " "
        for char in normalized
    ).split())


class _VectorIndex:
    def __init__(self, records, vectors):
        import faiss

        matrix = unit_rows(vectors)
        self.records = tuple(records)
        if len(self.records) != len(matrix):
            raise ValueError("Expected one embedding per record")
        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)

    def rank(self, vector, top_k):
        matrix = unit_rows([vector])
        if matrix.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension does not match the index")
        scores, positions = self.index.search(matrix, min(top_k, len(self.records)))
        return [
            (self.records[position], float(score))
            for position, score in zip(positions[0], scores[0])
            if position >= 0
        ]


class ArtIndex:
    def __init__(self, records, clip, semantic, lexical_weight: float):
        if not 0 <= lexical_weight <= 1:
            raise ValueError("lexical_weight must be between 0 and 1")
        records = tuple(records)
        if not records or len({record.artwork_id for record in records}) != len(records):
            raise ValueError("Provide at least one record and use unique artwork IDs")
        self._records = {record.artwork_id: record for record in records}
        self._clip = clip
        self._semantic = semantic
        self._lexical_weight = lexical_weight
        image_records = [record for record in records if record.image_path is not None]
        self._images = (
            _VectorIndex(image_records, [clip.embed_image(record.image_path) for record in image_records])
            if image_records else None
        )
        passages = [record.text for record in records]
        self._captions = _VectorIndex(records, clip.embed_texts(passages))
        self._passages = _VectorIndex(records, semantic.embed_passages(passages))
        self._terms = {record.artwork_id: _terms(record.text) for record in records}

    def get_artwork(self, artwork_id: str) -> ArtRecord:
        return self._records[artwork_id]

    def _visual_search(self, index, encode, top_k):
        check_top_k(top_k)
        if index is None:
            return []
        return [SearchHit(record, score, score) for record, score in index.rank(encode(), top_k)]

    def search_by_image(self, image: ImageInput, top_k: int = 5) -> list[SearchHit]:
        return self._visual_search(self._images, lambda: self._clip.embed_image(image), top_k)

    def search_by_text(self, query: str, top_k: int = 5) -> list[SearchHit]:
        if not query.strip():
            raise ValueError("Query must be nonempty")
        return self._visual_search(self._images, lambda: self._clip.embed_text(query), top_k)

    def search_text_by_image(self, image: ImageInput, top_k: int = 5) -> list[SearchHit]:
        return self._visual_search(self._captions, lambda: self._clip.embed_image(image), top_k)

    def semantic_search(
        self, query: str, filters: Mapping[str, MetadataValue] | None = None, top_k: int = 5,
    ) -> list[SearchHit]:
        check_top_k(top_k)
        if not query.strip():
            raise ValueError("Query must be nonempty")
        terms = _terms(query)
        required = filters or {}
        hits = []
        # Rank the full local collection so selective filters and lexical matches
        # can recover records below the original dense top-k.
        for record, similarity in self._passages.rank(
            self._semantic.embed_query(query), len(self._records),
        ):
            if not all(key in record.metadata and record.metadata[key] == value
                       for key, value in required.items()):
                continue
            overlap = len(terms & self._terms[record.artwork_id]) / max(1, len(terms))
            score = (1 - self._lexical_weight) * similarity + self._lexical_weight * overlap
            hits.append(SearchHit(record, similarity, score))
        return sorted(hits, key=lambda hit: (-hit.ranking_score, hit.record.artwork_id))[:top_k]


def build_art_index(
    records: Iterable[ArtRecord], *,
    config: ModelConfig | None = None,
    clip: ClipEncoder | None = None,
    semantic: E5Encoder | None = None,
    lexical_weight: float = 0.15,
) -> ArtIndex:
    """Build in-memory FAISS indexes for the supplied local collection."""
    config = config if config is not None else ModelConfig.from_env()
    return ArtIndex(
        records,
        clip if clip is not None else ClipEncoder(config=config),
        semantic if semantic is not None else E5Encoder(config=config),
        lexical_weight,
    )
