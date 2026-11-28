import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tvarita_ai_engine.search import ArtRecord, E5Encoder, build_art_index
from tvarita_ai_engine.vision import DEFAULT_PROMPTS, ArtIdentifier

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class FixtureEncoder:
    def embed_image(self, image):
        return {"one": [1, 0], "two": [0, 1], "ambiguous": [1, 1]}[image]

    def embed_texts(self, texts):
        return [[1, 0] if text.startswith("one") else [0, 1] for text in texts]

    embed_passages = embed_texts

    def embed_text(self, text):
        return self.embed_texts([text])[0]

    def embed_query(self, text):
        return [1, 0]


class FlatIndexDouble:
    def __init__(self, dimension):
        self.d = dimension

    def add(self, matrix):
        self.matrix = matrix

    def search(self, matrix, count):
        import numpy as np

        scores = matrix @ self.matrix.T
        positions = np.argsort(-scores, axis=1)[:, :count]
        return np.take_along_axis(scores, positions, axis=1), positions


@unittest.skipUnless(HAS_NUMPY, "NumPy is an optional development dependency")
class ArtTests(unittest.TestCase):
    def test_catalog_and_custom_prompt_ranking(self):
        self.assertEqual(len(DEFAULT_PROMPTS), 11)
        identifier = ArtIdentifier(
            FixtureEncoder(), {"first": ["one A", "one B"], "second": ["two"]},
            min_margin=0.1, unknown_label="Undetermined",
        )
        result = identifier.identify_art("one", 99)
        self.assertEqual(result.label, "first")
        self.assertEqual([p.label for p in result.predictions], ["first", "second"])
        self.assertAlmostEqual(result.predictions[0].similarity, 1)
        ambiguous = identifier.identify_art("ambiguous", 1)
        self.assertEqual(ambiguous.label, "Undetermined")
        self.assertTrue(ambiguous.is_unknown)
        self.assertEqual(len(ambiguous.predictions), 1)
        with self.assertRaises(ValueError):
            identifier.identify_art("one", 0)

    def test_absolute_similarity_abstention(self):
        identifier = ArtIdentifier(
            FixtureEncoder(), {"first": ["one"], "second": ["two"]}, min_similarity=0.9,
        )
        self.assertTrue(identifier.identify_art("ambiguous").is_unknown)

    def test_retrieval_modes_and_filtering(self):
        encoder = FixtureEncoder()
        records = [
            ArtRecord("1", "one", image_path=Path("one"), metadata={"region": "A"}),
            ArtRecord("2", "two", image_path=Path("two"), metadata={"region": "B"}),
            ArtRecord("3", "one archive", metadata={"region": None}),
        ]
        # Allow the default test suite to run with or without a FAISS wheel.
        modules = {} if importlib.util.find_spec("faiss") else {
            "faiss": SimpleNamespace(IndexFlatIP=FlatIndexDouble),
        }
        encoder.embed_image = lambda image: FixtureEncoder.embed_image(encoder, str(image))
        with patch.dict(sys.modules, modules):
            index = build_art_index(records, clip=encoder, semantic=encoder)
        self.assertEqual(index.search_by_image("one", 1)[0].record.artwork_id, "1")
        self.assertEqual(index.search_by_text("two", 1)[0].record.artwork_id, "2")
        caption_ids = {hit.record.artwork_id for hit in index.search_text_by_image("one", 2)}
        self.assertEqual(caption_ids, {"1", "3"})
        self.assertEqual(index.semantic_search("चित्र", {"region": "B"}, 1)[0].record, records[1])
        self.assertIs(index.get_artwork("3"), records[2])
        self.assertEqual(index.semantic_search("चित्र", {"missing": None}), [])
        self.assertEqual(index.semantic_search("archive", top_k=1)[0].record, records[2])

    def test_e5_uses_retrieval_prefixes_for_indic_text(self):
        from threading import Lock

        from tvarita_ai_engine.config import ModelConfig

        model = Mock()
        model.encode.return_value = [[0.5, 0.5]]
        encoder = E5Encoder(config=ModelConfig())
        with patch("tvarita_ai_engine.search.semantic.model_registry") as registry:
            registry.get_or_load.return_value = model, Lock()
            self.assertEqual(encoder.embed_query("चित्र"), [0.5, 0.5])
            encoder.embed_passages(["कला"])
        self.assertEqual([call.args[0] for call in model.encode.call_args_list],
                         [["query: चित्र"], ["passage: कला"]])
