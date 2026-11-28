import unittest
import tvarita_ai_engine as ai
from tvarita_ai_engine import api
class IntegrationApiTests(unittest.TestCase):
 def test_required_entry_points_exported(self):
  names="identify_art classify_art search_by_image search_by_text semantic_search transcribe_audio translate_text synthesize_speech chat generate_product_listing extract_cultural_knowledge recommend_artworks recommend_artisans recommend_workshops predict_demand".split()
  self.assertTrue(all(callable(getattr(ai,name)) for name in names))
 def test_facade_is_lazy_and_missing_configuration_is_clear(self):
  api.configure()
  self.assertIsNone(api._index)
  self.assertIsNone(api._semantic_index)
  with self.assertRaisesRegex(RuntimeError,"records"): api.semantic_search("test")
  with self.assertRaisesRegex(RuntimeError,"ConversationEngine"): api.chat("hi","artisan")
