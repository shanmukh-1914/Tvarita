import json
import unittest
from unittest.mock import Mock
from tvarita_ai_engine.knowledge import extract_cultural_knowledge, generate_artist_biography
from tvarita_ai_engine.knowledge.preservation import KnowledgeRecord
from tvarita_ai_engine.recommendations import recommend_artworks, recommend_workshops
from tvarita_ai_engine.prediction import SCHEMAS, analyze_feedback, predict_demand
class Embedder:
 def embed_query(self,text): return [1.,0.]
 def embed_passages(self,texts): return [[1.,0.] if "paint" in x else [0.,1.] for x in texts]
class CulturalTests(unittest.TestCase):
 def test_preserves_transcript_and_marks_unverified(self):
  provider=Mock(); provider.complete.return_value=json.dumps({"summary":"summary","techniques":["weaving"],"materials_tools":["cotton"],"entities":[],"biography":{},"practitioner_lineage":[],"process_steps":[],"missing_documentation":[]})
  result=extract_cultural_knowledge("transcript original",{"source_id":"int-1","consent":"granted"},provider=provider,source_language="te")
  self.assertEqual(result.original_transcript,"transcript original"); self.assertTrue(all(not r.verified for r in result.records)); self.assertEqual(result.records[0].source_id,"int-1")
 def test_requires_consent_and_provenance(self):
  with self.assertRaisesRegex(ValueError,"consent"): extract_cultural_knowledge("x",{"source_id":"s","consent":"unknown"},provider=Mock())
  with self.assertRaisesRegex(ValueError,"source_id"): extract_cultural_knowledge("x",{"consent":"granted"},provider=Mock())
 def test_biography_uses_records(self):
  provider=Mock(); provider.complete.return_value='{"biography":"artist","source_ids":["src"]}'
  record=KnowledgeRecord("bio",{"name":"artisan"},"src","te",None,"granted")
  self.assertEqual(generate_artist_biography([record],provider=provider)["source_ids"],["src"])
class RecommendationTests(unittest.TestCase):
 def test_recommendations_filter_and_rank_supplied_catalog(self):
  catalog=[{"id":"a","name":"painting workshop","description":"paint class","budget_max":100,"participant_count":20,"age_group":["adult"],"location":"any","available":True,"art_form":"Warli"},{"id":"b","name":"music","description":"song","budget_max":100}]
  result=recommend_workshops({"budget_max":50,"participant_count":10,"age_group":"adult","location":"Chennai","available":True,"interest":"paint"},catalog,embedder=Embedder())
  self.assertEqual([r.item["id"] for r in result],["a"]); self.assertTrue(result[0].reasons)
 def test_artworks(self):
  result=recommend_artworks({"likes":"paint"},[{"name":"paint","description":"paint"}],embedder=Embedder())
  self.assertEqual(len(result),1)
class PredictionTests(unittest.TestCase):
 def test_schemas_document_all_requested_tasks(self):
  self.assertEqual(set(SCHEMAS),{"demand","income","audience","feedback","engagement","transactions"})
 def test_feedback_requires_real_trained_model(self):
  with self.assertRaisesRegex(ValueError,"trained on supplied"): analyze_feedback([{"text":"good"}])
 def test_predict_requires_demand_model(self):
  with self.assertRaisesRegex(ValueError,"demand model"): predict_demand(Mock(kind="other"),{})
