import unittest
from unittest.mock import Mock
from tvarita_ai_engine.language import LanguagePipeline, LANGUAGE_CAPABILITIES
from tvarita_ai_engine.speech import SpeechPipeline, SpeechResult, SpeechSegment
class SpeechNlpTests(unittest.TestCase):
 def test_capabilities(self):
  self.assertIn("te",LANGUAGE_CAPABILITIES["faster-whisper"]); self.assertEqual(LanguagePipeline(indictrans_languages=("te",)).capabilities()["indictrans2"],{"te":True})
 def test_provider_translation_and_identity(self):
  provider=Mock(); provider.translate.return_value="hello"; pipeline=LanguagePipeline(provider=provider,provider_name="test")
  self.assertEqual(pipeline.translate_text("హాయ్","te","en").text,"hello"); self.assertEqual(pipeline.translate_text("same","te","te").provider,"identity")
 def test_unsupported_translation(self):
  with self.assertRaisesRegex(ValueError,"unsupported"): LanguagePipeline(indictrans_languages=("te",)).translate_text("x","xx","en")
 def test_translation_fallback_for_configured_other_language(self):
  fallback=Mock(); fallback.translate.return_value="translated"
  result=LanguagePipeline(indictrans_languages=("te",),fallback_provider=fallback).translate_text("x","ja","en")
  self.assertEqual(result.text,"translated"); self.assertTrue(result.warnings)
 def test_stream_input_validation_without_model_load(self):
  import numpy as np
  pipeline=SpeechPipeline()
  with self.assertRaisesRegex(ValueError,"sample_rate"):
   list(pipeline.stream_audio([np.zeros(10)],sample_rate=1000))
  with self.assertRaisesRegex(ValueError,"mono"):
   list(pipeline.stream_audio([np.zeros((10,2,2))]))
 def test_stream_yields_partial_and_final_using_cached_provider(self):
  import sys
  from types import SimpleNamespace
  from unittest.mock import patch
  import numpy as np
  from tvarita_ai_engine.registry import ModelRegistry
  class Model:
   def transcribe(self,audio,**kwargs):
    return iter([SimpleNamespace(start=0,end=1,text=" hello world")]),SimpleNamespace(language="en")
  pipeline=SpeechPipeline(stream_window_seconds=.01,stream_overlap_seconds=.002)
  fake=SimpleNamespace(WhisperModel=Mock(return_value=Model()))
  with patch.dict(sys.modules,{"faster_whisper":fake}),patch("tvarita_ai_engine.speech.pipeline.model_registry",ModelRegistry()):
   events=list(pipeline.stream_audio([np.ones(320,dtype=np.float32)],sample_rate=16000))
  self.assertTrue(events); self.assertEqual(events[-1].kind,"final"); self.assertTrue(events[-1].is_final)
 def test_synthesis_provider_and_unsupported_language(self):
  p=SpeechPipeline();
  with self.assertRaisesRegex(RuntimeError,"Configure"): p.synthesize_speech("hello","en")
  provider=Mock(); provider.synthesize.return_value=b"audio"; p=SpeechPipeline(synthesis_provider=provider,synthesis_languages=("te",))
  with self.assertRaisesRegex(ValueError,"does not support"): p.synthesize_speech("hello","en")
  self.assertEqual(p.synthesize_speech("హాయ్","te"),b"audio")
 def test_result(self): self.assertEqual(SpeechResult("హాయ్","te",(SpeechSegment(0,1,"హాయ్"),),"mock").segments[0].start,0)
