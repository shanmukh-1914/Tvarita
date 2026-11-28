"""Transcribe a recorded audio file and optionally synthesize a response."""
import argparse
from tvarita_ai_engine.config import ModelConfig
from tvarita_ai_engine.speech import SpeechPipeline
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("audio"); p.add_argument("--language"); p.add_argument("--response"); p.add_argument("--response-language"); p.add_argument("--output",default="response.wav"); p.add_argument("--allow-downloads",action="store_true"); a=p.parse_args()
 pipeline=SpeechPipeline(config=ModelConfig(allow_downloads=a.allow_downloads)); result=pipeline.transcribe_audio(a.audio,a.language)
 print({"transcription":result.original_transcription,"language":result.detected_language,"segments":[{"start":s.start,"end":s.end,"text":s.text} for s in result.segments],"provider":result.model_provider})
 if a.response:
  if not a.response_language: p.error("--response-language is required with --response")
  print(f"Audio written to {pipeline.synthesize_speech(a.response,a.response_language,a.output)}")
if __name__=="__main__": main()
