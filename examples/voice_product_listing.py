"""Create a draft listing from a voice recording."""
import argparse
from tvarita_ai_engine import ModelConfig
from tvarita_ai_engine.api import configure,transcribe_audio,generate_product_listing
from tvarita_ai_engine.conversation.providers import OpenAICompatibleProvider
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("audio"); p.add_argument("--model",required=True); p.add_argument("--base-url"); p.add_argument("--language"); a=p.parse_args()
 configure(config=ModelConfig.from_env())
 transcript=transcribe_audio(a.audio,a.language)
 provider=OpenAICompatibleProvider(a.model,a.base_url)
 print(generate_product_listing(transcript.original_transcription,provider=provider))
if __name__=="__main__": main()
