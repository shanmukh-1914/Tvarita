"""Extract a draft cultural record from a consented transcript file."""
import argparse,json
from pathlib import Path
from tvarita_ai_engine.knowledge import extract_cultural_knowledge
from tvarita_ai_engine.conversation.providers import OpenAICompatibleProvider
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("transcript",type=Path); p.add_argument("--source-id",required=True); p.add_argument("--model",required=True); p.add_argument("--language"); a=p.parse_args()
 result=extract_cultural_knowledge(a.transcript.read_text(encoding="utf8"),{"source_id":a.source_id,"consent":"granted"},provider=OpenAICompatibleProvider(a.model),source_language=a.language)
 print(json.dumps({"original_transcript":result.original_transcript,"summary":result.summary,"records":[r.__dict__ for r in result.records]},ensure_ascii=False,default=str,indent=2))
if __name__=="__main__": main()
