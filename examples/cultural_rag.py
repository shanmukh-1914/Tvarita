"""Ask a grounded cultural question using supplied local documents."""
import argparse
from pathlib import Path
from tvarita_ai_engine.conversation.rag import KnowledgeBase,load_documents,context_for,generate_grounded_response
from tvarita_ai_engine.conversation.providers import OpenAICompatibleProvider
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("query"); p.add_argument("documents",nargs="+",type=Path); p.add_argument("--model",required=True); p.add_argument("--base-url"); a=p.parse_args()
 kb=KnowledgeBase(load_documents(a.documents)); chunks=kb.retrieve_knowledge(a.query); print(generate_grounded_response(a.query,context_for(chunks),provider=OpenAICompatibleProvider(a.model,a.base_url)))
if __name__=="__main__": main()
