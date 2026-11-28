"""Search a supplied cultural-record JSON file in multiple languages."""
import argparse,json
from pathlib import Path
from tvarita_ai_engine.api import configure,semantic_search
from tvarita_ai_engine.search import ArtRecord
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("records",type=Path); p.add_argument("query"); p.add_argument("--allow-downloads",action="store_true"); a=p.parse_args()
 records=[ArtRecord(**row) for row in json.loads(a.records.read_text(encoding="utf8"))]
 configure(records=records,config=__import__("tvarita_ai_engine").ModelConfig(allow_downloads=a.allow_downloads))
 for hit in semantic_search(a.query): print(hit.record.artwork_id,hit.record.title,hit.ranking_score)
if __name__=="__main__": main()
