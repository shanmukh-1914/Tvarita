"""Recommend workshops from a supplied JSON catalog."""
import argparse,json
from pathlib import Path
from tvarita_ai_engine.api import configure,recommend_workshops
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("catalog",type=Path); p.add_argument("--requirements",required=True); a=p.parse_args()
 configure(); catalog=json.loads(a.catalog.read_text(encoding="utf8")); preferences=json.loads(a.requirements)
 for result in recommend_workshops(preferences,catalog): print(result.item,result.score,result.reasons)
if __name__=="__main__": main()
