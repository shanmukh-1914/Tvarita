"""Content-based recommendations from caller-supplied catalogs."""
from dataclasses import dataclass
from typing import Mapping, Sequence

@dataclass(frozen=True)
class Recommendation:
    item: Mapping[str,object]
    score: float
    reasons: tuple[str,...]

def _cosine(left,right):
    import numpy as np
    a=np.asarray(left,dtype=np.float32); b=np.asarray(right,dtype=np.float32)
    denom=float(np.linalg.norm(a)*np.linalg.norm(b))
    if denom==0: return 0.0
    return float(a@b/denom)

def _recommend(preferences,catalog,*,embedder,kind,top_k=5,filters=None,diversity_key="category"):
    if top_k<1: raise ValueError("top_k must be positive")
    items=[dict(item) for item in catalog]
    required = dict(filters or {})
    required.update({key: preferences[key] for key in (
        "budget_max", "participant_count", "age_group", "location", "available"
    ) if key in preferences})
    filtered = []
    for item in items:
        accepted = True
        for key, wanted in required.items():
            if key == "budget_max":
                actual = item.get("price")
                if actual is None and "budget_max" in item:
                    actual = wanted
                if isinstance(actual, (int, float)) and actual <= wanted:
                    continue
                accepted = False
                break
            if key not in item and key in ("available", "location"):
                continue
            if key not in item:
                accepted = False
                break
            actual = item[key]
            if key == "participant_count" and isinstance(actual, (int, float)):
                accepted = actual >= wanted
            elif key == "age_group":
                accepted = wanted in actual if isinstance(actual, (list, tuple, set)) else actual == wanted
            elif key == "location":
                accepted = actual in (wanted, "any")
            else:
                accepted = actual == wanted
            if not accepted:
                break
        if accepted:
            filtered.append(item)
    items = filtered
    if not items: return []
    query=str(preferences)
    vectors=embedder.embed_passages([str(item.get("description","")+" "+str(item.get("name",""))) for item in items])
    q=embedder.embed_query(query)
    ranked=[]
    for item,vec in zip(items,vectors):
        reasons=[]
        for key in ("budget_max","participant_count","age_group","location","available"):
            if key in preferences and key in item:
                wanted=preferences[key]; actual=item[key]
                if key=="budget_max" and isinstance(item.get("price",actual),(int,float)) and item.get("price",actual)>wanted: continue
                if key=="participant_count" and isinstance(actual,(int,float)) and actual<wanted: continue
                if key=="age_group" and (wanted not in actual if isinstance(actual,(list,tuple,set)) else actual!=wanted): continue
                if key=="location" and actual not in (wanted,"any"): continue
                if key=="available" and actual is not True: continue
                reasons.append(f"{key} match")
        score=_cosine(q,vec)
        if diversity_key in item and any(x[0].get(diversity_key)==item[diversity_key] for x in ranked):
            score-=0.08
        ranked.append((item,score,reasons))
    ranked.sort(key=lambda row:(-row[1],str(row[0].get("id",row[0].get("name","")))))
    return [Recommendation(item,float(score),tuple(reasons)) for item,score,reasons in ranked[:top_k]]

def recommend_artworks(user_preferences,catalog,*,embedder,top_k=5):
    return _recommend(user_preferences,catalog,embedder=embedder,kind="artwork",top_k=top_k,diversity_key="art_form")
def recommend_artisans(requirements,catalog,*,embedder,top_k=5):
    return _recommend(requirements,catalog,embedder=embedder,kind="artisan",top_k=top_k,diversity_key="region")
def recommend_workshops(requirements,catalog,*,embedder,top_k=5):
    return _recommend(requirements,catalog,embedder=embedder,kind="workshop",top_k=top_k,diversity_key="art_form")
