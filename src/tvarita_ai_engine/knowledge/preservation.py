"""Consent-aware extraction and provenance for cultural knowledge."""
import json
from dataclasses import dataclass, field
from typing import Mapping, Sequence

@dataclass(frozen=True)
class KnowledgeRecord:
    kind: str
    data: Mapping[str, object]
    source_id: str
    source_language: str | None
    generated_language: str | None
    consent: str
    verified: bool = False
    reviewer: str | None = None

@dataclass(frozen=True)
class OralHistory:
    original_transcript: str
    language: str | None
    source_id: str
    metadata: Mapping[str, object]
    summary: str | None = None
    records: tuple[KnowledgeRecord, ...] = ()

def _parse_json(provider, system, prompt):
    raw=provider.complete([{"role":"system","content":system},{"role":"user","content":prompt}],json_mode=True)
    try: result=json.loads(raw)
    except json.JSONDecodeError as exc: raise ValueError("Provider returned invalid JSON") from exc
    if not isinstance(result,dict): raise ValueError("Expected a JSON object")
    return result

def extract_cultural_knowledge(transcript, metadata, *, provider, source_language=None, target_language=None):
    if not transcript.strip(): raise ValueError("Transcript must be nonempty")
    meta=dict(metadata or {})
    if meta.get("consent") not in {"granted","restricted","withdrawn","unknown"}:
        raise ValueError("metadata.consent must state granted, restricted, withdrawn, or unknown")
    if meta["consent"] in {"withdrawn","unknown"}:
        raise ValueError("Cannot process cultural recording without documented consent")
    source_id=str(meta.get("source_id",""))
    if not source_id: raise ValueError("metadata.source_id is required for provenance")
    extraction=_parse_json(provider,
      "Extract only claims stated in transcript. Preserve original-language names and terms. Use arrays for lineage steps and artistic process steps. Return JSON with summary, techniques, materials_tools, entities, biography, practitioner_lineage, process_steps, missing_documentation.",
      "Transcript (source of truth):\n"+transcript)
    if not isinstance(extraction.get("summary"),str): raise ValueError("Extraction missing summary")
    records=[]
    for key in ("techniques","materials_tools","entities","biography","practitioner_lineage","process_steps","missing_documentation"):
        value=extraction.get(key,[] if key!="biography" else {})
        records.append(KnowledgeRecord(key,value,source_id,source_language,target_language,meta["consent"],False,None))
    summary=extraction["summary"]
    if target_language and source_language and target_language!=source_language:
        from ..language.pipeline import LanguagePipeline
        translator=meta.get("translator")
        if translator is None:
            raise ValueError("Provide a configured translator to create multilingual documentation")
        summary=translator.translate_text(summary,source_language,target_language).text
    return OralHistory(transcript,source_language,source_id,meta,summary,tuple(records))

def generate_artist_biography(records, *, provider, target_language=None):
    if not records: raise ValueError("At least one source record is required")
    sources=[{"source_id":r.source_id,"kind":r.kind,"data":r.data,"verified":r.verified} for r in records]
    return _parse_json(provider,"Write a concise artist biography using only supplied records. Distinguish confirmed facts from unverified claims. Preserve cultural terms. Return JSON with biography and source_ids.",
       "Target language: "+str(target_language)+"\nRecords:\n"+json.dumps(sources,ensure_ascii=False))
