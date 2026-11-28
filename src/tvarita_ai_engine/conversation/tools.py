"""Structured outputs for the application backend to validate and execute."""
import json
from dataclasses import dataclass
from typing import Mapping

@dataclass(frozen=True)
class ToolRequest:
    name: str
    arguments: Mapping[str, object]
    requires_confirmation: bool = True
    status: str = "proposed"

def _json(provider,prompt):
    raw=provider.complete([{"role":"system","content":"Return valid JSON only. Do not invent missing facts. Mark write operations as proposals requiring confirmation."},{"role":"user","content":prompt}],json_mode=True)
    try:
        value=json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Provider returned invalid structured JSON") from exc
    if not isinstance(value,dict): raise ValueError("Structured output must be a JSON object")
    return value

def extract_entities(message, *, provider):
    return _json(provider,"Extract entities from this message. Return {entities: object, missing: array}. Preserve names in original script.\n"+message)

def generate_tool_request(message, role, *, provider):
    value=_json(provider,f"Create a proposed backend tool request from the message. Role={role}. Return {{name: string|null, arguments: object, requires_confirmation: true}}. Never claim execution.\n{message}")
    if value.get("name") is None: return None
    if not isinstance(value.get("arguments"),dict): raise ValueError("Tool request arguments must be an object")
    return ToolRequest(str(value["name"]),value["arguments"],True)

def generate_product_listing(transcript, image_metadata=None, *, provider):
    value=_json(provider,"Create artisan product listing fields: title, description, materials, technique, dimensions, missing_questions. Do not infer unsupported facts. Retain cultural terms. Transcript: "+transcript+"\nImage metadata: "+json.dumps(image_metadata or {},ensure_ascii=False))
    required={"title","description","materials","technique","dimensions","missing_questions"}
    if not required.issubset(value): raise ValueError("Product listing JSON is missing required fields")
    return value
