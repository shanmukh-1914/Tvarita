"""Provider-neutral chat completion contract and one local OpenAI-compatible adapter."""
from dataclasses import dataclass
from typing import Protocol, Sequence, Mapping, Any

class LLMProvider(Protocol):
    def complete(self, messages: Sequence[Mapping[str, str]], *, json_mode: bool = False) -> str: ...

@dataclass
class OpenAICompatibleProvider:
    """Lazy adapter for an OpenAI-compatible endpoint, including local Qwen servers."""
    model: str
    base_url: str | None = None
    api_key: str | None = None
    def complete(self, messages, *, json_mode=False):
        import os
        from openai import OpenAI
        client=OpenAI(api_key=self.api_key or os.getenv("OPENAI_API_KEY") or "local",base_url=self.base_url)
        kwargs={"model":self.model,"messages":list(messages)}
        if json_mode: kwargs["response_format"]={"type":"json_object"}
        response=client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

@dataclass
class GeminiProvider:
    """Lazy Google Gemini adapter."""
    model: str = "gemini-2.0-flash"
    api_key: str | None = None
    def complete(self,messages,*,json_mode=False):
        import os
        from google import genai
        client=genai.Client(api_key=self.api_key or os.getenv("GEMINI_API_KEY"))
        prompt="\n".join(f"{m['role']}: {m['content']}" for m in messages)
        response=client.models.generate_content(model=self.model,contents=prompt)
        return response.text or ""
