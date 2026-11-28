"""Language identification and optional translation providers."""
from dataclasses import dataclass, field
from ..config import ModelConfig
from ..registry import ModelKey, model_registry
from .capabilities import INDIC_LANGUAGES, capability_registry
@dataclass(frozen=True)
class TranslationResult:
    text: str
    source_language: str
    target_language: str
    provider: str
    warnings: tuple[str, ...] = ()
@dataclass
class LanguagePipeline:
    config: ModelConfig = field(default_factory=ModelConfig.from_env)
    provider: object | None = None
    provider_name: str = "indictrans2"
    model_id: str = "ai4bharat/indictrans2-indic-en-1B"
    indictrans_languages: tuple[str, ...] = tuple(c for c in INDIC_LANGUAGES if c != "en")
    fallback_provider: object | None = None
    fallback_provider_name: str = "configured multilingual translation provider"
    def detect_language(self, text):
        if not text.strip(): raise ValueError("Text must be nonempty")
        import fasttext
        from huggingface_hub import hf_hub_download
        key=ModelKey("language-id:facebook/fasttext-language-identification",self.config)
        def load(config):
            path=hf_hub_download("facebook/fasttext-language-identification","model.bin",local_files_only=not config.allow_downloads,cache_dir=str(config.cache_dir) if config.cache_dir else None)
            return fasttext.load_model(path)
        model=model_registry.get_or_load(key,load)
        return model.predict(text.replace("\n"," "),k=1)[0][0].removeprefix("__label__")
    def translate_text(self,text,source_language,target_language):
        if not text.strip(): raise ValueError("Text must be nonempty")
        if source_language==target_language: return TranslationResult(text,source_language,target_language,"identity")
        if self.provider is not None: return TranslationResult(self.provider.translate(text,source_language,target_language),source_language,target_language,self.provider_name)
        if self.provider_name!="indictrans2": raise ValueError(f"Translation provider {self.provider_name!r} is not configured")
        supported=set(self.indictrans_languages)
        unsupported = ((source_language != "en" and source_language not in supported)
                       or (target_language != "en" and target_language not in supported))
        if unsupported:
            if self.fallback_provider is None:
                raise ValueError(f"IndicTrans2 has an unsupported configured language pair {source_language!r} to {target_language!r}; configure a provider that explicitly supports this pair")
            translated=self.fallback_provider.translate(text,source_language,target_language)
            return TranslationResult(translated,source_language,target_language,self.fallback_provider_name,
                                    ("Coverage depends on the configured translation provider.",))
        pair=("en-indic" if source_language=="en" else "indic-en") if "en" in (source_language,target_language) else "indic-indic"
        model_id=self.model_id.replace("indic-en",pair)
        from transformers import AutoModelForSeq2SeqLM,AutoTokenizer
        key=ModelKey(f"translation:{model_id}",self.config)
        def load(config):
            opts={"local_files_only":not config.allow_downloads,"cache_dir":config.cache_dir,"trust_remote_code":True}
            tok=AutoTokenizer.from_pretrained(model_id,**opts); model=AutoModelForSeq2SeqLM.from_pretrained(model_id,**opts).to(config.device).eval(); return tok,model
        tok,model=model_registry.get_or_load(key,load); tok.src_lang=source_language
        encoded=tok(text,return_tensors="pt",truncation=True).to(self.config.device)
        result=model.generate(**encoded,max_new_tokens=256)
        return TranslationResult(tok.batch_decode(result,skip_special_tokens=True)[0],source_language,target_language,model_id)
    def capabilities(self): return capability_registry(indictrans_languages=self.indictrans_languages)
def detect_language(text): return LanguagePipeline().detect_language(text)
def translate_text(text,source_language,target_language,**kwargs): return LanguagePipeline(**kwargs).translate_text(text,source_language,target_language)
