"""Unified, lazy Python entry point for backend integration."""
from .config import ModelConfig
from .vision import ArtIdentifier, ClipEncoder, DEFAULT_PROMPTS
from .search import ArtRecord, ArtIndex, build_art_index
from .speech import SpeechPipeline
from .language import LanguagePipeline
from .conversation import ConversationEngine
from .conversation.tools import generate_product_listing as _generate_product_listing
from .knowledge import extract_cultural_knowledge as _extract_cultural_knowledge
from .recommendations import recommend_artworks as _recommend_artworks
from .recommendations import recommend_artisans as _recommend_artisans
from .recommendations import recommend_workshops as _recommend_workshops
from .prediction import predict_demand as _predict_demand

_config = None
_clip = None
_identifier = None
_index = None
_semantic_index = None
_speech = None
_language = None
_conversation = None

def configure(*, config=None, clip_model_id="openai/clip-vit-base-patch32",
              prompts=None, min_similarity=None, min_margin=None,
              records=None, semantic_records=None, semantic_model_id="intfloat/multilingual-e5-small",
              lexical_weight=.15, speech=None, language=None, conversation=None, knowledge_base=None):
    """Configure shared facade components. Models remain unloaded until inference."""
    global _config,_clip,_identifier,_index,_semantic_index,_speech,_language,_conversation
    _config = config or ModelConfig.from_env()
    _clip = ClipEncoder(clip_model_id,_config)
    _identifier = ArtIdentifier(_clip,prompts or DEFAULT_PROMPTS,
        min_similarity=min_similarity,min_margin=min_margin)
    _index = build_art_index(records,config=_config,clip=_clip,lexical_weight=lexical_weight) if records is not None else None
    _semantic_index = None
    if semantic_records is not None:
        from .conversation.rag import KnowledgeBase, KnowledgeDocument
        from .search.semantic import E5Encoder
        docs = [KnowledgeDocument(text=record.text, source=record.artwork_id,
                                  metadata=dict(record.metadata)) for record in semantic_records]
        _semantic_index = KnowledgeBase(docs, embedder=E5Encoder(semantic_model_id, _config))
    _speech = speech or SpeechPipeline(config=_config)
    _language = language or LanguagePipeline(config=_config,model_id=semantic_model_id)
    _conversation = conversation
    if _conversation is not None and knowledge_base is not None:
        _conversation.knowledge_base = knowledge_base
    return _config

def _ensure():
    if _config is None: configure()

def identify_art(image,top_k=3):
    _ensure(); return _identifier.identify_art(image,top_k)

def classify_art(image,top_k=3):
    return identify_art(image,top_k)

def embed_image(image):
    _ensure(); return _clip.embed_image(image)

def search_by_image(image,top_k=5):
    _ensure()
    if _index is None: raise RuntimeError("Configure the facade with artwork records before image search")
    return _index.search_by_image(image,top_k)

def search_by_text(query,top_k=5):
    _ensure()
    if _index is None: raise RuntimeError("Configure the facade with artwork records before visual text search")
    return _index.search_by_text(query,top_k)

def semantic_search(query,filters=None,top_k=5):
    _ensure()
    if _index is None and _semantic_index is None: raise RuntimeError("Configure the facade with records before semantic search")
    if _semantic_index is not None:
        return _semantic_index.retrieve_knowledge(query,top_k,filters)
    return _index.semantic_search(query,filters,top_k)

def transcribe_audio(audio,language=None):
    _ensure(); return _speech.transcribe_audio(audio,language)

def stream_audio(audio_chunks, *, sample_rate=16000, language=None, chunk_seconds=None):
    _ensure()
    return _speech.stream_audio(audio_chunks,sample_rate=sample_rate,language=language,
                                chunk_seconds=chunk_seconds)

def translate_text(text,source_language,target_language):
    _ensure(); return _language.translate_text(text,source_language,target_language)

def synthesize_speech(text,language,output_path=None):
    _ensure(); return _speech.synthesize_speech(text,language,output_path)

def chat(message,role,history=None,context=None,language=None):
    _ensure()
    if _conversation is None: raise RuntimeError("Configure with a ConversationEngine before chat")
    return _conversation.chat(message,role,history or (),context,language)

def generate_product_listing(transcript,image_metadata=None,*,provider=None):
    engine=provider or (_conversation.provider if _conversation else None)
    if engine is None: raise RuntimeError("Configure a conversation LLM provider before generating listings")
    return _generate_product_listing(transcript,image_metadata,provider=engine)

def extract_cultural_knowledge(transcript,metadata,*,provider=None,source_language=None,target_language=None):
    engine=provider or (_conversation.provider if _conversation else None)
    if engine is None: raise RuntimeError("Configure a conversation LLM provider before knowledge extraction")
    return _extract_cultural_knowledge(transcript,metadata,provider=engine,source_language=source_language,target_language=target_language)

def recommend_artworks(user_preferences,catalog,*,embedder=None,top_k=5):
    _ensure()
    if embedder is None:
        from .search.semantic import E5Encoder
        embedder=E5Encoder(config=_config)
    return _recommend_artworks(user_preferences,catalog,embedder=embedder,top_k=top_k)

def recommend_artisans(requirements,catalog,*,embedder=None,top_k=5):
    _ensure()
    if embedder is None:
        from .search.semantic import E5Encoder
        embedder=E5Encoder(config=_config)
    return _recommend_artisans(requirements,catalog,embedder=embedder,top_k=top_k)

def recommend_workshops(requirements,catalog,*,embedder=None,top_k=5):
    _ensure()
    if embedder is None:
        from .search.semantic import E5Encoder
        embedder=E5Encoder(config=_config)
    return _recommend_workshops(requirements,catalog,embedder=embedder,top_k=top_k)

def predict_demand(model,features):
    return _predict_demand(model,features)
