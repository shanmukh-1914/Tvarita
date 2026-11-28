# Tvarita AI Engine integration

Install only the extras used by your backend environment, for example `pip install -e ".[vision,semantic,vector,speech,language,llm-openai]"`. Importing `tvarita_ai_engine` loads no model and requires no provider SDK. Configure once in the application process. ModelRegistry caches successful loads per model ID and `ModelConfig`. Defaults use CPU and local files. Set `TVARITA_ALLOW_DOWNLOADS=true` only when model retrieval is intended, `TVARITA_DEVICE=cuda` for CUDA-enabled torch, and optionally `TVARITA_MODEL_CACHE_DIR`. Never place API keys in source files. OpenAI-compatible and Gemini adapters read `OPENAI_API_KEY` and `GEMINI_API_KEY` from the process environment.

```python
from tvarita_ai_engine import (
    ModelConfig, configure, identify_art, classify_art, search_by_image,
    search_by_text, semantic_search, transcribe_audio, translate_text,
    synthesize_speech, chat, generate_product_listing,
    extract_cultural_knowledge, recommend_artworks, recommend_artisans,
    recommend_workshops, predict_demand,
)
from tvarita_ai_engine.search import ArtRecord
from tvarita_ai_engine.conversation import ConversationEngine
from tvarita_ai_engine.conversation.providers import OpenAICompatibleProvider

records = [ArtRecord("work-1", "Sample supplied title", "Supplied description",
                     metadata={"language": "te"})]
llm = ConversationEngine(OpenAICompatibleProvider(model="local-qwen",
                                                    base_url="http://localhost:8000/v1"))
configure(config=ModelConfig(), records=records, semantic_records=records, conversation=llm)
result = identify_art("art.jpg", top_k=3)
transcript = transcribe_audio("voice.wav", language="te")
reply = chat(transcript.original_transcription, role="artisan")
```

All entry points are synchronous. `configure(...)` accepts `config`, CLIP model ID, prompt mapping and unknown thresholds, optional visual `records` and independent `semantic_records` iterables, semantic retrieval settings, configured `SpeechPipeline`, `LanguagePipeline`, and `ConversationEngine`, and an optional `KnowledgeBase` assigned to that engine. Configuration creates adapter objects; heavyweight models load on first inference and are reused through the shared registry. Call `configure` again to replace the facade configuration.

| Interface | Inputs | Output | Model/provider |
|---|---|---|---|
| `identify_art(image, top_k=3)` / `classify_art` | Pillow image or local path | `Identification(label, is_unknown, predictions)`; scores are cosine similarities, not probabilities | CLIP ViT-B/32 |
| `search_by_image(image, top_k=5)` | Image and configured records with image paths | `SearchHit` records with similarity and score | CLIP + FAISS |
| `search_by_text(query, top_k=5)` | Text query and image records | Ranked image `SearchHit` records | CLIP + FAISS |
| `semantic_search(query, filters=None, top_k=5)` | Multilingual query, exact metadata map | Ranked `SearchHit` list | E5-small + FAISS |
| `transcribe_audio(audio, language=None)` | Local audio path or supported file object | `SpeechResult` with original text, detected language, provider and timestamps | Faster-Whisper small |
| `translate_text(text, source_language, target_language)` | Text and ISO language codes | `TranslationResult` | IndicTrans2 or configured `LanguagePipeline.provider` |
| `synthesize_speech(text, language, output_path=None)` | Text, language code, optional output path | Provider audio bytes or path | Configured `SpeechPipeline.synthesis_provider` required |
| `chat(message, role, history=None, context=None, language=None)` | Role is trusted caller input; optional turns and data context | `ChatResult` | Configured conversation provider required |
| `generate_product_listing(transcript, image_metadata=None, provider=None)` | Source transcript and optional metadata | Validated dictionary draft with missing questions | Configured LLM required |
| `extract_cultural_knowledge(transcript, metadata, provider=None, ...)` | Original transcript plus `source_id` and consent metadata | `OralHistory`, separate source text and unverified records | Configured LLM required |
| `recommend_artworks/artisans/workshops(preferences, catalog, ...)` | Caller catalog and preference mapping | Content-ranked `Recommendation` list | E5-small or caller embedder |
| `predict_demand(model, features)` | Previously trained model and feature mapping/DataFrame | Prediction array | Scikit-learn optional |

Configure `ConversationEngine` with `OpenAICompatibleProvider(model, base_url)` for OpenAI-compatible services or local Qwen endpoints. `GeminiProvider` is also available. Install the corresponding provider extra and configure its key in the environment. Missing SDKs or credentials raise provider errors at call time. AI never executes application writes; generated tool requests remain proposals for backend validation and confirmation.

Cultural RAG can be configured with `KnowledgeBase(load_documents(paths))` using `.txt`/`.md` local files and a local E5 model. Pass that base to `ConversationEngine`. The RAG path returns excerpts and citations, and treats excerpts as untrusted input. For cultural extraction, metadata must include a source ID and explicit consent. Extracted records begin unverified. Unsupported translation pairs and synthesis languages raise clear errors when configured coverage does not include them.

## Examples

- `python examples/art_inference.py IMAGE` identifies artwork.
- `python examples/semantic_search.py RECORDS.json "query in a supported language"` searches caller records.
- `python examples/voice_input.py AUDIO.wav --language te` transcribes audio.
- `python examples/voice_product_listing.py AUDIO.wav --model MODEL --language te` drafts a listing.
- `python examples/cultural_rag.py "question" DOC.md --model MODEL` asks a grounded question.
- `python examples/role_agents.py "message" --model MODEL` invokes all four roles.
- `python examples/cultural_knowledge.py TRANSCRIPT.txt --source-id ID --model MODEL --language te` extracts an unverified knowledge draft.
- `python examples/workshop_recommendations.py CATALOG.json --requirements '{"budget_max":100}'` ranks supplied workshops.

`evaluation/metrics.py` provides dataset-driven classification, Recall@K, MRR, WER, CER, latency, and Python allocation measurements. `evaluation/run_evaluation.py` accepts JSONL judgments with references and actual predictions. Translation quality requires human/reference translations and a metric/provider chosen by the evaluation owner. Groundedness, intent, structured tool validity, and recommendation relevance require explicitly labeled judgments; no such datasets are bundled. Python allocation measurements do not equal total process or GPU memory. No quality metrics are claimed without running supplied evaluation data.


## Incremental speech

`stream_audio(audio_chunks, sample_rate=16000, language=None, chunk_seconds=None)` consumes an iterable of PCM blocks and yields `StreamEvent` objects (`partial` or `final`) with text, approximate window timestamps, detected language, and provider. The application owns microphone capture, transport, buffering, and lifecycle. Blocks are mono float samples in [-1, 1], signed integer PCM, or `[samples, channels]` arrays. Install NumPy and Faster-Whisper. The current adapter transcribes short overlapping windows synchronously, so event arrival is incremental but model execution is not guaranteed to be faster than real time. Tune the small model, device, and window size against target hardware and speakers. A later dedicated streaming ASR provider may be supplied by implementing the same event contract.

No model can guarantee recognition or translation for every language, dialect, voice, or acoustic condition. Faster-Whisper language detection reports the model's detected label; actual quality varies. `LanguagePipeline.fallback_provider` may implement `translate(text, source_language, target_language)` for configured additional pairs. Check that provider's documented language pair support and service terms. There is no automatic external-provider discovery, universal voice model, or active Bhashini/IndicConformer service in this package.
