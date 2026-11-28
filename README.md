# Tvarita AI Engine

Independent, importable AI/ML components for Tvarita Arts Collective. This package owns model inference and reusable AI pipelines. The application backend owns orchestration with application data and all writes. The frontend owns user interaction and presentation.

## Development setup

Use Python 3.11 or later.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

The base install has no third-party runtime dependencies. Install only needed extras, such as `python -m pip install -e ".[vision,semantic,vector,speech,language,llm-openai]"`. Models load lazily. CPU and local files are the defaults. Configure CUDA or downloads explicitly with `ModelConfig` or the `TVARITA_*` environment variables in `.env.example`. Provider credentials belong in backend environment configuration, never source code.

## Where the AI belongs in the application

The frontend should collect inputs and display results. It should not load Python models, hold model credentials, call model providers directly, or decide permissions. The backend should call this package from its normal application services, supply trusted identity/role and authorized data, and validate every proposed action before any application write. Keep all model and provider credentials on the backend.

| AI capability | Frontend responsibility | Backend responsibility | Package entry point |
|---|---|---|---|
| Folk/tribal artwork identification | Capture/upload artwork photo, show ranked candidates and unknown status | Validate image input, call inference, return candidates and similarity scores | `identify_art(image)`, `classify_art(image)` |
| Image similarity and visual search | Display matching supplied artworks | Supply indexed artwork records and image paths, maintain/rebuild the in-process index | `search_by_image(image)`, `search_by_text(query)` |
| Multilingual semantic search | Submit query in user language, display matching records and source metadata | Provide authorized cultural records and filters, configure semantic index | `semantic_search(query, filters)` |
| Speech-to-text | Record or upload audio, show transcript, let user edit/correct it | Send audio to speech pipeline, preserve original transcript and timestamps | `transcribe_audio(audio)`; `stream_audio(chunks)` for PCM streaming |
| Language detection and translation | Let user choose preferred language and display original/translated text | Check provider coverage, translate for application/LLM and optionally translate responses back | `translate_text(text, source, target)` |
| Text-to-speech | Play returned audio and offer playback controls | Call configured speech provider and return audio bytes/file reference | `synthesize_speech(text, language)` |
| Chat and four role agents | Chat interface and role-specific screens. Do not let user input choose privileged roles | Set role from trusted session/authorization context, supply history and relevant application data | `chat(message, role, history, context)` |
| Product listing draft | Present editable title, description, materials, technique, and missing questions | Pass transcript plus image metadata, validate edited result before persistence | `generate_product_listing(transcript, image_metadata)` |
| Cultural Q&A / RAG | Show answer and cited source labels | Load authorized cultural documents, build knowledge base, return retrieved sources and answer | `KnowledgeBase`, `retrieve_knowledge`, `generate_grounded_response` |
| Cultural knowledge preservation | Capture consent; show transcript and draft for review, correction, and verification | Store original transcript and consent/provenance, pass them to extraction, persist reviewed records via application data layer | `extract_cultural_knowledge(transcript, metadata)` |
| Artist/artwork/workshop recommendations | Collect interests, budget, age group, participant count, location; show recommendations and constraints | Supply current catalog, availability and location data; enforce authorization and freshness | `recommend_artworks`, `recommend_artisans`, `recommend_workshops` |
| Demand prediction | Display prediction with appropriate context | Train on supplied historical data, prepare feature inputs, call trained model and assess drift | `train_demand_model(dataset)`, `predict_demand(model, features)` |

The AI package does not provide screens, web servers, REST endpoints, authentication, or application persistence. Backend and frontend teams connect the responsibilities above through their existing application contracts. A returned tool request is only a proposal. The backend checks authorization, requests confirmation when needed, validates arguments, executes the operation, and reports the result.

## Python integration

```python
from tvarita_ai_engine import ModelConfig, configure, identify_art, transcribe_audio, chat
from tvarita_ai_engine.conversation import ConversationEngine
from tvarita_ai_engine.conversation.providers import OpenAICompatibleProvider

provider = OpenAICompatibleProvider(model="local-qwen", base_url="http://localhost:8000/v1")
engine = ConversationEngine(provider)
configure(config=ModelConfig(), conversation=engine)

art_result = identify_art("artwork.jpg", top_k=3)
voice = transcribe_audio("artisan-recording.wav", language="te")
reply = chat(voice.original_transcription, role="artisan")
```

Call `configure(...)` once when the backend process starts, providing records and configured pipelines as needed. Model objects are shared through the process-local model registry. The role must come from trusted backend logic, not a user message. See [INTEGRATION.md](INTEGRATION.md) for signatures, expected structures, provider setup, and workflow examples.

## Model modules

- `vision` uses pretrained CLIP for configurable art prompts and image/text similarity. Scores are similarities, not calibrated probabilities. Unknown thresholds require validation on representative data.
- `search` uses multilingual E5 embeddings and FAISS over caller-supplied records.
- `speech` uses Faster-Whisper for transcription and supports chunked PCM input through a synchronous streaming iterator. The application supplies recording and transport.
- `language` provides language detection and IndicTrans2, with explicit provider fallback for configured language pairs.
- `conversation` provides one LLM orchestration path, four trusted roles, structured outputs, and retrieval-grounded responses.
- `knowledge` preserves source transcripts and generates consent/provenance-tagged, unverified drafts.
- `recommendations` ranks supplied catalogs by content and caller-supplied constraints.
- `prediction` contains optional traditional ML pipelines. Training requires real supplied data.

Language, voice, dialect, provider, and hardware coverage must be checked and evaluated for the deployment. Universal language recognition and real-time latency are not guaranteed. No artwork, speech, cultural, or prediction dataset is included, and no model accuracy is claimed.

For local dataset formats, see [datasets/README.md](datasets/README.md). Current implementation and evaluation status are in [STATE.md](STATE.md).
