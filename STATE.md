# Development state

## Foundation

- Added a Python 3.11+ setuptools package with no mandatory third-party dependencies and optional ML extras.
- Established typed synchronous inference contracts and grouped the 14 planned capabilities by domain.
- Added immutable runtime settings with CPU and local-only defaults and explicit CUDA/download opt-ins. The shared registry caches successful loads per process by model ID and configuration. Provider adapters will enforce download settings and manage inference concurrency.
- Kept model IDs, weights, dataset ingestion, and provider integrations for later phases. Future implementations should prioritize lightweight pretrained models and transfer learning.
- Added standard-library tests for configuration, lazy initialization, cache isolation, and failed-load retries.

## Vision and multimodal search

- Implemented lazy CLIP inference, configurable prompts for 11 art forms, and optional unknown-art thresholds.
- Added CLIP image-to-image, text-to-image, and image-to-text retrieval, multilingual E5 semantic search, exact metadata filtering, and hybrid ranking over caller-supplied records using in-memory FAISS.
- Added optional ViT transfer learning, canonical artwork grouping, exact duplicate checks, validation checkpoint selection, and held-out metrics. Documented record and manifest formats and added runnable example and training scripts.
- No artwork dataset was ingested, pretrained models were not downloaded, and training was not run. Model quality and unknown thresholds remain unvalidated on real artwork.
- Verification passed 10 unit tests and both command-line help checks. The test suite used a FAISS test double because a compatible wheel was unavailable in the verification environment. Live CLIP, E5, and ViT runs remain unverified.

See `AGENTS.md` for the architectural boundaries and development rules.


## Speech and multilingual NLP

- Added lazy Faster-Whisper transcription with language override, VAD, chunk configuration, timestamped source text, and normalized mono file-like input.
- Added fastText language identification, lazy IndicTrans2 translation, configured provider interfaces, synthesis adapter, capability registry, example script, and focused tests.
- No model download or paid service call was made. Real ASR, IndicTrans2, and synthesis remain unverified without local models and provider configuration.


## LLM, RAG, and role-based conversation

- Added a unified provider-backed conversation engine for artisan, Tvarita admin, individual user, and school/corporate roles. The trusted caller supplies the role.
- Added OpenAI-compatible (including local Qwen server) and Gemini adapters, document chunking, E5/FAISS RAG, metadata filters, source citations, and untrusted-context prompt protections.
- Added structured listing/entity/tool proposal helpers. Proposed write requests always require backend confirmation and are never executed by this package.
- Added focused role, structured-output, citation, and abstention tests. Provider calls and model downloads were not made.


## Cultural preservation, recommendations, and predictive ML

- Added consent/provenance-aware oral history extraction and artist biography drafting. Original transcripts remain preserved separately; extracted records default to unverified.
- Added E5 content-based artwork, artisan, and workshop ranking with supplied constraints and diversity penalties.
- Added demand model training/prediction and schemas for all six requested predictive tasks. Other tasks require supplied labels and suitable evaluation data; no synthetic model or metrics were created.
- Added dataset documentation and targeted unit tests.


## Final integration and evaluation

- Added the top-level `tvarita_ai_engine` entry points and configurable lazy facade for vision, search, speech, language, LLM, recommendations, knowledge extraction, and demand prediction. Existing process-local model registry remains the model cache.
- Added INTEGRATION.md with signatures, setup and backend examples. Added eight examples across image identification, semantic retrieval, speech transcription, voice listing, cultural RAG, four roles, knowledge extraction, and workshop recommendations.
- Added evaluation functions for classification metrics, visual/semantic Recall@K and MRR, ASR WER/CER, latency, and Python allocation peak. Added dataset-driven JSONL runner. No external evaluation data was available, so quality metrics were not measured.
- Verification: 30 unit tests passed. All eight example scripts passed `--help` smoke checks. Top-level API exports were verified, and importing the package did not import torch, Transformers, Faster-Whisper, Sentence Transformers, or OpenAI SDK. No model inference, provider network call, model download, or training ran.
- Remaining data/provider limitations: no labeled artwork, search relevance judgments, language-specific ASR references, translation references, RAG groundedness labels, intent labels, tool-request acceptance labels, recommendation judgments, cultural documents, or demand data were supplied. Live model memory/GPU usage and actual provider credential behavior remain unmeasured.


## Incremental speech follow-up

- Added synchronous PCM window streaming with overlapping chunks and partial/final events using the shared Faster-Whisper model cache. Added configured translation fallback for pairs outside IndicTrans2 coverage.
- Streaming iterator and fallback provider tests use test doubles. Universal language/voice coverage is not achievable as a package guarantee. End-to-end real-time latency and recognition quality remain unmeasured because no target audio, hardware, or evaluation corpus was supplied.
