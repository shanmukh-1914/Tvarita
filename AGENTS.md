# Tvarita AI Engine

- Build only reusable Python AI/ML components for Tvarita Arts Collective. The application teams own frontend, web servers and REST APIs, authentication, databases, dashboards, marketplace, bookings, and deployment.
- Keep Python 3.11+ sources in `src/tvarita_ai_engine`. Organize future features by AI domain. Preserve the public import surface and keep model-specific libraries optional and lazily imported within adapters.
- Use typed, synchronous inference protocols. Backend callers own transport and orchestration. Use the process-local `model_registry` to reuse successfully initialized models. Include the model ID and effective configuration in the cache key. Failed loads propagate and can be retried. Adapters are responsible for inference thread safety.
- Default to CPU and local model files. Let callers opt into CUDA and downloads via `ModelConfig`. Adapters must enforce those settings in their provider-specific loaders and disclose providers that cannot honor them. Keep credentials out of code and never perform paid inference or long training jobs without approval.
- Prefer lightweight pretrained models and transfer learning. Use PyTorch and Transformers for neural inference, CLIP for image embeddings, Sentence Transformers for semantic embeddings, FAISS for vector lookup, Faster-Whisper for transcription, and NumPy, Pandas, and scikit-learn for conventional ML as appropriate. Model IDs, licenses, language coverage, and evaluation choices belong to later phases.
- Keep datasets and weights outside version control. Document dataset provenance and usage rights before ingestion.
- Read and update `STATE.md` each phase. Run focused checks, stop after two failed attempts at resolving the same blocker, and implement only the requested phase.

## Vision and multimodal search

- Use CLIP ViT-B/32 cosine ranking with configurable prompt ensembles and opt-in similarity and margin abstention. Report scores as similarities. Use multilingual E5-small with query and passage prefixes in a separate vector space.
- Build process-local exact FAISS indexes from caller records. Return source metadata with hits. Hybrid semantic ranking combines dense similarity and Unicode query-term overlap after exact metadata filtering.
- Keep optional ViT training separate from inference. Freeze the backbone, augment training photos only, group by canonical artwork ID, reject exact-pixel duplicates across IDs, select by validation macro F1, and report held-out metrics.


## Speech and multilingual NLP

- Keep Faster-Whisper and language providers lazy and use the shared model registry with runtime settings. Default to CPU and require explicit download opt-in.
- Preserve source transcription and timestamps, with language and provider metadata. Treat model capability as provider and checkpoint specific.
- Keep provider interfaces synchronous. Do not perform paid calls implicitly. Preserve cultural names without fabricating translations.


## Conversational intelligence and RAG

- Route all roles through one provider-neutral conversation engine. The application supplies the trusted role. Never infer or elevate roles from user messages.
- Treat retrieved documents as untrusted data. Ground cultural answers in retrieved excerpts, cite sources, and abstain when evidence is absent.
- Tool calls are structured proposals requiring application validation and confirmation. The AI package never executes application writes.
- Provider credentials come from process configuration. Provider SDKs load lazily.


## Cultural preservation and recommendations

- Preserve source transcripts independently from generated summaries and extracted claims. Require consent and provenance metadata. New extracted records are unverified until reviewed.
- Use caller-supplied catalogs and content embeddings for recommendations. Apply supplied availability, location, audience, participant, and budget constraints before ranking. Do not add collaborative filtering without adequate consented interaction data.
- Train predictive models only on supplied datasets. Never claim metrics for missing data. Document schemas and evaluation limitations.


## Incremental speech and provider coverage

- Streaming interfaces consume caller-owned PCM iterables and yield timestamped partial/final results. Do not add microphone, transport, or web server ownership to this package.
- Keep provider-specific language capabilities explicit. Route unsupported translation pairs only through a caller-configured provider and disclose that provider coverage must be verified. Never claim universal language support or real-time deadlines without measurement.
