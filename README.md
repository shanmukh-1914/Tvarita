# Tvarita AI Engine

An independent Python AI/ML package for Tvarita Arts Collective. The implemented vision and search modules identify artwork candidates and retrieve caller-supplied cultural records.

## Development setup

With Python 3.11 or later, run:

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

The base install has no third-party runtime dependencies. Optional extras are `vision`, `semantic`, `vector`, `speech`, `language`, and `ml`. Install an extra when its adapter is needed, for example `python -m pip install -e ".[vision]"`.

## Integration

```python
from tvarita_ai_engine import ModelConfig, ModelKey, model_registry

config = ModelConfig.from_env()
key = ModelKey("example/local-model", config)
# In a future adapter, call model_registry.get_or_load(key, factory),
# where factory receives config and returns the initialized model.
```

Importing the package loads no models. Settings default to CPU and disallow downloads. Set process variables listed in `.env.example` or pass a `ModelConfig` directly. The package does not read dotenv files automatically. Future adapters must use these settings when initializing their providers.

## Artwork identification and search

Install with `python -m pip install -e ".[vision,semantic,vector]"`.

```python
from tvarita_ai_engine.search import ArtRecord, build_art_index
from tvarita_ai_engine.vision import ArtIdentifier

identifier = ArtIdentifier()
identification = identifier.identify_art(image_path, top_k=3)
embedding = identifier.embed_image(image_path)

index = build_art_index(records)  # Iterable of ArtRecord objects
similar = index.search_by_image(image_path, top_k=5)
images = index.search_by_text("painted textile", top_k=5)
captions = index.search_text_by_image(image_path, top_k=5)
matches = index.semantic_search("चित्रकला", filters={"language": "en"}, top_k=5)
record = index.get_artwork(artwork_id)
```

`ArtIdentifier(prompts=...)` takes a mapping of category names to sequences of descriptive prompts. Extend `DEFAULT_PROMPTS` or supply your own catalog. Classes are ranked by cosine similarity to normalized prompt prototypes. Optional `min_similarity` and `min_margin` cutoffs return the configured `unknown_label` while still returning ranked candidates. With both cutoffs unset, the classifier always returns its highest-ranked candidate. Choose cutoffs using representative labeled and out-of-catalog validation examples. Scores are uncalibrated similarities.

`ClipEncoder.embed_text()` returns a text vector in the same space as `embed_image()`. Multilingual semantic retrieval uses a separate E5 space and can match query and record text in different languages. Metadata filters require exact values and all supplied keys. Hybrid ranking blends E5 cosine similarity and query-term coverage with configurable `lexical_weight`. Each hit includes its source record, cosine similarity, and ranking score. Rebuild the in-memory FAISS index when the records change.

Default models are CLIP ViT-B/32 and multilingual E5-small. Preparing model files and evaluating performance on your collection are required for deployment decisions. Use cached models or pass local model paths through `ClipEncoder` and `E5Encoder`. Downloads remain disabled unless explicitly enabled using `ModelConfig` or `TVARITA_ALLOW_DOWNLOADS=true`. CPU is the default. Use `TVARITA_DEVICE=cuda` with a CUDA-enabled PyTorch installation for model inference. FAISS runs on CPU. For model details, see [CLIP](https://huggingface.co/openai/clip-vit-base-patch32), [multilingual E5-small](https://huggingface.co/intfloat/multilingual-e5-small), and [FAISS index metrics](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances).

Run `python examples/art_inference.py PATH_TO_IMAGE --records PATH_TO_RECORDS --query "चित्रकला"`. The records and query arguments are optional. See [dataset formats](datasets/README.md) for inputs.

## Optional ViT transfer learning

Install with `python -m pip install -e ".[training]"`. Run `python scripts/train_vit.py PATH_TO_MANIFEST artifacts/vit --image-root PATH_TO_IMAGES --model PATH_TO_LOCAL_VIT`. The script freezes the pretrained ViT backbone and trains a new linear head. Brightness augmentation applies only to training images. It selects a checkpoint on validation macro F1, evaluates it on the held-out test set, and writes the backbone, processor, `classifier.pt`, and `metrics.json`. Metrics include accuracy, macro precision, recall, F1, and the confusion matrix with label order. Reported metrics are per image. The split audit lists artwork IDs by partition.

## Module map

- `vision` covers Indian folk and tribal art identification, artwork classification, and image similarity.
- `search` covers multilingual semantic search.
- `speech` covers speech-to-text and text-to-speech.
- `language` covers Indian-language translation and language detection.
- `conversation` covers LLM conversation, four role-specific agents, and retrieval-augmented generation.
- `knowledge` covers cultural knowledge extraction and preservation.
- `recommendations` covers artist and workshop recommendations.
- `prediction` covers predictive machine learning.

Application integration is through Python imports. See `STATE.md` for the current phase.


## Speech and multilingual NLP

Install with `python -m pip install -e ".[speech,language]"`. `SpeechPipeline` lazily loads Faster-Whisper (default `small`), detects spoken language, accepts an ISO language override, applies VAD and chunks long recordings. It returns original text and segment timestamps. File paths use Whisper audio decoding. File-like input uses SoundFile, converts to mono and peak-normalizes a temporary WAV. `LanguagePipeline` uses fastText identification and lazily loads IndicTrans2 only for requested translation. A configured provider can implement `translate(text, source_language, target_language)`. A synthesis adapter implements `synthesize(text, language, speed)` and returns audio bytes or a readable local path. Bhashini and IndicConformer remain extension points and are not enabled services. Model downloads require explicit opt-in.

`SpeechResult` contains source transcription, detected language, segments, provider, optional translation, errors and warnings. `process_voice_input` translates to a different preferred language when configured. Pass regional names unchanged unless your provider has an evaluated glossary. Capabilities are listed in `tvarita_ai_engine.language.LANGUAGE_CAPABILITIES`, with provider language sets supplied at configuration time.

Run `python examples/voice_input.py RECORDING.wav --language te`. Optional synthesis uses `--response "..." --response-language te` and requires a configured synthesis adapter in the calling Python application.
