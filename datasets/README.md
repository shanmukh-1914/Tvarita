# Datasets

Reserved for local AI development datasets. Dataset contents are ignored by Git. For each future dataset, record its source, usage rights, attribution, version, and any access restrictions before ingestion.

## Retrieval records

Pass an iterable of `ArtRecord` objects or provide the example script with a UTF-8 JSON array of objects.

- `artwork_id` and `title` are required nonempty strings. Artwork IDs must be unique within the index.
- `description` is optional source text. Title and description are embedded for retrieval.
- `image_path` is optional. The example resolves relative paths against the JSON file's directory. Records without images remain searchable as text.
- `metadata` is an optional object of scalar values such as category, language, artist, rights, or source. Supply only metadata present in your records.

## ViT training manifest

Supply a UTF-8 CSV with headers `image_path,label,artwork_id` and one row per photo. Paths are absolute or relative to `--image-root`, which defaults to the manifest directory. Each label needs at least three distinct artworks and at least two labels are required for training.

Use one canonical `artwork_id` for every photo, crop, or reproduction of the same artwork. Each ID must have one consistent label. Reconcile near-duplicates and alternate identifiers before training. The splitter keeps IDs intact, stratifies by label, and rejects identical decoded pixels assigned to different IDs. Group isolation depends on the accuracy of supplied IDs.


## Cultural knowledge inputs

Supply an original transcript and metadata containing `source_id` and explicit `consent` (`granted`, `restricted`, `withdrawn`, or `unknown`). Withdrawn or unknown consent is rejected. Keep source recordings and transcripts under the consent and access restrictions recorded by the data steward. Generated summaries and extracted records remain separate from the transcript and start unverified. Record source provenance, transcript language, generated language, consent scope, reviewer, and verification status. Do not publish restricted records. Model extraction is a draft, not a cultural authority.

## Predictive ML CSVs

Training functions accept a real Pandas DataFrame or CSV path. Demand training needs a numeric `demand` target and at least one feature column. Use time-based splits for deployment evaluation where future prediction is intended. Other task schemas are exposed by `tvarita_ai_engine.prediction.SCHEMAS`; the starter package does not train them without suitable real labels and evaluation designs. Feedback needs human-labeled text and language. Income needs dated artisan outcomes and `artisan_id`. Audience segmentation needs participant attributes and interaction counts with consent. Engagement needs historical outcomes and publication attributes. Transaction anomaly detection requires legitimate transaction records and analyst-reviewed labels for evaluating alerts. Remove direct identifiers unless necessary and authorized. Include source, collection period, units, missing-value meanings, consent, and train/test assignment in dataset documentation. No sample dataset or performance figure is supplied.
