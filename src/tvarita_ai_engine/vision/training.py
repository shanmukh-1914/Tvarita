"""Optional ViT transfer learning with artwork-level holdouts."""

import csv
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..config import ModelConfig
from .embeddings import load_rgb, pretrained_options


@dataclass(frozen=True)
class TrainingImage:
    path: Path
    label: str
    artwork_id: str


def read_manifest(manifest: Path, image_root: Path | None = None) -> list[TrainingImage]:
    root = image_root if image_root is not None else manifest.parent
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"image_path", "label", "artwork_id"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Manifest requires image_path, label, and artwork_id columns")
        rows = []
        for row in reader:
            values = {name: (row[name] or "").strip() for name in required}
            if not all(values.values()):
                raise ValueError(f"Missing training field on CSV line {reader.line_num}")
            rows.append(TrainingImage(
                root / values["image_path"], values["label"], values["artwork_id"],
            ))
    if not rows:
        raise ValueError("Training manifest is empty")
    return rows


def split_artworks(
    rows: list[TrainingImage], *, validation_fraction: float = 0.15,
    test_fraction: float = 0.15, seed: int = 42,
) -> tuple[list[TrainingImage], list[TrainingImage], list[TrainingImage]]:
    """Stratify by class at the artwork level, keeping each group intact."""
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1
            and validation_fraction + test_fraction < 1):
        raise ValueError("Validation and test fractions must be positive and sum to less than 1")
    groups = defaultdict(list)
    fingerprints = {}
    for row in rows:
        # Pixel hashes also catch exact decoded duplicates stored in different formats.
        image = load_rgb(row.path)
        digest = hashlib.sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).digest()
        previous = fingerprints.setdefault(digest, row.artwork_id)
        if previous != row.artwork_id:
            raise ValueError(f"Duplicate image pixels assigned to different artwork IDs: {row.path}")
        groups[row.artwork_id].append(row)

    classes = defaultdict(list)
    for artwork_id, photos in sorted(groups.items()):
        labels = {photo.label for photo in photos}
        if len(labels) != 1:
            raise ValueError(f"Artwork {artwork_id} has inconsistent labels")
        classes[photos[0].label].append(photos)

    if len(classes) < 2:
        raise ValueError("Training requires at least two labels")
    rng = random.Random(seed)
    train, validation, test = [], [], []
    for label, artworks in sorted(classes.items()):
        count = len(artworks)
        val_count = max(1, round(count * validation_fraction))
        test_count = max(1, round(count * test_fraction))
        if val_count + test_count >= count:
            raise ValueError(f"Label {label} needs more distinct artworks for three splits")
        rng.shuffle(artworks)
        cutoff = val_count + test_count
        validation.extend(photo for group in artworks[:val_count] for photo in group)
        test.extend(photo for group in artworks[val_count:cutoff] for photo in group)
        train.extend(photo for group in artworks[cutoff:] for photo in group)
    return train, validation, test


def _metrics(expected, predicted, labels):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    indices = list(range(len(labels)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, predicted, labels=indices, average="macro", zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "labels": labels,
        "confusion_matrix": confusion_matrix(expected, predicted, labels=indices).tolist(),
    }


def train_vit(
    rows: list[TrainingImage], output_dir: Path, *,
    model_id: str = "google/vit-base-patch16-224-in21k",
    config: ModelConfig | None = None, epochs: int = 3, batch_size: int = 8,
    learning_rate: float = 0.001, seed: int = 42,
) -> dict:
    """Train only a fresh classifier head on a pretrained ViT backbone."""
    if epochs < 1 or batch_size < 1 or not learning_rate > 0:
        raise ValueError("Epochs, batch size, and learning rate must be positive")
    import torch
    from PIL import ImageEnhance
    from torch.utils.data import DataLoader
    from transformers import AutoImageProcessor, ViTModel

    config = config if config is not None else ModelConfig.from_env()
    train, validation, test = split_artworks(rows, seed=seed)
    labels = sorted({row.label for row in train})
    label_ids = {label: index for index, label in enumerate(labels)}
    random.seed(seed)
    torch.manual_seed(seed)
    options = pretrained_options(config)
    processor = AutoImageProcessor.from_pretrained(model_id, **options)
    backbone = ViTModel.from_pretrained(model_id, add_pooling_layer=False, **options)
    backbone = backbone.to(config.device).eval().requires_grad_(False)
    head = torch.nn.Linear(backbone.config.hidden_size, len(labels)).to(config.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()

    def collate(batch, augment=False):
        images = [load_rgb(row.path) for row in batch]
        if augment:
            images = [
                ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
                for image in images
            ]
        pixels = processor(images=images, return_tensors="pt").pixel_values.to(config.device)
        targets = torch.tensor([label_ids[row.label] for row in batch], device=config.device)
        return pixels, targets

    def evaluate(dataset):
        head.eval()
        expected, predicted = [], []
        with torch.no_grad():
            for pixels, targets in DataLoader(dataset, batch_size=batch_size, collate_fn=collate):
                features = backbone(pixel_values=pixels).last_hidden_state[:, 0]
                expected.extend(targets.tolist())
                predicted.extend(head(features).argmax(dim=1).tolist())
        return _metrics(expected, predicted, labels)

    loader = DataLoader(
        train, batch_size=batch_size, shuffle=True,
        collate_fn=lambda batch: collate(batch, augment=True),
        generator=torch.Generator().manual_seed(seed),
    )
    best_metrics = None
    for epoch in range(1, epochs + 1):
        head.train()
        for pixels, targets in loader:
            with torch.no_grad():
                features = backbone(pixel_values=pixels).last_hidden_state[:, 0]
            optimizer.zero_grad()
            loss_fn(head(features), targets).backward()
            optimizer.step()
        metrics = evaluate(validation)
        if best_metrics is None or metrics["f1_macro"] > best_metrics["f1_macro"]:
            best_metrics = metrics
            best_epoch = epoch
            best_head = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}

    head.load_state_dict(best_head)
    results = {
        "best_epoch": best_epoch,
        "seed": seed,
        "validation": best_metrics,
        "test": evaluate(test),
        "artwork_ids": {
            name: sorted({row.artwork_id for row in split})
            for name, split in (("train", train), ("validation", validation), ("test", test))
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    backbone.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    torch.save({"classifier": best_head, "labels": labels}, output_dir / "classifier.pt")
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
