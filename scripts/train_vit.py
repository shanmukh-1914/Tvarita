"""Train an optional ViT artwork classifier on a supplied CSV manifest."""

import argparse
import json
from pathlib import Path

from tvarita_ai_engine.vision.training import read_manifest, train_vit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path, help="New directory for the checkpoint")
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--model", default="google/vit-base-patch16-224-in21k")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output_dir must be a new directory")
    results = train_vit(
        read_manifest(args.manifest, args.image_root),
        args.output_dir, model_id=args.model, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate, seed=args.seed,
    )
    print(json.dumps({key: results[key] for key in ("best_epoch", "validation", "test")}, indent=2))


if __name__ == "__main__":
    main()
