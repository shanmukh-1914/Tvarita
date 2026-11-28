"""Identify a local image and optionally query caller-supplied records."""

import argparse
import json
from pathlib import Path

from tvarita_ai_engine.search import ArtRecord, build_art_index
from tvarita_ai_engine.vision import ArtIdentifier, ClipEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--records", type=Path, help="JSON array of artwork records")
    parser.add_argument("--query", help="Text query for multilingual semantic retrieval")
    parser.add_argument("--visual-query", help="CLIP text query for matching images")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--min-similarity", type=float)
    parser.add_argument("--min-margin", type=float)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if (args.query or args.visual_query) and not args.records:
        parser.error("Search queries require --records")
    clip = ClipEncoder(args.clip_model)
    identifier = ArtIdentifier(
        clip, min_similarity=args.min_similarity, min_margin=args.min_margin,
    )
    prediction = identifier.identify_art(args.image, args.top_k)
    print(prediction.label)
    for candidate in prediction.predictions:
        print(f"  {candidate.label}: cosine {candidate.similarity:.4f}")

    if args.records:
        data = json.loads(args.records.read_text(encoding="utf-8"))
        records = []
        for record in data:
            if record.get("image_path") is not None:
                record["image_path"] = args.records.parent / record["image_path"]
            records.append(ArtRecord(**record))
        index = build_art_index(records, clip=clip)
        queries = {
            "Similar images": index.search_by_image(args.image, args.top_k),
            "Matching record text": index.search_text_by_image(args.image, args.top_k),
        }
        if args.query:
            queries["Multilingual records"] = index.semantic_search(args.query, top_k=args.top_k)
        if args.visual_query:
            queries["Images matching text"] = index.search_by_text(args.visual_query, args.top_k)
        for name, hits in queries.items():
            print(name)
            for hit in hits:
                print(f"  {hit.record.artwork_id} {hit.record.title}: {hit.ranking_score:.4f}")


if __name__ == "__main__":
    main()
