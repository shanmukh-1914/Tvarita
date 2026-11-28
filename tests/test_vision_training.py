import importlib.util
import tempfile
import unittest
from pathlib import Path

from tvarita_ai_engine.vision.training import TrainingImage, read_manifest, split_artworks


@unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is an optional development dependency")
class SplitTests(unittest.TestCase):
    def test_stratification_and_group_isolation(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.csv"
            lines = ["image_path,label,artwork_id"]
            for group in range(6):
                for photo in range(2):
                    name = f"{group}-{photo}.png"
                    Image.new("RGB", (4, 4), (group, photo, 0)).save(root / name)
                    lines.append(f"{name},{group // 3},{group}")
            manifest.write_text("\n".join(lines), encoding="utf-8")
            rows = read_manifest(manifest)
            splits = split_artworks(rows)
            ids = []
            for split in splits:
                self.assertEqual({row.label for row in split}, {"0", "1"})
                self.assertEqual(len(split), 4)
                ids.append({row.artwork_id for row in split})
            self.assertEqual(len(set.union(*ids)), sum(map(len, ids)))
            self.assertEqual(splits, split_artworks(rows))
            with self.assertRaisesRegex(ValueError, "Duplicate image pixels"):
                split_artworks(rows + [TrainingImage(rows[0].path, rows[0].label, "alias")])
