import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from tvarita_ai_engine import ModelConfig, ModelKey, ModelRegistry


class ModelConfigTests(unittest.TestCase):
    def test_safe_defaults(self):
        with patch.dict(os.environ, clear=True):
            self.assertEqual(ModelConfig.from_env(), ModelConfig())
        self.assertEqual(ModelConfig().device, "cpu")
        self.assertFalse(ModelConfig().allow_downloads)

    def test_environment_overrides(self):
        settings = {
            "TVARITA_DEVICE": "CUDA",
            "TVARITA_ALLOW_DOWNLOADS": "true",
            "TVARITA_MODEL_CACHE_DIR": "models",
        }
        with patch.dict(os.environ, settings, clear=True):
            self.assertEqual(
                ModelConfig.from_env(),
                ModelConfig(device="cuda", cache_dir=Path("models").resolve(), allow_downloads=True),
            )

    def test_rejects_invalid_settings(self):
        for key in ("TVARITA_DEVICE", "TVARITA_ALLOW_DOWNLOADS"):
            with self.subTest(key=key), patch.dict(os.environ, {key: "invalid"}, clear=True):
                with self.assertRaisesRegex(ValueError, key):
                    ModelConfig.from_env()


class ModelRegistryTests(unittest.TestCase):
    def test_loads_once_across_threads_and_separates_configurations(self):
        registry = ModelRegistry()
        model = object()
        loader = Mock(return_value=model)
        key = ModelKey("example")
        loader.assert_not_called()

        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(lambda _: registry.get_or_load(key, loader), range(8)))

        self.assertTrue(all(result is model for result in results))
        loader.assert_called_once_with(key.config)
        separate_key = ModelKey("example", ModelConfig(device="cuda"))
        separate_model = object()
        self.assertIs(registry.get_or_load(separate_key, lambda _: separate_model), separate_model)

    def test_failed_load_can_be_retried(self):
        registry = ModelRegistry()
        key = ModelKey("example")
        model = object()
        loader = Mock(side_effect=[RuntimeError("unavailable"), model])

        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            registry.get_or_load(key, loader)

        self.assertIs(registry.get_or_load(key, loader), model)
