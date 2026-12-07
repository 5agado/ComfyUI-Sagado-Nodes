import importlib.util
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


class _FakeTensor:
    def __init__(self, array):
        self._arr = np.asarray(array, dtype=np.float32)

    def float(self):
        return _FakeTensor(self._arr.astype(np.float32))

    def __mul__(self, other):
        return _FakeTensor(self._arr * other)

    def numpy(self):
        return self._arr


class LatentLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "nodes" / "nodes.py"
        spec = importlib.util.spec_from_file_location("nodes_latent_under_test", path)
        cls.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {
            "torch": types.ModuleType("torch"),
            "comfy": types.ModuleType("comfy"),
        }):
            spec.loader.exec_module(cls.module)

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.file_payloads = {}

        # Create sample .latent files and a non-latent file
        for name, versioned, val in [
            ("a_first.latent", True, 2.0),
            ("b_second.latent", False, 0.18215),
            ("pref_c.latent", True, 5.0),
        ]:
            p = self.root / name
            p.write_bytes(f"dummy-{name}".encode("utf-8"))
            payload = {"latent_tensor": _FakeTensor(np.full((1, 4, 2, 2), val, dtype=np.float32))}
            if versioned:
                payload["latent_format_version_0"] = _FakeTensor(np.array([0.0]))
            self.file_payloads[str(p)] = payload

        (self.root / "ignored.txt").write_text("not a latent", encoding="utf-8")

        self.safetensors_mod = types.ModuleType("safetensors")
        self.safetensors_torch = types.ModuleType("safetensors.torch")
        self.safetensors_torch.load_file = lambda fp, device="cpu": self.file_payloads[str(fp)]
        self.safetensors_mod.torch = self.safetensors_torch

        self.folder_paths = types.ModuleType("folder_paths")
        self.folder_paths.get_input_directory = lambda: str(self.root)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _patched_modules(self):
        return patch.dict(sys.modules, {
            "safetensors": self.safetensors_mod,
            "safetensors.torch": self.safetensors_torch,
            "folder_paths": self.folder_paths,
        })

    def test_loads_versioned_and_legacy_latents_with_sorting_and_prefix(self):
        node = self.module.LatentLoaderNode()
        with self._patched_modules():
            # Index 0 sorted by name -> a_first.latent (version_0 -> multiplier 1.0)
            samples, fp = node.load_latent(str(self.root), file_idx=0, sort_by="name")
            self.assertTrue(fp.endswith("a_first.latent"))
            np.testing.assert_allclose(samples["samples"].numpy(), 2.0, atol=1e-5)

            # Index 1 sorted by name -> b_second.latent (legacy -> multiplied by 1 / 0.18215 -> 1.0)
            samples2, fp2 = node.load_latent(str(self.root), file_idx=1, sort_by="name")
            self.assertTrue(fp2.endswith("b_second.latent"))
            np.testing.assert_allclose(samples2["samples"].numpy(), 1.0, atol=1e-5)

            # Reverse + prefix filtering -> pref_c.latent
            samples3, fp3 = node.load_latent(str(self.root), file_idx=0, sort_by="name", reverse=True, prefix="pref_")
            self.assertTrue(fp3.endswith("pref_c.latent"))
            np.testing.assert_allclose(samples3["samples"].numpy(), 5.0, atol=1e-5)

    def test_empty_folder_path_defaults_to_input_directory(self):
        node = self.module.LatentLoaderNode()
        with self._patched_modules():
            samples, fp = node.load_latent("", file_idx=0, sort_by="name")
            self.assertTrue(fp.endswith("a_first.latent"))
            np.testing.assert_allclose(samples["samples"].numpy(), 2.0, atol=1e-5)

    def test_is_changed_tracks_selection_and_file_content(self):
        cls = self.module.LatentLoaderNode
        with self._patched_modules():
            h1 = cls.IS_CHANGED(str(self.root), file_idx=0, sort_by="name")
            h2 = cls.IS_CHANGED(str(self.root), file_idx=0, sort_by="name")
            h3 = cls.IS_CHANGED(str(self.root), file_idx=1, sort_by="name")
            self.assertEqual(h1, h2)
            self.assertNotEqual(h1, h3)

            # Updating file contents invalidates hash
            (self.root / "a_first.latent").write_bytes(b"updated-bytes")
            h4 = cls.IS_CHANGED(str(self.root), file_idx=0, sort_by="name")
            self.assertNotEqual(h1, h4)

            # Invalid folder returns NaN instead of raising
            self.assertTrue(math.isnan(cls.IS_CHANGED("/nonexistent/path/for/test")))


if __name__ == "__main__":
    unittest.main()
