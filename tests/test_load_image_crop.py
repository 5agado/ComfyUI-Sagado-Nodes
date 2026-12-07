import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image


class _FakeTensor:
    def __init__(self, array):
        self._arr = np.asarray(array, dtype=np.float32)

    @property
    def shape(self):
        return self._arr.shape

    def numpy(self):
        return self._arr

    def item(self):
        return self._arr.item()

    def unsqueeze(self, dim):
        return _FakeTensor(np.expand_dims(self._arr, axis=dim))

    def __getitem__(self, item):
        return _FakeTensor(self._arr[item])

    def __rsub__(self, other):
        return _FakeTensor(other - self._arr)


def _make_fake_torch():
    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)
    fake_torch.zeros = lambda shape, dtype=np.float32, device="cpu": _FakeTensor(np.zeros(shape, dtype=dtype))
    fake_torch.cat = lambda tensors, dim=0: _FakeTensor(np.concatenate([t._arr for t in tensors], axis=dim))
    return fake_torch


class LoadImageCropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.input_dir = cls.temp_dir.name

        folder_paths = types.ModuleType("folder_paths")
        folder_paths.get_input_directory = lambda: cls.input_dir
        folder_paths.get_annotated_filepath = lambda name: os.path.join(cls.input_dir, name)
        folder_paths.exists_annotated_filepath = lambda name: os.path.isfile(os.path.join(cls.input_dir, name))
        folder_paths.filter_files_content_types = lambda files, types_: [
            f for f in files if os.path.splitext(f)[1].lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ]
        cls.folder_paths = folder_paths

        path = Path(__file__).resolve().parents[1] / "nodes" / "load_image_crop.py"
        spec = importlib.util.spec_from_file_location("load_image_crop_under_test", path)
        cls.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"folder_paths": folder_paths, "torch": _make_fake_torch()}):
            spec.loader.exec_module(cls.module)

        # Create a 4x4 RGBA test image with distinct quadrants:
        # Top-left (0..2, 0..2): red, alpha 255
        # Top-right (2..4, 0..2): green, alpha 128
        # Bottom-left (0..2, 2..4): blue, alpha 0
        # Bottom-right (2..4, 2..4): white, alpha 255
        arr = np.zeros((4, 4, 4), dtype=np.uint8)
        arr[0:2, 0:2] = [255, 0, 0, 255]
        arr[0:2, 2:4] = [0, 255, 0, 128]
        arr[2:4, 0:2] = [0, 0, 255, 0]
        arr[2:4, 2:4] = [255, 255, 255, 255]
        cls.rgba_name = "quadrants.png"
        Image.fromarray(arr, mode="RGBA").save(os.path.join(cls.input_dir, cls.rgba_name))

        # Create an RGB image without alpha
        rgb_arr = np.full((6, 8, 3), [10, 20, 30], dtype=np.uint8)
        cls.rgb_name = "plain.jpg"
        Image.fromarray(rgb_arr, mode="RGB").save(os.path.join(cls.input_dir, cls.rgb_name))

        # Create a non-image file to verify filtering
        Path(cls.input_dir, "notes.txt").write_text("not an image", encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_input_types_lists_sorted_images_with_image_upload(self):
        input_types = self.module.LoadImageCrop.INPUT_TYPES()
        self.assertEqual(
            input_types["required"],
            {"image": ([self.rgb_name, self.rgba_name], {"image_upload": True})},
        )
        self.assertEqual(input_types["optional"], {"crop_data": ("STRING", {"default": ""})})

    def test_default_empty_crop_returns_full_image_and_mask(self):
        node = self.module.LoadImageCrop()
        img, mask = node.load_image(self.rgba_name)
        self.assertEqual(tuple(img.shape), (1, 4, 4, 3))
        self.assertEqual(tuple(mask.shape), (1, 4, 4))

        # Invalid JSON also falls back to full image
        img_bad, mask_bad = node.load_image(self.rgba_name, crop_data="not-json")
        self.assertEqual(tuple(img_bad.shape), (1, 4, 4, 3))
        self.assertEqual(tuple(mask_bad.shape), (1, 4, 4))

        rgb_img, rgb_mask = node.load_image(self.rgb_name)
        self.assertEqual(tuple(rgb_img.shape), (1, 6, 8, 3))
        self.assertEqual(tuple(rgb_mask.shape), (1, 6, 8))
        self.assertTrue(np.all(rgb_mask.numpy() == 0))

    def test_crop_returns_exact_region_for_image_and_alpha_mask(self):
        node = self.module.LoadImageCrop()
        # Crop top-right green quadrant: x=2, y=0, w=2, h=2
        crop_tr = json.dumps({"x": 2, "y": 0, "width": 2, "height": 2})
        img, mask = node.load_image(self.rgba_name, crop_data=crop_tr)
        self.assertEqual(tuple(img.shape), (1, 2, 2, 3))
        self.assertEqual(tuple(mask.shape), (1, 2, 2))
        np.testing.assert_allclose(img[0, 0, 0].numpy(), [0.0, 1.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(mask[0, 0, 0].item(), 1.0 - 128.0 / 255.0, atol=1e-5)

        # Crop bottom-left blue quadrant: x=0, y=2, w=2, h=2 (alpha=0 -> mask=1.0)
        crop_bl = json.dumps({"x": 0, "y": 2, "width": 2, "height": 2})
        img2, mask2 = node.load_image(self.rgba_name, crop_data=crop_bl)
        np.testing.assert_allclose(img2[0, 1, 1].numpy(), [0.0, 0.0, 1.0], atol=1e-5)
        np.testing.assert_allclose(mask2[0, 1, 1].item(), 1.0, atol=1e-5)

    def test_crop_box_clamps_out_of_bounds_and_preserves_minimum_size(self):
        compute = self.module.compute_crop_box
        self.assertEqual(compute(100, 80, 0, 0, 0, 0), (0, 0, 100, 80))
        self.assertEqual(compute(100, 80, 20, 10, 0, 0), (20, 10, 100, 80))
        self.assertEqual(compute(100, 80, 90, 70, 50, 50), (90, 70, 100, 80))
        self.assertEqual(compute(100, 80, 500, 500, 10, 10), (99, 79, 100, 80))
        self.assertEqual(compute(100, 80, -10, -5, 30, 20), (0, 0, 30, 20))

    def test_is_changed_tracks_crop_and_file_changes(self):
        cls = self.module.LoadImageCrop
        h1 = cls.IS_CHANGED(self.rgba_name, "")
        h2 = cls.IS_CHANGED(self.rgba_name, "")
        h3 = cls.IS_CHANGED(self.rgba_name, json.dumps({"x": 1, "y": 0, "width": 3, "height": 4}))
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)

    def test_validate_inputs(self):
        cls = self.module.LoadImageCrop
        self.assertIs(cls.VALIDATE_INPUTS(self.rgba_name), True)
        self.assertIsInstance(cls.VALIDATE_INPUTS("does_not_exist.png"), str)


if __name__ == "__main__":
    unittest.main()
