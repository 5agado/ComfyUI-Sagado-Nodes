import hashlib
import json
import os

import folder_paths
import numpy as np
import torch
from PIL import Image, ImageOps, ImageSequence

VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def parse_crop_data(crop_data):
    """Parse JSON crop_data string into (x, y, width, height). Empty/invalid returns full image."""
    if not crop_data or not isinstance(crop_data, str):
        return 0, 0, 0, 0
    try:
        data = json.loads(crop_data)
    except (ValueError, TypeError):
        return 0, 0, 0, 0
    if not isinstance(data, dict):
        return 0, 0, 0, 0
    return (
        int(round(float(data.get("x", 0) or 0))),
        int(round(float(data.get("y", 0) or 0))),
        int(round(float(data.get("width", 0) or 0))),
        int(round(float(data.get("height", 0) or 0))),
    )


def compute_crop_box(img_width, img_height, crop_x, crop_y, crop_width, crop_height):
    """Return a clamped PIL crop box (x1, y1, x2, y2) with at least 1x1 dimensions."""
    x1 = max(0, min(int(crop_x), img_width - 1))
    y1 = max(0, min(int(crop_y), img_height - 1))

    w = int(crop_width)
    h = int(crop_height)

    if w <= 0:
        w = img_width - x1
    else:
        w = max(1, min(w, img_width - x1))

    if h <= 0:
        h = img_height - y1
    else:
        h = max(1, min(h, img_height - y1))

    return x1, y1, x1 + w, y1 + h


class LoadImageCrop:
    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = []
        if os.path.isdir(input_dir):
            files = [
                f for f in os.listdir(input_dir)
                if os.path.isfile(os.path.join(input_dir, f))
            ]
            if hasattr(folder_paths, "filter_files_content_types"):
                files = folder_paths.filter_files_content_types(files, ["image"])
            else:
                files = [
                    f for f in files
                    if os.path.splitext(f)[1].lower() in VALID_IMAGE_EXTENSIONS
                ]
        return {
            "required": {
                "image": (sorted(files), {"image_upload": True}),
            },
            "optional": {
                "crop_data": ("STRING", {"default": ""}),
            },
        }

    CATEGORY = "Sagado-Nodes"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("IMAGE", "MASK")
    FUNCTION = "load_image"
    DESCRIPTION = "Load an image from the input directory and crop it using an interactive rectangular selection."

    def load_image(self, image, crop_data=""):
        image_path = folder_paths.get_annotated_filepath(image)
        crop_x, crop_y, crop_width, crop_height = parse_crop_data(crop_data)

        output_images = []
        output_masks = []
        w, h = None, None
        excluded_formats = {"MPO"}

        with Image.open(image_path) as img:
            img_format = img.format
            for frame in ImageSequence.Iterator(img):
                frame = ImageOps.exif_transpose(frame)

                if frame.mode == "I":
                    frame = frame.point(lambda p: p * (1 / 255))

                rgb = frame.convert("RGB")
                if len(output_images) == 0:
                    w, h = rgb.size
                if rgb.size[0] != w or rgb.size[1] != h:
                    continue

                crop_box = compute_crop_box(w, h, crop_x, crop_y, crop_width, crop_height)
                crop_w = crop_box[2] - crop_box[0]
                crop_h = crop_box[3] - crop_box[1]

                cropped_rgb = rgb.crop(crop_box)
                image_np = np.array(cropped_rgb).astype(np.float32) / 255.0
                image_tensor = torch.from_numpy(image_np)[None,]

                if "A" in frame.getbands():
                    alpha = frame.getchannel("A").crop(crop_box)
                    mask = 1.0 - torch.from_numpy(np.array(alpha).astype(np.float32) / 255.0)
                elif frame.mode == "P" and "transparency" in frame.info:
                    alpha = frame.convert("RGBA").getchannel("A").crop(crop_box)
                    mask = 1.0 - torch.from_numpy(np.array(alpha).astype(np.float32) / 255.0)
                else:
                    mask = torch.zeros((crop_h, crop_w), dtype=torch.float32, device="cpu")

                output_images.append(image_tensor)
                output_masks.append(mask.unsqueeze(0))

                if img_format in excluded_formats:
                    break

        if len(output_images) > 1:
            output_image = torch.cat(output_images, dim=0)
            output_mask = torch.cat(output_masks, dim=0)
        else:
            output_image = output_images[0]
            output_mask = output_masks[0]

        return (output_image, output_mask)

    @classmethod
    def IS_CHANGED(cls, image, crop_data=""):
        image_path = folder_paths.get_annotated_filepath(image)
        m = hashlib.sha256()
        with open(image_path, "rb") as f:
            m.update(f.read())
        m.update(f":{crop_data or ''}".encode("utf-8"))
        return m.digest().hex()

    @classmethod
    def VALIDATE_INPUTS(cls, image, crop_data=""):
        if not folder_paths.exists_annotated_filepath(image):
            return f"Invalid image file: {image}"
        return True
