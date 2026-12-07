import hashlib
import sys
import subprocess
import tempfile
import json
import re
import numpy as np
from pathlib import Path
import torch
from PIL import Image, ImageOps
import comfy

MISSING = object()  # sentinel for unconnected optional lazy inputs


class ImageLoaderNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": ("STRING", {"default": ""}),
            },
            "optional": {
                "image_idx": ("INT", {"default": "0", "control_after_generate": True}),
                "random_idx": ("BOOLEAN", {"default": False}),
                "sort_by": ("STRING", {"default": "date", "choices": ["name", "date", "shuffle"]}),
                "reverse": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 42}),
                "prefix": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "image_path")
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "get_image"
    DESCRIPTION = "Util to load images from a folder"

    def get_image(self, folder_path, image_idx, random_idx, sort_by, reverse, seed, prefix=""):
        image_path = get_media(folder_path, image_idx, random_idx, seed, exts=["png", "jpg", "jpeg", "webp"],
                               sort_by=sort_by, reverse=reverse, prefix=prefix)
        if image_path:
            image, mask = load_image(image_path)
            return image, mask, image_path
        else:
            return None, None, image_path


class VideoLoaderNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": ("STRING", {"default": ""}),
            },
            "optional": {
                "video_idx": ("INT", {"default": "0", "control_after_generate": True}),
                "random_idx": ("BOOLEAN", {"default": False}),
                "sort_by": ("STRING", {"default": "date", "choices": ["name", "date", "shuffle"]}),
                "reverse": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 42}),
                "prefix": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "video_path")
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "get_video_path"
    DESCRIPTION = "Util to load videos from a folder"

    def get_video_path(self, folder_path, video_idx, random_idx, sort_by, reverse, seed, prefix=""):
        video_path = get_media(folder_path, video_idx, random_idx, seed, exts=["mp4", "mov", "avi", "mkv"],
                               sort_by=sort_by, reverse=reverse, prefix=prefix)

        if video_path:
            # TODO load videos
            #image, mask = load_image(image_path)
            return None, None, video_path
        else:
            return None, None, video_path


class GetNumFramesNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seconds": ("INT", {"default": 1, "min": 0, "max": 20}),
                "fps": ("INT", {"default": 16}),
            }
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("num_frames",)
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "get_num_frames"
    DESCRIPTION = "Get number of frames from seconds"

    def get_num_frames(self, seconds, fps):
        if seconds == 0:
            num_frames = 1
        else:
            num_frames = (seconds * fps) + 1
        return (num_frames,)


class GetResolutionNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_dimension": ("INT", {"default": 512, "step": 32}),
                "aspect_ratio": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.2}),
                "orientation": (["landscape", "portrait"], {"default": "portrait"}),
            }
        }

    RETURN_TYPES = ("INT","INT")
    RETURN_NAMES = ("width","height")
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "get_resolution"
    DESCRIPTION = "Get resolution from base dimension and aspect ratio"

    def get_resolution(self, base_dimension, aspect_ratio, orientation):
        if orientation == "landscape":
            height = base_dimension
            width = int(height * aspect_ratio)
        else:
            width = base_dimension
            height = int(width * aspect_ratio)
        return width, height


def load_image(image_path):
    i = Image.open(image_path)
    i = ImageOps.exif_transpose(i)
    width = i.size[0]
    height = i.size[1]

    image = i.convert("RGB")
    image = np.array(image).astype(np.float32) / 255.0
    image = torch.from_numpy(image)[None,]

    if 'A' in i.getbands():
        mask = np.array(i.getchannel('A')).astype(np.float32) / 255.0
        mask = 1. - torch.from_numpy(mask)
        if mask.shape != (height, width):
            mask = torch.nn.functional.interpolate(mask.unsqueeze(0).unsqueeze(0),
                                                   size=(height, width),
                                                   mode='bilinear',
                                                   align_corners=False).squeeze()
    else:
        mask = torch.zeros((height, width), dtype=torch.float32, device="cpu")
    return image, mask


def get_media(folder_path, media_idx, random_idx, seed, exts, sort_by="name", reverse=False, prefix=""):
    if not folder_path or not Path(folder_path).is_dir():
        raise ValueError(f"Invalid folder path: '{folder_path}'")
    media = []
    for ext in exts:
        media.extend(Path(folder_path).rglob(f"{prefix}*.{ext}"))
    if not media:
        raise ValueError(f"No files found in '{folder_path}' matching {exts} with prefix '{prefix}'")
    print(f"Found {len(media)} files in '{folder_path}' (exts={exts}, prefix='{prefix}')")

    np.random.seed(seed)
    if sort_by == 'shuffle':
        np.random.shuffle(media)
    elif sort_by == "date":
        media.sort(key=lambda p: p.stat().st_ctime)
    else:
        media.sort(key=lambda p: p.name.lower())

    if reverse:
        media.reverse()
    if random_idx:
        return str(media[np.random.choice(len(media))])
    if media_idx >= len(media):
        raise ValueError(f"Index {media_idx} out of range ({len(media)} files found)")
    return str(media[media_idx])


class TextLoaderNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": ("STRING", {"default": ""}),
            },
            "optional": {
                "file_idx": ("INT", {"default": 0, "control_after_generate": True}),
                "random_idx": ("BOOLEAN", {"default": False}),
                "sort_by": ("STRING", {"default": "date", "choices": ["name", "date", "shuffle"]}),
                "reverse": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 42}),
                "extension": (["all", "txt", "md", "json"], {"default": "all"}),
                "prefix": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "file_path")
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "load_text_file"
    DESCRIPTION = "Load text files (.txt, .md, .json) from a folder"

    def load_text_file(self, folder_path, file_idx, random_idx, sort_by, reverse, seed, extension="all", prefix=""):
        exts = ["txt", "md", "json"] if extension == "all" else [extension]
        file_path = get_media(folder_path, file_idx, random_idx, seed, exts=exts,
                              sort_by=sort_by, reverse=reverse, prefix=prefix)
        if file_path:
            try:
                text = Path(file_path).read_text(encoding="utf-8")
            except Exception as e:
                print(f"Error reading file {file_path}: {e}")
                raise e
            return text, str(file_path)
        return "", str(file_path)


class LatentLoaderNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": ("STRING", {"default": ""}),
            },
            "optional": {
                "file_idx": ("INT", {"default": 0, "min": 0, "control_after_generate": True}),
                "random_idx": ("BOOLEAN", {"default": False}),
                "sort_by": (["name", "date", "shuffle"], {"default": "date"}),
                "reverse": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 42}),
                "prefix": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "file_path")
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "load_latent"
    DESCRIPTION = "Load latent files (.latent) from a folder (defaults to ComfyUI input directory) with index, sorting, and prefix controls."

    @classmethod
    def _resolve_latent_path(cls, folder_path, file_idx, random_idx, sort_by, reverse, seed, prefix=""):
        target_dir = folder_path.strip() if isinstance(folder_path, str) else ""
        if not target_dir:
            import folder_paths
            target_dir = folder_paths.get_input_directory()
        return get_media(
            target_dir,
            file_idx,
            random_idx,
            seed,
            exts=["latent"],
            sort_by=sort_by,
            reverse=reverse,
            prefix=prefix,
        )

    def load_latent(self, folder_path="", file_idx=0, random_idx=False, sort_by="date", reverse=False, seed=42, prefix=""):
        import safetensors.torch

        file_path = self._resolve_latent_path(folder_path, file_idx, random_idx, sort_by, reverse, seed, prefix)
        latent = safetensors.torch.load_file(file_path, device="cpu")
        multiplier = 1.0
        if "latent_format_version_0" not in latent:
            multiplier = 1.0 / 0.18215
        samples = {"samples": latent["latent_tensor"].float() * multiplier}
        return samples, str(file_path)

    @classmethod
    def IS_CHANGED(cls, folder_path="", file_idx=0, random_idx=False, sort_by="date", reverse=False, seed=42, prefix=""):
        try:
            file_path = cls._resolve_latent_path(folder_path, file_idx, random_idx, sort_by, reverse, seed, prefix)
        except Exception:
            return float("NaN")
        m = hashlib.sha256()
        with open(file_path, "rb") as f:
            m.update(f.read())
        m.update(file_path.encode("utf-8"))
        return m.digest().hex()


class VideoThumbnailGridNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"default": ""}),
                "rows": ("INT", {"default": 3, "min": 1, "max": 10}),
                "cols": ("INT", {"default": 3, "min": 1, "max": 10}),
                "max_height": ("INT", {"default": 1024, "min": 640, "max": 2048, "step": 128}),
                "reverse": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("grid",)
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "make_thumbnail_grid"
    DESCRIPTION = "Extract evenly-spaced frames from a video and arrange them in a thumbnail grid"

    def make_thumbnail_grid(self, video_path, rows, cols, max_height, reverse=False):
        n_frames = rows * cols

        # Get video duration via ffprobe
        probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", video_path],
            capture_output=True, text=True,
        )
        duration = float(json.loads(probe.stdout)["format"]["duration"])

        # Sample timestamps evenly across the video (skip the very start/end)
        step = duration / (n_frames + 1)
        timestamps = [step * (i + 1) for i in range(n_frames)]
        if reverse:
            timestamps = timestamps[::-1]

        # Extract frames into a temp dir
        with tempfile.TemporaryDirectory() as tmp:
            frames = []
            for i, ts in enumerate(timestamps):
                out_path = Path(tmp) / f"frame_{i:04d}.png"
                subprocess.run(
                    ["ffmpeg", "-ss", str(ts), "-i", video_path,
                     "-frames:v", "1", "-q:v", "2", str(out_path),
                     "-y", "-loglevel", "error"],
                    check=True,
                )
                frames.append(Image.open(out_path).convert("RGB"))

            # Determine cell size: scale so grid height == max_height
            cell_h = max_height // rows
            cell_w = round(cell_h * frames[0].width / frames[0].height)

            grid_img = Image.new("RGB", (cell_w * cols, cell_h * rows))
            for idx, frame in enumerate(frames):
                frame = frame.resize((cell_w, cell_h), Image.LANCZOS)
                r, c = divmod(idx, cols)
                grid_img.paste(frame, (c * cell_w, r * cell_h))

        image = np.array(grid_img).astype(np.float32) / 255.0
        image = torch.from_numpy(image)[None,]
        return (image,)


class FilmGrainNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.07, "min": 0.0, "max": 1.0, "step": 0.01}),
                "batch_size": ("INT", {"default": 128, "min": 1, "step": 32}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "add_film_grain"
    DESCRIPTION = "Add film grain to image/video"


    def add_film_grain(self, images, strength, batch_size):
        device = comfy.model_management.get_torch_device()
        intermediate_device = comfy.model_management.intermediate_device()

        grainy_images = []
        for i in range(0, images.shape[0], batch_size):
            batch = images[i:i + batch_size].to(device)
            noise = torch.randn_like(batch) * strength
            grainy_batch = torch.clamp(batch + noise, 0.0, 1.0)
            grainy_images.append(grainy_batch.to(intermediate_device))

        result = torch.cat(grainy_images, dim=0)
        return (result,)


class StepEveryNNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seed": ("INT", {"default": 0}),
                "increment_every_n": ("INT", {"default": 1}),
                "current_index": ("INT", {"default": 0}),
            },
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("SEED",)
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "step_seed"
    DESCRIPTION = "Increment seed every N steps"

    def step_seed(self, seed, increment_every_n, current_index):
        # Calculate the offset based on integer division
        # Example: if N=3, seed increases at index 3, 6, 9...
        modified_seed = seed + (current_index // max(1, increment_every_n))

        return (modified_seed,)


class AnyTypeSwitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "switch": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "on_true": ("*", {"lazy": True}),
                "on_false": ("*", {"lazy": True}),
            },
        }

    # The return type is also set to "*" to pass through whatever was sent in
    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("OUTPUT",)
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "select_input"
    DESCRIPTION = "Select between two inputs of any type based on a boolean switch"

    def check_lazy_status(self, switch, on_true=MISSING, on_false=MISSING):
        # MISSING = not connected; None = connected but not yet evaluated
        if switch and on_true is None:
            return ["on_true"]
        if not switch and on_false is None:
            return ["on_false"]
        return []

    def select_input(self, switch, on_true=MISSING, on_false=MISSING):
        selected = on_true if switch else on_false
        return (None if selected is MISSING else selected,)


class AnyTypeSwitchMulti:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # Defines how many true/false pairs and outputs there will be
                "inputcount": ("INT", {"default": 1, "min": 1, "max": 5, "step": 1}),
                "switch": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                f"on_{branch}_{i}": ("*", {"lazy": True})
                for i in range(1, 6)
                for branch in ("true", "false")
            },
        }

    # The frontend shows only inputcount pairs; the backend declares all supported slots.
    RETURN_TYPES = ("*", "*", "*", "*", "*")
    RETURN_NAMES = ("OUTPUT_1", "OUTPUT_2", "OUTPUT_3", "OUTPUT_4", "OUTPUT_5")
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "select_input"
    DESCRIPTION = "Select between multiple pairs of inputs of any type based on a single boolean switch."

    def check_lazy_status(self, switch, inputcount, **kwargs):
        # MISSING = not connected; None = connected but not yet evaluated
        needed = []
        for i in range(1, inputcount + 1):
            key = f"on_true_{i}" if switch else f"on_false_{i}"
            if kwargs.get(key, MISSING) is None:
                needed.append(key)
        return needed

    def select_input(self, switch, inputcount, **kwargs):
        """
        Gathers the correctly routed inputs and returns them as a tuple
        whose length matches `inputcount`.
        """
        results = []
        for i in range(1, inputcount + 1):
            if switch:
                results.append(kwargs.get(f"on_true_{i}"))
            else:
                results.append(kwargs.get(f"on_false_{i}"))

        # Pad to fixed length so it matches RETURN_TYPES
        while len(results) < 5:
            results.append(None)
        return tuple(results)


class AnyListSelector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "any_list": ("*",),
                "index": ("INT", {"default": 0, "min": -sys.maxsize, "max": sys.maxsize, "step": 1,
                                  "control_after_generate": True,}),
            },
            "optional": {
                "random_idx": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 42}),
            },
        }

    # "*" allows the node to output any data type
    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("element",)
    INPUT_IS_LIST = True
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "select_element"
    DESCRIPTION = "Select an element from a list by index, supporting negative indexing for reverse access"

    def select_element(self, any_list, index, random_idx=None, seed=None):
        if random_idx and random_idx[0]:
            s = seed[0] if seed else 42
            np.random.seed(s)
            selected = any_list[np.random.randint(len(any_list))]
        else:
            i = index[0]
            try:
                selected = any_list[i]
            except IndexError:
                raise IndexError(f"Index {i} is out of range for list of length {len(any_list)}.")
        return (selected,)


class TextTemplate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "inputcount": ("INT", {"default": 1, "min": 1, "max": 10, "step": 1}),
                "template": ("STRING", {"multiline": True, "default": "Hello {input_1}!"}),
            },
            "optional": {
                f"input_{i}": ("STRING", {"forceInput": True, "lazy": True})
                for i in range(1, 11)
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    CATEGORY = "Sagado-Nodes"
    FUNCTION = "render_template"
    DESCRIPTION = (
        "Format a multiline text template using {input_1}, {input_2}, … placeholders "
        "that reference the extra text inputs defined by inputcount."
    )

    def check_lazy_status(self, inputcount, template, **kwargs):
        needed = []
        for i in range(1, inputcount + 1):
            key = f"input_{i}"
            if kwargs.get(key, MISSING) is None:
                needed.append(key)
        return needed

    def render_template(self, inputcount, template, **kwargs):
        values = {f"input_{i}": kwargs.get(f"input_{i}") or "" for i in range(1, inputcount + 1)}
        # Only {input_N} placeholders are substituted; any other braces stay literal.
        def substitute(match):
            key = match.group(1)
            if key not in values:
                raise ValueError(f"Template references undefined placeholder: '{key}'")
            return values[key]

        return (re.sub(r"\{(input_\d+)\}", substitute, template),)


class StringSplitter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": ""}),
                "delimiter": ("STRING", {"default": ","}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("string_list",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "split_string"
    CATEGORY = "Sagado-Nodes"
    DESCRIPTION = "Split a string into a list based on a specified delimiter, supporting escaped characters like \\n and \\t"

    def split_string(self, text, delimiter):
        # Replace escaped newlines if the user literally types '\n'
        actual_delimiter = delimiter.replace("\\n", "\n").replace("\\t", "\t")
        result = [item.strip() for item in text.split(actual_delimiter)]
        # drop empty strings from the result
        result = [item for item in result if item]

        return (result,)
