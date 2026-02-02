from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

from .base import BackendBase
from .utils import normalize_layers, pick_hidden_from_output, resolve_transformer_layers


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_transform(input_size: int) -> T.Compose:
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )


def _find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: List[tuple],
    width: int,
    height: int,
    image_size: int,
) -> tuple:
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def _dynamic_preprocess(
    image: Image.Image,
    min_num: int = 1,
    max_num: int = 12,
    image_size: int = 448,
    use_thumbnail: bool = True,
) -> List[Image.Image]:
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    max_num = max(1, int(max_num))
    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = _find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images: List[Image.Image] = []

    tiles_per_row = target_width // image_size
    for i in range(blocks):
        box = (
            (i % tiles_per_row) * image_size,
            (i // tiles_per_row) * image_size,
            ((i % tiles_per_row) + 1) * image_size,
            ((i // tiles_per_row) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))

    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


class InternVLBackend(BackendBase):
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        image_size: int = 448,
        max_tiles: int = 1,
        use_thumbnail: bool = True,
    ) -> None:
        super().__init__(device=device)
        self.dtype = dtype
        self.max_tiles = max_tiles
        self.use_thumbnail = use_thumbnail
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=getattr(torch, dtype),
            trust_remote_code=True,
        ).eval().to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
        )
        self.image_size = image_size
        self.transform = _build_transform(image_size)
        self._layers = resolve_transformer_layers(self.model)
        self._layer_outputs: Dict[int, List[torch.Tensor]] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def num_layers(self) -> int:
        return len(self._layers)

    def _reset_outputs(self) -> None:
        self._layer_outputs = {}

    def _hook_fn(self, layer_id: int):
        def hook(_, __, output):
            hidden = pick_hidden_from_output(output)
            if hidden is None:
                return
            self._layer_outputs.setdefault(layer_id, []).append(hidden)
        return hook

    def _register_hooks(self, layers: Iterable[int]) -> None:
        self._handles = []
        for layer_id in layers:
            handle = self._layers[layer_id].register_forward_hook(self._hook_fn(layer_id))
            self._handles.append(handle)

    def _remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _prepare_frames(self, frames: np.ndarray) -> tuple[torch.Tensor, List[int]]:
        pixel_values_list: List[torch.Tensor] = []
        num_patches_list: List[int] = []
        for frame in frames:
            img = Image.fromarray(frame).convert("RGB")
            tiles = _dynamic_preprocess(
                img,
                image_size=self.image_size,
                max_num=self.max_tiles,
                use_thumbnail=self.use_thumbnail,
            )
            pixel_values = [self.transform(tile) for tile in tiles]
            pixel_values = torch.stack(pixel_values)
            num_patches_list.append(pixel_values.shape[0])
            pixel_values_list.append(pixel_values)
        pixel_values = torch.cat(pixel_values_list, dim=0)
        return pixel_values.to(self.device, dtype=getattr(torch, self.dtype)), num_patches_list

    def _build_prompt(self, num_frames: int, prompt: str) -> str:
        prefix = "".join([f"Frame{i+1}: <image>\n" for i in range(num_frames)])
        return prefix + prompt

    def extract_hidden_states(
        self,
        frames: np.ndarray,
        layers: Optional[Iterable[int]] = None,
        max_new_tokens: int = 1,
        prompt: Optional[str] = None,
    ) -> Dict[int, torch.Tensor]:
        if prompt is None:
            prompt = "Describe the video."
        layers = normalize_layers(layers, self.num_layers())
        self._reset_outputs()
        self._register_hooks(layers)

        pixel_values, num_patches_list = self._prepare_frames(frames)
        question = self._build_prompt(len(num_patches_list), prompt)

        generation_config = dict(max_new_tokens=max_new_tokens, do_sample=False)
        with torch.inference_mode():
            _ = self.model.chat(
                self.tokenizer,
                pixel_values,
                question,
                generation_config,
                num_patches_list=num_patches_list,
                history=None,
                return_history=True,
            )

        self._remove_hooks()
        outputs: Dict[int, torch.Tensor] = {}
        for layer_id in layers:
            if layer_id in self._layer_outputs and self._layer_outputs[layer_id]:
                outputs[layer_id] = self._layer_outputs[layer_id][0]
        return outputs

    def generate_description(
        self,
        frames: np.ndarray,
        prompt: str,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        if not prompt:
            prompt = "Describe the video."
        pixel_values, num_patches_list = self._prepare_frames(frames)
        question = self._build_prompt(len(num_patches_list), prompt)

        generation_config = dict(max_new_tokens=max_new_tokens or 256, do_sample=False)
        with torch.inference_mode():
            response, _ = self.model.chat(
                self.tokenizer,
                pixel_values,
                question,
                generation_config,
                num_patches_list=num_patches_list,
                history=None,
                return_history=True,
            )
        return response
