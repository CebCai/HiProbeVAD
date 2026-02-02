from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

from .base import BackendBase
from .utils import normalize_layers, pick_hidden_from_output, resolve_transformer_layers


class Qwen25VLBackend(BackendBase):
    """Qwen2.5-VL backend using Hugging Face remote code."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        use_remote_code: bool = True,
    ) -> None:
        super().__init__(device=device)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=getattr(torch, dtype),
            trust_remote_code=use_remote_code,
        ).eval().to(device)
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=use_remote_code,
            use_fast=False,
        )
        self._layers = resolve_transformer_layers(self.model)
        self._layer_outputs: Dict[int, list[torch.Tensor]] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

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

    def _prepare_inputs(self, frames: np.ndarray, prompt: str):
        frames_list = [Image.fromarray(frame).convert("RGB") for frame in frames]

        if hasattr(self.processor, "apply_chat_template"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        *[{"type": "image", "image": img} for img in frames_list],
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
        else:
            text = prompt
            image_inputs, video_inputs = frames_list, None

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in inputs.items()}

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

        inputs = self._prepare_inputs(frames, prompt)
        with torch.inference_mode():
            _ = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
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
        inputs = self._prepare_inputs(frames, prompt)
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or 256,
                do_sample=False,
            )
        if hasattr(self.processor, "batch_decode"):
            return self.processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        return ""
