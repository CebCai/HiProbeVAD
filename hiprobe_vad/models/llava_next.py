from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import torch

from .base import BackendBase
from .utils import normalize_layers, pick_hidden_from_output, resolve_transformer_layers


class LlavaNextBackend(BackendBase):
    """LLaVA-NeXT backend. Requires llava modules on PYTHONPATH."""

    def __init__(
        self,
        model_path: str,
        model_base: Optional[str] = None,
        conv_mode: str = "qwen_1_5",
        device: str = "cuda",
    ) -> None:
        super().__init__(device=device)
        try:
            from llava.constants import (
                DEFAULT_IMAGE_TOKEN,
                DEFAULT_IM_END_TOKEN,
                DEFAULT_IM_START_TOKEN,
                IMAGE_TOKEN_INDEX,
            )
            from llava.conversation import SeparatorStyle, conv_templates
            from llava.mm_utils import (
                KeywordsStoppingCriteria,
                get_model_name_from_path,
                tokenizer_image_token,
            )
            from llava.model.builder import load_pretrained_model
            from llava.utils import disable_torch_init
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "LLaVA modules not found. Set PYTHONPATH to llava or install llava."  # noqa: E501
            ) from exc

        disable_torch_init()
        self._llava = {
            "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
            "DEFAULT_IM_END_TOKEN": DEFAULT_IM_END_TOKEN,
            "DEFAULT_IM_START_TOKEN": DEFAULT_IM_START_TOKEN,
            "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
            "SeparatorStyle": SeparatorStyle,
            "conv_templates": conv_templates,
            "KeywordsStoppingCriteria": KeywordsStoppingCriteria,
            "tokenizer_image_token": tokenizer_image_token,
            "get_model_name_from_path": get_model_name_from_path,
            "load_pretrained_model": load_pretrained_model,
        }

        model_name = get_model_name_from_path(model_path)
        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            model_path,
            model_base,
            model_name=model_name,
        )
        self.model.eval().to(device)
        self.conv_mode = conv_mode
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
        video = self.image_processor.preprocess(frames, return_tensors="pt")["pixel_values"].half().to(self.device)
        video = [video]

        if getattr(self.model.config, "mm_use_im_start_end", False):
            qs = (
                self._llava["DEFAULT_IM_START_TOKEN"]
                + self._llava["DEFAULT_IMAGE_TOKEN"]
                + self._llava["DEFAULT_IM_END_TOKEN"]
                + "\n"
                + prompt
            )
        else:
            qs = self._llava["DEFAULT_IMAGE_TOKEN"] + "\n" + prompt

        conv = self._llava["conv_templates"][self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()

        input_ids = (
            self._llava["tokenizer_image_token"](
                prompt_text,
                self.tokenizer,
                self._llava["IMAGE_TOKEN_INDEX"],
                return_tensors="pt",
            )
            .unsqueeze(0)
            .to(self.device)
        )
        attention_masks = input_ids.ne(self.tokenizer.pad_token_id).long().to(self.device)

        stop_str = conv.sep if conv.sep_style != self._llava["SeparatorStyle"].TWO else conv.sep2
        stopping_criteria = [
            self._llava["KeywordsStoppingCriteria"]([stop_str], self.tokenizer, input_ids)
        ]
        return input_ids, attention_masks, video, stopping_criteria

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

        input_ids, attention_masks, video, stopping_criteria = self._prepare_inputs(frames, prompt)

        with torch.inference_mode():
            _ = self.model.generate(
                inputs=input_ids,
                images=video,
                attention_mask=attention_masks,
                modalities="video",
                do_sample=False,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                top_p=0.1,
                num_beams=1,
                use_cache=True,
                stopping_criteria=stopping_criteria,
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
        input_ids, attention_masks, video, stopping_criteria = self._prepare_inputs(frames, prompt)
        with torch.inference_mode():
            output_ids = self.model.generate(
                inputs=input_ids,
                images=video,
                attention_mask=attention_masks,
                modalities="video",
                do_sample=False,
                temperature=0.0,
                max_new_tokens=max_new_tokens or 256,
                top_p=0.1,
                num_beams=1,
                use_cache=True,
                stopping_criteria=stopping_criteria,
            )
        return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
