from __future__ import annotations

from typing import Optional

from .base import BackendBase


def create_backend(
    backend: str,
    model_path: str,
    device: str = "cuda",
    dtype: str = "bfloat16",
    use_remote_code: bool = True,
    image_size: int = 448,
    model_base: Optional[str] = None,
    conv_mode: Optional[str] = None,
    internvl_max_tiles: int = 1,
    internvl_use_thumbnail: bool = True,
) -> BackendBase:
    backend = backend.lower()
    if backend in {"internvl", "internvl2", "internvl2.5"}:
        from .internvl import InternVLBackend
        return InternVLBackend(
            model_path=model_path,
            device=device,
            dtype=dtype,
            image_size=image_size,
            max_tiles=internvl_max_tiles,
            use_thumbnail=internvl_use_thumbnail,
        )
    if backend in {"llava_next", "llava", "llava-ov"}:
        if not conv_mode:
            raise ValueError("conv_mode is required for LLaVA backend")
        from .llava_next import LlavaNextBackend
        return LlavaNextBackend(model_path=model_path, model_base=model_base, conv_mode=conv_mode, device=device)
    if backend in {"qwen2.5vl", "qwen2_5_vl", "qwen2.5-vl"}:
        from .qwen2_5_vl import Qwen25VLBackend
        return Qwen25VLBackend(model_path=model_path, device=device, dtype=dtype, use_remote_code=use_remote_code)
    if backend in {"hf", "generic", "auto"}:
        from .hf_generic import HFGenericBackend
        return HFGenericBackend(model_path=model_path, device=device, dtype=dtype, use_remote_code=use_remote_code)
    raise ValueError(f"Unknown backend: {backend}")
