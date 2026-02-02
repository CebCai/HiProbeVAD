from __future__ import annotations

from typing import Iterable, List, Optional

import torch


def resolve_transformer_layers(model) -> List[torch.nn.Module]:
    """Attempt to locate the list of transformer layers across common model layouts."""
    candidates = [
        "language_model.model.layers",
        "language_model.layers",
        "model.layers",
        "model.decoder.layers",
        "model.transformer.h",
        "transformer.h",
        "gpt_neox.layers",
    ]

    for path in candidates:
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok:
            try:
                return list(obj)
            except TypeError:
                return obj  # already list-like
    raise ValueError("Unable to locate transformer layers for this model.")


def pick_hidden_from_output(output: torch.Tensor) -> torch.Tensor:
    """Select the last token hidden state from a block output."""
    if isinstance(output, tuple):
        output = output[0]
    if output is None:
        return None
    if output.dim() == 3:
        return output[0, -1, :].detach().cpu()
    if output.dim() == 2:
        return output[-1].detach().cpu()
    if output.dim() == 1:
        return output.detach().cpu()
    raise ValueError(f"Unsupported output shape: {output.shape}")


def normalize_layers(layers: Optional[Iterable[int]], num_layers: int) -> List[int]:
    if layers is None:
        return list(range(num_layers))
    return [int(l) for l in layers]
