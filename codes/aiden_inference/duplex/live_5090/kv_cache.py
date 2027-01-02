"""Cheap restore points for the model's memory (its key/value cache)."""
from __future__ import annotations

import copy


def fork(cache):
    """An independent copy of a transformers cache, without copying the long part.

    Full-attention layers append with `torch.cat`, which makes new tensors, so their keys
    and values can be shared. The linear-attention layers of Qwen3.5 overwrite a small
    state of fixed size in place, so that state is cloned.
    """
    if cache is None:
        return None
    new = copy.copy(cache)
    new.layers = []
    for layer in cache.layers:
        twin = copy.copy(layer)
        for name, value in vars(layer).items():
            if isinstance(value, dict):
                setattr(twin, name, {k: v.clone() if hasattr(v, 'clone') else v
                                     for k, v in value.items()})
        new.layers.append(twin)
    return new
