"""Identical official SigLIP PIL pixels for the training and deployment profiles."""

from functools import lru_cache

import numpy as np
import torch

from .semantics import CAMERAS


@lru_cache(maxsize=4)
def processor(size):
    try:
        from transformers.models.siglip.image_processing_pil_siglip import SiglipImageProcessorPil

        cls = SiglipImageProcessorPil
    except ImportError:
        from transformers import SiglipImageProcessor

        cls = SiglipImageProcessor
    return cls(size={"height": size, "width": size})


def rgb_uint8(value):
    value = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    if value.ndim == 4 and value.shape[0] == 1:
        value = value[0]
    if value.ndim == 3 and value.shape[0] == 3:
        value = value.transpose(1, 2, 0)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError("Expected HWC or CHW RGB")
    if value.dtype != np.uint8:
        if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
            raise ValueError("Expected raw RGB uint8 or float [0,1]")
        value = np.round(value * 255).astype(np.uint8)
    return np.ascontiguousarray(value)


def pixels(rgb, size=224):
    images = [rgb_uint8(rgb[name]) for name in CAMERAS]
    return processor(size)(images=images, return_tensors="pt")["pixel_values"]
