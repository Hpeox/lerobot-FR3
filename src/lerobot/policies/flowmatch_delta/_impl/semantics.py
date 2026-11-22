"""Versioned action semantics; the gripper is NEVER integrated."""

from dataclasses import dataclass

import numpy as np
import torch

RELATIVE = "measured_anchor_relative_q7_open_fraction"
ABSOLUTE = "absolute_q7_open_fraction"
ANCHOR = "measured_q_at_source_observation"
CAMERAS = ("side", "top", "wrist1", "wrist2")


def relative_actions(absolute, anchor):
    absolute, anchor = np.asarray(absolute), np.asarray(anchor)
    if absolute.shape[-1] != 8 or anchor.shape[-1] not in (7, 8):
        raise ValueError("Expected action[...,H,8] and measured anchor[...,7/8]")
    result = np.array(absolute, dtype=np.float64, copy=True)
    result[..., :7] -= np.expand_dims(anchor[..., :7], -2)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite relative actions")
    return result


def absolute_actions(relative, anchor):
    relative, anchor = np.asarray(relative), np.asarray(anchor)
    if relative.shape[-1] != 8 or anchor.shape[-1] not in (7, 8):
        raise ValueError("Expected action[...,H,8] and measured anchor[...,7/8]")
    result = np.array(relative, dtype=np.float64, copy=True)
    result[..., :7] += np.expand_dims(anchor[..., :7], -2)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite absolute actions")
    return result


@dataclass(frozen=True)
class Mapping:
    joint_order: tuple
    scale: tuple
    offset_rad: tuple
    gpo_at_raw_zero: float
    gpo_at_raw_one: float
    verification_source: str

    @classmethod
    def from_dict(cls, value):
        obj = cls(
            **{
                **value,
                "joint_order": tuple(value["joint_order"]),
                "scale": tuple(value["scale"]),
                "offset_rad": tuple(value["offset_rad"]),
            }
        )
        if sorted(obj.joint_order) != list(range(7)):
            raise ValueError("Joint order must be an explicit permutation")
        if len(obj.scale) != 7 or len(obj.offset_rad) != 7 or not obj.verification_source:
            raise ValueError("A verified seven-joint mapping is required")
        values = np.r_[obj.scale, obj.offset_rad, obj.gpo_at_raw_zero, obj.gpo_at_raw_one]
        if not np.isfinite(values).all() or np.any(np.array(obj.scale) == 0):
            raise ValueError("Invalid mapping")
        if not 0 <= obj.gpo_at_raw_zero <= 255 or not 0 <= obj.gpo_at_raw_one <= 255:
            raise ValueError("gPO endpoints must be in [0,255]")
        if obj.gpo_at_raw_zero == obj.gpo_at_raw_one:
            raise ValueError("Gripper endpoints must differ")
        return obj

    def map_training_targets(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape[-1] != 8 or not np.isfinite(raw).all():
            raise ValueError("Expected finite raw GELLO labels")
        result = raw.copy()
        result[..., :7] = raw[..., list(self.joint_order)] * self.scale + self.offset_rad
        return result  # Gripper remains the continuous opening-fraction training label.

    def native_targets(self, mapped_absolute):
        result = np.array(mapped_absolute, dtype=np.float64, copy=True)
        if result.shape[-1] != 8 or not np.isfinite(result).all():
            raise ValueError("Expected finite mapped absolute q + opening fraction")
        grip = np.clip(result[..., 7], 0, 1)
        result[..., 7] = (
            self.gpo_at_raw_zero + grip * (self.gpo_at_raw_one - self.gpo_at_raw_zero)
        ) / 255.0
        return result


class Normalizer:
    def __init__(self, stats):
        self.stats = stats
        for kind in ("state", "action"):
            mean, std = (np.asarray(stats[kind][k], dtype=float) for k in ("mean", "std"))
            if mean.shape != (8,) or std.shape != (8,) or not np.isfinite(mean).all():
                raise ValueError("Expected eight finite normalization values")
            if not np.isfinite(std).all() or (std <= 0).any():
                raise ValueError("Normalization std must be finite and positive")

    def normalize(self, value, kind):
        mean, std = self._parameters(value, kind)
        return (value - mean) / std

    def denormalize(self, value, kind):
        mean, std = self._parameters(value, kind)
        return value * std + mean

    def _parameters(self, value, kind):
        if isinstance(value, torch.Tensor):
            return tuple(
                torch.as_tensor(self.stats[kind][k], dtype=value.dtype, device=value.device)
                for k in ("mean", "std")
            )
        return tuple(np.asarray(self.stats[kind][k]) for k in ("mean", "std"))


class Moments:
    def __init__(self):
        self.n = 0
        self.total = np.zeros(8, dtype=np.float64)
        self.squares = np.zeros(8, dtype=np.float64)

    def add(self, values):
        values = np.asarray(values, dtype=np.float64).reshape(-1, 8)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite training statistics")
        self.n += len(values)
        self.total += values.sum(0)
        self.squares += np.square(values).sum(0)

    def export(self):
        if not self.n:
            raise ValueError("No qualified training data; statistics cannot be invented")
        mean = self.total / self.n
        std = np.sqrt(np.maximum(self.squares / self.n - mean**2, 0))
        return {"mean": mean.tolist(), "std": np.maximum(std, 1e-6).tolist(), "count": self.n}
