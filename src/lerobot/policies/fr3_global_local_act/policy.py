# Copyright 2024 Columbia Artificial Intelligence, Robotics Lab,
# and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Four independent camera encoders, action policy, and offline checkpoint loading."""
from collections import deque
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import resnet18
from transformers import Dinov2Config, Dinov2Model
import yaml

if __package__:
    from .act_core import ACT
else:
    from act_core import ACT


PACKAGE = Path(__file__).resolve().parent
CAMERAS = ("top", "side", "wrist_left", "wrist_right")
TASKS = ("16mmbar", "gear", "16mmpeg")
DINO_CONFIG = dict(
    hidden_size=384, num_hidden_layers=12, num_attention_heads=6, image_size=518,
    patch_size=14, layer_norm_eps=1e-6, num_channels=3, mlp_ratio=4,
    qkv_bias=True, use_swiglu_ffn=False, layerscale_value=1.0, drop_path_rate=0.0,
)


class GlobalEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.backbone = Dinov2Model(Dinov2Config(**DINO_CONFIG))
        self.backbone.requires_grad_(False)
        self.patch_size = self.backbone.config.patch_size
        self.width = self.backbone.config.hidden_size
        channels = cfg["dinov2_projection_channels"]
        rows, cols = cfg["dinov2_spatial_grid"]
        out = cfg["camera_feature_dim"]
        self.projection = nn.Sequential(
            nn.Conv2d(self.width, channels, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d((rows, cols)), nn.Flatten(1),
            nn.Linear(channels * rows * cols, out), nn.LayerNorm(out),
        )

    def forward(self, image):
        patches = self.backbone(pixel_values=image).last_hidden_state[:, 1:]
        rows, cols = (size // self.patch_size for size in image.shape[-2:])
        grid = patches.transpose(1, 2).reshape(image.shape[0], self.width, rows, cols)
        return self.projection(grid)


class LocalEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        resnet = resnet18(weights=None)
        if cfg["resnet_feature_layer"] != "layer3":
            raise ValueError("The published wrist checkpoint uses ResNet18 layer3")
        self.backbone = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3,
        )
        height, width = cfg["image_preprocessing"]["input_hw"]
        num_keypoints = cfg["resnet_spatial_keypoints"]
        self.projection = nn.Sequential(
            SpatialSoftmax((256, (height + 15) // 16, (width + 15) // 16), num_kp=num_keypoints),
            nn.Flatten(1), nn.Linear(2 * num_keypoints, cfg["camera_feature_dim"]),
            nn.LayerNorm(cfg["camera_feature_dim"]),
        )

    def forward(self, image):
        return self.projection(self.backbone(image))


class SpatialSoftmax(nn.Module):
    """
    Spatial Soft Argmax operation described in "Deep Spatial Autoencoders for Visuomotor Learning" by Finn et al.
    (https://huggingface.co/papers/1509.06113). A minimal port of the robomimic implementation.

    At a high level, this takes 2D feature maps (from a convnet/ViT) and returns the "center of mass"
    of activations of each channel, i.e., keypoints in the image space for the policy to focus on.

    Example: take feature maps of size (512x10x12). We generate a grid of normalized coordinates (10x12x2):
    -----------------------------------------------------
    | (-1., -1.)   | (-0.82, -1.)   | ... | (1., -1.)   |
    | (-1., -0.78) | (-0.82, -0.78) | ... | (1., -0.78) |
    | ...          | ...            | ... | ...         |
    | (-1., 1.)    | (-0.82, 1.)    | ... | (1., 1.)    |
    -----------------------------------------------------
    This is achieved by applying channel-wise softmax over the activations (512x120) and computing the dot
    product with the coordinates (120x2) to get expected points of maximal activation (512x2).

    The example above results in 512 keypoints (corresponding to the 512 input channels). We can optionally
    provide num_kp != None to control the number of keypoints. This is achieved by a first applying a learnable
    linear mapping (in_channels, H, W) -> (num_kp, H, W).
    """

    def __init__(self, input_shape, num_kp=None):
        """
        Args:
            input_shape (list): (C, H, W) input feature map shape.
            num_kp (int): number of keypoints in output. If None, output will have the same number of channels as input.
        """
        super().__init__()

        assert len(input_shape) == 3
        self._in_c, self._in_h, self._in_w = input_shape

        if num_kp is not None:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        # we could use torch.linspace directly but that seems to behave slightly differently than numpy
        # and causes a small degradation in pc_success of pre-trained models.
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        # register as buffer so it's moved to the correct device.
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

    def forward(self, features: Tensor) -> Tensor:
        """
        Args:
            features: (B, C, H, W) input feature maps.
        Returns:
            (B, K, 2) image-space coordinates of keypoints.
        """
        if self.nets is not None:
            features = self.nets(features)

        # [B, K, H, W] -> [B * K, H * W] where K is number of keypoints
        features = features.reshape(-1, self._in_h * self._in_w)
        # 2d softmax normalization
        attention = F.softmax(features, dim=-1)
        # [B * K, H * W] x [H * W, 2] -> [B * K, 2] for spatial coordinate mean in x and y dimensions
        expected_xy = attention @ self.pos_grid
        # reshape to [B, K, 2]
        feature_keypoints = expected_xy.view(-1, self._out_c, 2)

        return feature_keypoints


def model_images(images, cfg, cropped):
    """Convert four raw or pre-cropped batched RGB tensors to resized NCHW."""
    out = []
    for name, image in zip(CAMERAS, images, strict=True):
        if image.ndim != 4:
            raise ValueError(f"{name}: expected batched images")
        if not cropped:
            if image.dtype != torch.uint8 or tuple(image.shape[1:]) != (*cfg["raw_hw"], 3):
                raise ValueError(f"{name}: expected raw RGB uint8 in BHWC layout")
            top, bottom, left, right = cfg["roi"][name]
            image = image[:, top:bottom, left:right].permute(0, 3, 1, 2)
        elif tuple(image.shape[1:]) != (3, *cfg["crop_hw"]):
            raise ValueError(f"{name}: expected cropped RGB in BCHW layout")
        if image.dtype == torch.uint8:
            image = image.float().div_(255)
        else:
            image = image.float()
        # Explicit overlap weights implement area resize for fractional ratios.
        h_weights, w_weights = cfg["_area_weights"]
        image = torch.matmul(h_weights, image)
        image = torch.matmul(image, w_weights.T)
        out.append(image)
    return out


def area_weights(src, dst):
    edges = torch.arange(dst + 1, dtype=torch.float64) * (src / dst)
    pixel = torch.arange(src, dtype=torch.float64)
    overlap = torch.minimum(edges[1:, None], pixel + 1) - torch.maximum(edges[:-1, None], pixel)
    return (overlap.clamp_min(0) / (src / dst)).float()


class VisualEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.preprocessing = dict(cfg["image_preprocessing"])
        self.encoders = nn.ModuleDict({
            name: (GlobalEncoder if i < 2 else LocalEncoder)(cfg)
            for i, name in enumerate(CAMERAS)
        })
        self.register_buffer("mean", torch.tensor(self.preprocessing["mean"])[None, :, None, None])
        self.register_buffer("std", torch.tensor(self.preprocessing["std"])[None, :, None, None])
        for i, axis in enumerate(("height", "width")):
            self.register_buffer(
                f"{axis}_weights",
                area_weights(self.preprocessing["crop_hw"][i], self.preprocessing["input_hw"][i]),
                persistent=False,
            )

    def forward(self, top, side, wrist_left, wrist_right, *, cropped=False):
        images = (top, side, wrist_left, wrist_right)
        cfg = dict(self.preprocessing, _area_weights=(self.height_weights, self.width_weights))
        with torch.autocast(device_type=top.device.type, enabled=False):
            resized = model_images(images, cfg, cropped)
            inputs = [(image - self.mean) / self.std for image in resized]
        return torch.stack([self.encoders[name](image) for name, image in zip(CAMERAS, inputs, strict=True)], 1)


class ActionPolicy(nn.Module):
    """Map (B, 4, 128) visual features and (B, 15) normalized state to a normalized chunk."""

    def __init__(self, cfg):
        super().__init__()
        self.model = ACT(SimpleNamespace(**cfg))

    def forward(self, features, state):
        return self.model(features, state)


class FullACTPolicy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.visual = VisualEncoder(cfg)
        self.action = ActionPolicy(cfg)

    def forward(self, images, state, *, cropped=False):
        return self.action(self.visual(*images, cropped=cropped), state)


def load_observation(path):
    """Load four raw RGB views and the 15-dimensional robot state from an NPZ."""
    with np.load(path, allow_pickle=False) as arrays:
        images = tuple(torch.from_numpy(arrays[key]) for key in CAMERAS)
        state = torch.from_numpy(arrays["state"])
    images = tuple(image.unsqueeze(0) if image.ndim == 3 else image for image in images)
    return images, state.unsqueeze(0).float() if state.ndim == 1 else state.float()


class OfflinePolicy:
    """Select one task and load its full or split inference checkpoint."""

    def __init__(self, task, *, weights_dir=None, split=False, device=None, precision="fp32", execute=5):
        if task not in TASKS:
            raise ValueError(f"Unknown task: {task!r}. Choose from {TASKS}.")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if precision not in ("fp16", "fp32") or (precision == "fp16" and self.device.type != "cuda"):
            raise ValueError("Use fp32 on CPU, or fp16/fp32 on CUDA.")
        self.precision = precision
        self.split = split
        self.queue = deque()
        self.set_execution_steps(execute)

        self.cfg = yaml.safe_load((PACKAGE / "model_config.yaml").read_text())
        self.cfg["image_preprocessing"] = yaml.safe_load((PACKAGE / "image_preprocessing.yaml").read_text())
        task_dir = PACKAGE / "weights" / task
        checkpoint = Path(weights_dir) if weights_dir is not None else task_dir
        if split:
            self.visual = self._load(VisualEncoder(self.cfg), checkpoint / "visual_encoder.pt")
            self.action = self._load(ActionPolicy(self.cfg), checkpoint / "action_policy.pt")
        else:
            self.full = self._load(FullACTPolicy(self.cfg), checkpoint / "full_policy.pt")
            self.visual, self.action = self.full.visual, self.full.action

        stats = json.loads((task_dir / "normalization_stats.json").read_text())
        state_stats, action_stats = stats["observation.state"], stats["action"]
        self.state_mean = self._tensor(state_stats["mean"])
        self.state_std = self._tensor(state_stats["std"]) + 1e-8
        self.action_mean = self._tensor(action_stats["mean"])
        self.action_std = self._tensor(action_stats["std"])

    def _load(self, model, path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing weight file {path}. See the task-to-checkpoint table in README.md.")
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        return model.eval().to(self.device)

    def _tensor(self, values):
        return torch.tensor(values, dtype=torch.float32, device=self.device)

    def set_execution_steps(self, steps):
        if steps not in (1, 3, 5, 10):
            raise ValueError("Execution steps must be 1, 3, 5 or 10.")
        self.execute = steps
        self.reset()

    def reset(self):
        self.queue.clear()

    @torch.inference_mode()
    def predict(self, images, state, *, cropped=False):
        if state.ndim != 2 or state.shape[-1] != self.cfg["state_dim"]:
            raise ValueError("Expected robot state with shape (B, 15).")
        if len(images) != len(CAMERAS) or any(len(image) != len(state) for image in images):
            raise ValueError("Expected four camera views with the same batch size as the state.")
        inputs = tuple(image.to(self.device, non_blocking=True) for image in images)
        state = (state.to(self.device, dtype=torch.float32, non_blocking=True) - self.state_mean) / self.state_std
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.precision == "fp16"):
            if self.split:
                actions = self.action(self.visual(*inputs, cropped=cropped), state)
            else:
                actions = self.full(inputs, state, cropped=cropped)
        return actions.float() * self.action_std + self.action_mean

    @torch.inference_mode()
    def next_action(self, images, state, *, cropped=False):
        if not self.queue:
            chunk = self.predict(images, state, cropped=cropped)
            self.queue.extend(chunk[:, :self.execute].unbind(1))
        return self.queue.popleft()
