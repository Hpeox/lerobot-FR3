"""Four-view encoder and a LeFlexiTac 1D diffusion policy."""
from collections import deque
from pathlib import Path

from diffusers import DDIMScheduler
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from transformers import Dinov2Config, Dinov2Model
from transformers.utils.logging import disable_progress_bar

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel, SpatialSoftmax
from lerobot.utils.constants import ACTION, OBS_STATE


DINO_REPOSITORY = "facebook/dinov2-small"
DINO_LOCAL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINO_MODEL_CONFIG = dict(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, image_size=518,
                         patch_size=14, layer_norm_eps=1e-6, num_channels=3, mlp_ratio=4,
                         qkv_bias=True, use_swiglu_ffn=False, layerscale_value=1.0, drop_path_rate=0.0)


class DinoView(nn.Module):
    def __init__(self, pretrained, revision):
        super().__init__()
        if pretrained:
            disable_progress_bar()
            local = Path(".cache/dinov2-small")
            if (revision == DINO_LOCAL_REVISION and (local / "model.safetensors").is_file()
                    and (local / "config.json").is_file()):
                self.backbone = Dinov2Model.from_pretrained(local, local_files_only=True)
            else:
                self.backbone = Dinov2Model.from_pretrained(DINO_REPOSITORY, revision=revision, use_safetensors=True)
        else:
            self.backbone = Dinov2Model(Dinov2Config(**DINO_MODEL_CONFIG))
        self.backbone.requires_grad_(False).eval()
        self.projection = nn.Sequential(
            nn.Conv2d(384, 64, kernel_size=1), nn.GELU(),
            # Each cell covers exactly one 3-by-3 group in the 18-by-24 patch grid.
            nn.AvgPool2d(kernel_size=3, stride=3), nn.Flatten(1),
            nn.Linear(64 * 6 * 8, 128), nn.LayerNorm(128),
        )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            tokens = self.backbone(pixel_values=x).last_hidden_state[:, 1:]
        spatial = tokens.transpose(1, 2).reshape(x.shape[0], 384, 18, 24)
        return self.projection(spatial)


class WristView(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
                                      resnet.layer1, resnet.layer2, resnet.layer3)
        self.projection = nn.Sequential(SpatialSoftmax((256, 15, 20), num_kp=32),
                                        nn.Flatten(1), nn.Linear(64, 128), nn.LayerNorm(128))

    def train(self, mode=True):
        super().train(mode)
        # Keep ImageNet running statistics stable across different microbatch sizes.
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, x):
        return self.projection(self.backbone(x))


class VisualEncoder(nn.Module):
    """Four resized CHW RGB tensors in top/side/left/right order to one 512D vector."""
    def __init__(self, config, pretrained=False):
        super().__init__()
        self.top = DinoView(pretrained, config["dinov2_revision"])
        self.side = DinoView(pretrained, config["dinov2_revision"])
        self.wrist_left = WristView(pretrained)
        self.wrist_right = WristView(pretrained)
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

    def forward(self, top, side, wrist_left, wrist_right):
        features = []
        for image, encoder in zip((top, side, wrist_left, wrist_right),
                                  (self.top, self.side, self.wrist_left, self.wrist_right), strict=True):
            x = (image.float() / 255.0 - self.rgb_mean) / self.rgb_std
            features.append(encoder(x))
        return torch.cat(features, dim=-1)

    def history(self, images):
        batch, time = images[0].shape[:2]
        return self(*(image.flatten(0, 1) for image in images)).reshape(batch, time, 512)

    def inference_history(self, images):
        # Use the same per-observation kernels as the streaming feature cache.
        return torch.stack([self(*(image[:, t] for image in images))
                            for t in range(images[0].shape[1])], dim=1)

    def projection_parameters(self):
        for encoder in (self.top, self.side, self.wrist_left, self.wrist_right):
            yield from encoder.projection.parameters()

    def resnet_parameters(self):
        yield from self.wrist_left.backbone.parameters()
        yield from self.wrist_right.backbone.parameters()


class ActionPolicy(nn.Module):
    """Denoise action trajectories conditioned on two encoded frames and robot states."""
    def __init__(self, config, stats):
        super().__init__()
        self.config = config
        per_frame = config["state_dim"] + config["visual_dim"]
        if per_frame * config["n_obs_steps"] != config["global_cond_dim"]:
            raise ValueError("visual, state, and history sizes must match global_cond_dim")
        self.core = DiffusionModel(DiffusionConfig(
            n_obs_steps=config["n_obs_steps"], horizon=config["horizon"],
            n_action_steps=config["n_action_steps"], down_dims=tuple(config["down_dims"]),
            input_features={OBS_STATE: PolicyFeature(FeatureType.STATE, (per_frame,))},
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (config["action_dim"],))},
            device="cuda" if torch.cuda.is_available() else "cpu",
            noise_scheduler_type="DDPM",
            num_train_timesteps=config["num_train_timesteps"], prediction_type="epsilon",
            clip_sample=True, do_mask_loss_for_padding=True,
        ))
        for key in ("state_mean", "state_std", "action_min", "action_max"):
            self.register_buffer(key, torch.tensor(stats[key], dtype=torch.float32))
        self.register_buffer("action_constant", torch.tensor(stats["action_constant"], dtype=torch.bool))

    def condition(self, visual, state):
        state = (state.float() - self.state_mean) / self.state_std
        return torch.cat((visual.float(), state), dim=-1)

    def normalize_actions(self, action):
        span = (self.action_max - self.action_min).clamp_min(1e-8)
        scaled = 2.0 * (action.float() - self.action_min) / span - 1.0
        return torch.where(self.action_constant, 0.0, scaled)

    def denormalize_actions(self, action):
        return (action.float() + 1.0) * 0.5 * (self.action_max - self.action_min) + self.action_min

    def loss(self, visual, state, actions, padding):
        return self.core.compute_loss({
            OBS_STATE: self.condition(visual, state),
            ACTION: self.normalize_actions(actions),
            "action_is_pad": padding,
        })

    def denoise(self, visual, state, sample, timesteps):
        """One denoising network call for ONNX/TensorRT export."""
        condition = self.condition(visual, state).flatten(1)
        return self.core.unet(sample, timesteps, global_cond=condition)

    def scheduler_configs(self):
        ddpm = self.core.noise_scheduler.config
        return {"ddpm": dict(ddpm), "ddim": dict(DDIMScheduler.from_config(ddpm).config), "ddim_eta": 0.0,
                "ddim_inference_steps": self.config["ddim_steps"]}

    def sample(self, visual, state, steps=20, noise=None, generator=None):
        if steps not in self.config["ddim_steps"]:
            raise ValueError(f"supported DDIM step counts: {self.config['ddim_steps']}")
        condition = self.condition(visual, state).flatten(1)
        b = condition.shape[0]
        device = condition.device
        scheduler = DDIMScheduler.from_config(self.core.noise_scheduler.config)
        scheduler.set_timesteps(steps)  # DDIM's scalar scheduler math uses CPU timesteps.
        sample = noise.float() if noise is not None else torch.randn(
            (b, self.config["horizon"], self.config["action_dim"]), device=device, generator=generator)
        timesteps = scheduler.timesteps.to(device)
        for i, t in enumerate(scheduler.timesteps):
            prediction = self.core.unet(sample, timesteps[i].expand(b), global_cond=condition)
            sample = scheduler.step(prediction.float(), t, sample, eta=0.0).prev_sample
        start = self.config["n_obs_steps"] - 1
        return self.denormalize_actions(sample[:, start:start + self.config["n_action_steps"]])


class DiffusionPolicy(nn.Module):
    """Joint training and offline inference with the same visual and action weights."""
    def __init__(self, config, stats, pretrained=False):
        super().__init__()
        self.visual = VisualEncoder(config, pretrained)
        self.action = ActionPolicy(config, stats)

    def forward(self, images, state, action, padding):
        return self.action.loss(self.visual.history(images), state, action, padding)

    def infer(self, images, state, steps=20, noise=None):
        return self.action.sample(self.visual.inference_history(images), state, steps=steps, noise=noise)


class ObservationHistory:
    def __init__(self, visual, action):
        self.visual = visual
        self.action = action
        self.features = deque(maxlen=action.config["n_obs_steps"])
        self.states = deque(maxlen=action.config["n_obs_steps"])

    def reset(self):
        self.features.clear()
        self.states.clear()

    @torch.inference_mode()
    def append(self, images, state):
        self.features.append(self.visual(*images))
        self.states.append(state.detach().clone())

    @torch.inference_mode()
    def predict(self, steps=20, noise=None):
        if not self.features:
            raise RuntimeError("append an observation before requesting a prediction")
        features, states = list(self.features), list(self.states)
        while len(features) < self.features.maxlen:
            features.insert(0, features[0])
            states.insert(0, states[0])
        return self.action.sample(torch.stack(features, dim=1), torch.stack(states, dim=1), steps, noise)
