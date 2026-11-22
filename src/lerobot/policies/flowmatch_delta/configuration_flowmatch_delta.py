from dataclasses import asdict, dataclass, field

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig

from ._impl._core.config import ModelConfig
from ._impl.safety import GuardConfig
from ._impl.semantics import CAMERAS, RELATIVE


@PreTrainedConfig.register_subclass("flowmatch_delta")
@dataclass
class FlowMatchDeltaConfig(PreTrainedConfig):
    model: dict = field(default_factory=lambda: asdict(ModelConfig()))
    checkpoint_metadata: dict = field(default_factory=dict)
    action_representation: str = RELATIVE
    camera_map: dict = field(default_factory=dict)
    default_task_id: int | None = None
    execution_mode: str = "whole"
    runtime_mode: str = "offline"
    guard: dict = field(default_factory=lambda: asdict(GuardConfig()))
    vision_checkpoint: str = ""
    action_checkpoint: str = ""
    vision_device: str = "cpu"
    action_device: str = "cpu"
    trace_root: str = "outputs/traces"
    normalization_mapping: dict = field(
        default_factory=lambda: {
            "STATE": NormalizationMode.IDENTITY,
            "VISUAL": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )

    def __post_init__(self):
        super().__post_init__()
        cfg = ModelConfig(**self.model)
        if self.checkpoint_metadata:
            if asdict(cfg) != asdict(ModelConfig(**self.checkpoint_metadata["config"])):
                raise ValueError("Native model configuration differs from checkpoint metadata")
            if self.camera_map != self.checkpoint_metadata["mapping"]["camera_map"]:
                raise ValueError("Native camera mapping differs from checkpoint metadata")
        if self.action_representation != RELATIVE or self.n_obs_steps != 1:
            raise ValueError("Native flowmatch_delta requires measured-anchor delta semantics")
        if self.execution_mode not in ("whole", "split") or self.runtime_mode not in (
            "offline",
            "live_confirmed",
        ):
            raise ValueError("Invalid execution/runtime mode")
        if self.camera_map and (
            set(self.camera_map) != set(CAMERAS) or len(set(self.camera_map.values())) != 4
        ):
            raise ValueError("Four distinct, explicit physical camera mappings are required")
        if self.default_task_id is not None and self.checkpoint_metadata:
            if not 0 <= self.default_task_id < len(self.checkpoint_metadata["tasks"]):
                raise ValueError("Invalid default task")
        if not self.input_features:
            self.input_features = {
                "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,))
            }
            for name in CAMERAS:
                self.input_features[self.image_key(name)] = PolicyFeature(
                    type=FeatureType.VISUAL, shape=(3, 480, 640)
                )
        if not self.output_features:
            self.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(8,))}
        if cfg.horizon != 16 or cfg.action_dim != 8:
            raise ValueError("Expected 16x8 FR3 action block")
        if self.runtime_mode == "live_confirmed":
            GuardConfig(**self.guard).require_live_calibration()

    def image_key(self, camera):
        return self.camera_map.get(camera, f"observation.images.{camera}")

    def validate_features(self):
        if self.input_features["observation.state"].shape != (8,):
            raise ValueError("Expected measured FR3 q + gPO/255")
        if self.output_features["action"].shape != (8,):
            raise ValueError("Expected absolute native FR3 q + gPO/255 output")
        for camera in CAMERAS:
            if self.input_features[self.image_key(camera)].shape != (3, 480, 640):
                raise ValueError("Expected four full RGB views")

    def get_optimizer_preset(self):
        raise NotImplementedError("Use the separate versioned delta training entry point")

    def get_scheduler_preset(self):
        return None

    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self):
        return list(range(16))

    @property
    def reward_delta_indices(self):
        return None
