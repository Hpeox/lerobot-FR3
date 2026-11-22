"""Native LeRobot API. Offline chunk prediction is distinct from admitted live control."""

import time
from datetime import datetime
from pathlib import Path

import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies.pretrained import PreTrainedPolicy

from ._impl._core.config import ModelConfig
from ._impl._core.models import SplitPolicy
from ._impl.async_runtime import AsyncEngine, Observation
from ._impl.checkpoint import tensor_id, validate_v3
from ._impl.model import SplitPredictor, WholePredictor
from ._impl.safety import CommandGuard, ControlledStop, GuardConfig
from ._impl.semantics import CAMERAS
from ._impl.trace import TraceWriter
from .configuration_flowmatch_delta import FlowMatchDeltaConfig


class FlowMatchDeltaPolicy(PreTrainedPolicy):
    config_class = FlowMatchDeltaConfig
    name = "flowmatch_delta"

    @classmethod
    def from_checkpoint(cls, path, *, device="cpu", task_id=None):
        """Read a trained v3 whole .pt; no external training project is required."""
        from ._impl.checkpoint import inference_metadata, load_whole

        model, payload = load_whole(path, device=device)
        config = FlowMatchDeltaConfig(
            model=payload["config"],
            checkpoint_metadata=inference_metadata(payload),
            camera_map=payload["mapping"]["camera_map"],
            default_task_id=task_id,
            execution_mode="whole",
            runtime_mode="offline",
            device=device,
            push_to_hub=False,
        )
        policy = cls(config)
        policy.model = model
        policy._loaded = True
        policy.eval()
        return policy

    @classmethod
    def from_components(
        cls, vision_path, action_path, *, vision_device="cpu", action_device="cpu", task_id=None
    ):
        """Keep vision/action in separate processes; reject mismatched/legacy pairs."""
        from ._impl.checkpoint import inference_metadata, load_pair, validate_v3

        vision, action = load_pair(vision_path, action_path)
        validate_v3(action)
        config = FlowMatchDeltaConfig(
            model=action["config"],
            checkpoint_metadata=inference_metadata(action),
            camera_map=action["mapping"]["camera_map"],
            default_task_id=task_id,
            execution_mode="split",
            runtime_mode="offline",
            device=action_device,
            vision_device=vision_device,
            action_device=action_device,
            push_to_hub=False,
            vision_checkpoint=str(Path(vision_path).resolve()),
            action_checkpoint=str(Path(action_path).resolve()),
        )
        del vision, action
        policy = cls(config)
        policy._loaded = True
        return policy

    def __init__(self, config, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.model = (
            SplitPolicy(ModelConfig(**config.model), initialize_pretrained=False)
            if config.execution_mode == "whole"
            else None
        )
        self.requires_grad_(False)
        self.eval()
        self._loaded = False
        self._engine = None
        self._split = None
        self._episode = 0

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        if kwargs.pop("strict", True) is not True:
            raise ValueError("Strict loading is mandatory")
        given_config = kwargs.get("config")
        config = given_config or PreTrainedConfig.from_pretrained(path, local_files_only=True)
        if config.execution_mode == "split":
            policy = cls(config)
            validate_v3(config.checkpoint_metadata)
            from ._impl.checkpoint import load_pair

            for field in ("vision_checkpoint", "action_checkpoint"):
                value = Path(getattr(config, field))
                if not value.is_absolute():
                    setattr(config, field, str((Path(path) / value).resolve()))
            vision, action = load_pair(config.vision_checkpoint, config.action_checkpoint)
            if action["metadata_id"] != config.checkpoint_metadata["metadata_id"]:
                raise ValueError("Split descriptor metadata mismatch")
            del vision, action
            policy._loaded = True
            return policy
        policy = super().from_pretrained(path, strict=True, **kwargs)
        meta = policy.config.checkpoint_metadata
        validate_v3(meta)
        if tensor_id(policy.model.state_dict()) != meta["bundle_id"]:
            raise ValueError("Native export bundle differs from its metadata")
        if policy.config.execution_mode == "split":
            for field in ("vision_checkpoint", "action_checkpoint"):
                value = Path(getattr(policy.config, field))
                if not value.is_absolute():
                    setattr(policy.config, field, str((Path(path) / value).resolve()))
        policy.model.to(policy.config.device).eval().requires_grad_(False)
        policy._loaded = True
        return policy

    def _predictor(self):
        self._require_loaded()
        if self.config.execution_mode == "split":
            if self._split is None:
                self._split = SplitPredictor(
                    self.config.vision_checkpoint,
                    self.config.action_checkpoint,
                    vision_device=self.config.vision_device,
                    action_device=self.config.action_device,
                    enforce_deadlines=self.config.runtime_mode == "live_confirmed",
                )
            return self._split
        predictor = WholePredictor.__new__(WholePredictor)
        predictor.model, predictor.meta = self.model, self.config.checkpoint_metadata
        predictor.device, predictor.last_diagnostic = self.config.device, {}
        predictor.enforce_deadlines = self.config.runtime_mode == "live_confirmed"
        return predictor

    def _require_loaded(self):
        if not self._loaded:
            raise ValueError(
                "Load a trained version-3 export; random configuration cannot control a robot"
            )

    def _observation(self, batch, *, live=False):
        state = torch.as_tensor(batch["observation.state"]).detach().cpu().numpy().reshape(-1, 8)
        if len(state) != 1:
            raise ValueError("Runtime requires one coherent observation")
        if "task_id" in batch:
            task_tensor = torch.as_tensor(batch["task_id"])
            if task_tensor.is_floating_point() or task_tensor.dtype == torch.bool:
                raise ValueError("task_id must be an integer vocabulary index")
            task = int(task_tensor.reshape(-1)[0])
        elif self.config.default_task_id is not None:
            task = self.config.default_task_id
        else:
            text = batch.get("task")
            text = text[0] if isinstance(text, (list, tuple)) else text
            task = self.config.checkpoint_metadata["tasks"].index(text)
        if live and not all(
            key in batch for key in ("observation.capture_monotonic_s", "observation.frame_id")
        ):
            raise ControlledStop("Actual aligned source timestamp and frame sequence are required")
        captured = float(
            torch.as_tensor(
                batch.get("observation.capture_monotonic_s", time.monotonic()), dtype=torch.float64
            ).reshape(-1)[0]
        )
        frame = int(torch.as_tensor(batch.get("observation.frame_id", 0)).reshape(-1)[0])
        measured_pose = batch.get("observation.fr3.O_T_EE")
        measured_dq = batch.get("observation.fr3.dq")
        if live and (measured_pose is None or measured_dq is None):
            raise ControlledStop("Live posture/trace monitoring needs actual O_T_EE and dq")
        measured_pose = (
            None if measured_pose is None else torch.as_tensor(measured_pose).cpu().numpy().reshape(4, 4)
        )
        measured_dq = (
            None if measured_dq is None else torch.as_tensor(measured_dq).cpu().numpy().reshape(7)
        )
        return Observation(
            state[0],
            {name: batch[self.config.image_key(name)] for name in CAMERAS},
            captured,
            frame,
            episode_id=str(self._episode),
            task_id=task,
            measured_pose=measured_pose,
            measured_dq=measured_dq,
            source_metadata=getattr(self, "_bridge_metadata", None),
        )

    def predict_action_chunk(self, batch, **kwargs):
        """Absolute native targets [1,16,8], restored using ONE source anchor."""
        self._require_loaded()
        if kwargs:
            raise ValueError(
                "Use Observation(seed=...) and offline predictor for explicit sampling control"
            )
        return torch.from_numpy(self._predictor()(self._observation(batch))).float()[None]

    def select_action(self, batch):
        self._require_loaded()
        if self.config.runtime_mode != "live_confirmed":
            raise ControlledStop("Default export is offline-only; use predict_action_chunk/replay")
        if self.config.checkpoint_metadata.get("test_fixture"):
            raise ControlledStop("Synthetic test fixtures are not deployment weights")
        if self._engine is None:
            guard = CommandGuard(GuardConfig(**self.config.guard), live=True)
            predictor = self._predictor()
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            trace = TraceWriter(Path(self.config.trace_root) / f"live_{stamp}")
            self._engine = AsyncEngine(predictor, guard=guard, trace=trace)
        result = self._engine.tick(self._observation(batch, live=True))
        return None if result is None else torch.from_numpy(result)[None]

    def notify_action_executed(self, action, observation=None, *, sent_at=None, transport_metadata=None):
        del observation
        if self._engine is None:
            raise ControlledStop("No live command was staged")
        if self._engine.trace and transport_metadata is not None:
            self._engine.trace.emit("actual_transport", **transport_metadata)
        self._engine.acknowledge(torch.as_tensor(action).cpu().numpy().reshape(8), sent_at=sent_at)

    def reset(self):
        if hasattr(self, "_episode"):
            self._episode += 1
        if getattr(self, "_engine", None):
            self._engine.reset()

    def close(self):
        if self._engine:
            self._engine.close()
            self._engine = None
        if self._split:
            self._split.close()
            self._split = None

    def forward(self, batch):
        raise NotImplementedError("Train with the audited delta training project")

    def get_optim_params(self):
        raise NotImplementedError("Train with fr3delta train")
