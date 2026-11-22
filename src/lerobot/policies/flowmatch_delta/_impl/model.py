"""Whole and genuinely separate-module predictors. No robot/sensor imports."""

import time

import numpy as np
import torch

from ._core.config import ModelConfig
from ._core.models import ActionFlow
from ._core.siglip import SiglipVisionEncoder
from .checkpoint import legacy_meta, load_component, load_pair, load_whole
from .preprocessing import pixels
from .rtc import sample_flow
from .semantics import RELATIVE, Mapping, Normalizer, absolute_actions, relative_actions


def training_prefix(native, anchor, meta):
    """Reanchor OLD absolute native goals against the NEW observation, once."""
    mapping = Mapping.from_dict(meta["mapping"]["action_mapping"])
    mapped = np.array(native, dtype=np.float64, copy=True)
    mapped[..., 7] = (mapped[..., 7] * 255 - mapping.gpo_at_raw_zero) / (
        mapping.gpo_at_raw_one - mapping.gpo_at_raw_zero
    )
    if meta["action_representation"] == RELATIVE:
        return relative_actions(mapped, anchor)
    raw = mapped.copy()
    for joint, source in enumerate(mapping.joint_order):
        raw[..., source] = (mapped[..., joint] - mapping.offset_rad[joint]) / mapping.scale[joint]
    return raw


def sampled_targets(
    action_module, meta, state, visual, task_id, *, noise=None, prefix_native=None, prefix_weights=None
):
    device = next(action_module.parameters()).device
    raw_state = np.asarray(state, dtype=np.float64).reshape(1, 8)
    if not np.isfinite(raw_state).all() or not 0 <= raw_state[0, 7] <= 1:
        raise ValueError("Expected finite measured q + measured gPO/255")
    normalizer = Normalizer(meta["stats"])
    state_tensor = normalizer.normalize(
        torch.tensor(raw_state, dtype=torch.float32, device=device), "state"
    )
    tasks = torch.tensor([task_id], dtype=torch.long, device=device)
    if not 0 <= task_id < len(meta["tasks"]):
        raise ValueError("Unknown checkpoint task ID")
    prefix = weights = None
    if prefix_native is not None:
        representation = training_prefix(prefix_native, raw_state[0], meta)
        prefix = torch.tensor(
            normalizer.normalize(representation, "action"), dtype=torch.float32, device=device
        )[None]
        weights = torch.as_tensor(prefix_weights, dtype=torch.float32, device=device)[None]
    sampled = sample_flow(
        action_module,
        state_tensor,
        visual.to(device),
        tasks,
        noise=noise,
        prefix=prefix,
        prefix_weights=weights,
    )
    represented = normalizer.denormalize(sampled, "action").cpu().numpy()[0]
    if meta["action_representation"] == RELATIVE:
        mapped = absolute_actions(represented, raw_state[0])
    else:
        mapped = Mapping.from_dict(meta["mapping"]["action_mapping"]).map_training_targets(represented)
    native = Mapping.from_dict(meta["mapping"]["action_mapping"]).native_targets(mapped)
    if not np.isfinite(native).all():
        raise FloatingPointError("Nonfinite generated target")
    return native, represented


class WholePredictor:
    def __init__(self, path, *, device="cpu"):
        self.model, self.meta = load_whole(path, device=device)
        self.device = device
        self.enforce_deadlines = False
        self.last_diagnostic = {}

    def __call__(self, observation, prefix=None):
        started = time.monotonic()
        with torch.no_grad():
            image = pixels(observation.rgb, self.model.cfg.image_size)[None].to(self.device)
            task = torch.tensor([observation.task_id], device=self.device)
            visual = self.model.vision.encode(image, task)
        encoded = time.monotonic()
        if getattr(self, "enforce_deadlines", False) and encoded - observation.captured_at > 0.2:
            raise TimeoutError("Whole vision stage exceeded the original 0.2s source-image deadline")
        noise = fixed_noise(self.model.cfg, observation.frame_id, observation.seed, self.device)
        native, raw = sampled_targets(
            self.model.action,
            self.meta,
            observation.state,
            visual,
            observation.task_id,
            noise=noise,
            prefix_native=None if prefix is None else prefix[0],
            prefix_weights=None if prefix is None else prefix[1],
        )
        self.last_diagnostic = {
            "vision_s": encoded - started,
            "action_s": time.monotonic() - encoded,
            "raw_chunk": raw,
            "native_chunk": native,
            "noise": noise.cpu().numpy(),
        }
        return native

    def close(self):
        pass


class LegacyWholePredictor(WholePredictor):
    """Published 100k only. Kept distinct from genuinely retrained delta weights."""

    def __init__(self, path, mapping, *, device="cpu"):
        from ._core.models import SplitPolicy
        from .checkpoint import LEGACY_BUNDLE, LEGACY_SHA
        from .io import sha256

        if sha256(path) != LEGACY_SHA["whole"]:
            raise ValueError("Legacy whole checkpoint is not the original published 100k")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("step") != 100000 or payload.get("trained") is not True:
            raise ValueError("Legacy checkpoint metadata mismatch")
        self.meta = legacy_meta(payload, mapping)
        self.meta["bundle_id"] = LEGACY_BUNDLE
        self.model = SplitPolicy(ModelConfig(**payload["config"]), initialize_pretrained=False)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.to(device).eval().requires_grad_(False)
        self.device, self.last_diagnostic = device, {}


def fixed_noise(cfg, frame_id, seed, device):
    generator = torch.Generator(device="cpu").manual_seed(int(seed) + int(frame_id))
    return torch.randn((1, cfg.horizon, cfg.action_dim), generator=generator).to(device)


def vision_child(connection, rgb_buffer, lock, shape, path, device, threads):
    """Only this child holds vision weights. Raw uint8 pixels use shared memory."""
    import traceback

    try:
        torch.set_num_threads(threads)
        payload = load_component(path, "vision")
        cfg = ModelConfig(**payload["config"])
        module = SiglipVisionEncoder(cfg, initialize_pretrained=False)
        module.load_state_dict(payload.pop("weights"), strict=True)
        module.to(device).eval().requires_grad_(False)
        connection.send(("ready", None))
        shared = np.frombuffer(rgb_buffer, dtype=np.uint8).reshape(shape)
        while True:
            request = connection.recv()
            if request is None:
                break
            frame, task = request
            with lock:
                from .semantics import CAMERAS

                rgb = {name: shared[i].copy() for i, name in enumerate(CAMERAS)}
            started = time.monotonic()
            with torch.no_grad():
                x = pixels(rgb, cfg.image_size)[None].to(device)
                features = module.encode(x, torch.tensor([task], device=device)).cpu().numpy()
            connection.send(("result", (frame, features, time.monotonic() - started)))
    except BaseException:
        try:
            connection.send(("error", traceback.format_exc()))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


class SplitPredictor:
    """Main holds action only; spawned child holds vision only; bounded one request."""

    def __init__(
        self,
        vision_path,
        action_path,
        *,
        mapping=None,
        vision_device="cpu",
        action_device="cpu",
        cpu_threads=2,
        timeout_s=2.0,
        startup_timeout_s=120.0,
        enforce_deadlines=True,
    ):
        import multiprocessing as mp

        # Pair validation is performed before creating the independent workers.
        vision, action = load_pair(vision_path, action_path)
        action_weights = action["weights"]
        if action["format_version"] == 2:
            if mapping is None:
                raise ValueError("Legacy comparisons require the explicit verified mapping")
            action = legacy_meta(action, mapping)
        self.meta = {k: v for k, v in action.items() if k != "weights"}
        self.cfg = ModelConfig(**self.meta["config"])
        self.action = ActionFlow(self.cfg)
        self.action.load_state_dict(action_weights, strict=True)
        self.action.to(action_device).eval().requires_grad_(False)
        del vision, action, action_weights
        self.action_device, self.timeout_s = action_device, timeout_s
        self.device = f"vision={vision_device};action={action_device}"
        self.enforce_deadlines = enforce_deadlines
        context = mp.get_context("spawn")
        self.shape = (4, 480, 640, 3)
        self.rgb_buffer = context.RawArray("B", int(np.prod(self.shape)))
        self.lock = context.Lock()
        self.connection, child = context.Pipe()
        self.process = context.Process(
            target=vision_child,
            args=(
                child,
                self.rgb_buffer,
                self.lock,
                self.shape,
                str(vision_path),
                vision_device,
                cpu_threads,
            ),
            daemon=True,
        )
        self.closed = False
        self.process.start()
        child.close()
        try:
            self._receive(startup_timeout_s, "ready")
        except BaseException:
            self.close()
            raise
        self.last_diagnostic = {}

    def _receive(self, timeout, kind):
        if not self.connection.poll(timeout):
            raise TimeoutError("Vision worker deadline exceeded")
        actual, value = self.connection.recv()
        if actual != kind:
            raise RuntimeError(f"Vision worker {actual}: {value}")
        return value

    def __call__(self, observation, prefix=None):
        from .preprocessing import rgb_uint8
        from .semantics import CAMERAS

        if self.closed:
            raise RuntimeError("Predictor is closed")
        started = time.monotonic()
        shared = np.frombuffer(self.rgb_buffer, dtype=np.uint8).reshape(self.shape)
        with self.lock:
            for i, name in enumerate(CAMERAS):
                rgb = rgb_uint8(observation.rgb[name])
                if rgb.shape != self.shape[1:]:
                    raise ValueError("Expected original four 480x640 RGB images")
                shared[i] = rgb
        self.connection.send((observation.frame_id, observation.task_id))
        frame, visual, worker_s = self._receive(self.timeout_s, "result")
        if frame != observation.frame_id:
            raise RuntimeError("Cross-frame vision response")
        encoded = time.monotonic()
        if self.enforce_deadlines and encoded - observation.captured_at > 0.2:
            raise TimeoutError("Actual source observation exceeds 0.2s visual-age limit")
        noise = fixed_noise(self.cfg, observation.frame_id, observation.seed, self.action_device)
        native, raw = sampled_targets(
            self.action,
            self.meta,
            observation.state,
            torch.from_numpy(visual),
            observation.task_id,
            noise=noise,
            prefix_native=None if prefix is None else prefix[0],
            prefix_weights=None if prefix is None else prefix[1],
        )
        self.last_diagnostic = {
            "shared_memory_and_vision_s": encoded - started,
            "vision_worker_s": worker_s,
            "action_s": time.monotonic() - encoded,
            "raw_chunk": raw,
            "native_chunk": native,
            "noise": noise.cpu().numpy(),
        }
        return native

    def close(self):
        if getattr(self, "closed", True):
            return
        self.closed = True
        if self.process.is_alive():
            try:
                self.connection.send(None)
            except (OSError, EOFError):
                pass
            self.process.join(3)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(3)
        self.connection.close()
