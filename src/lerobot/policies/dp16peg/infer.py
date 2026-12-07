"""Run the FR3 peg-in-hole policy on saved RGB observations."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from safetensors.torch import load_file
import torch
import yaml

from policy import ActionPolicy, DiffusionPolicy, ObservationHistory, VisualEncoder


CAMERAS = ("top", "side", "wrist_left", "wrist_right")
SIZES = ((336, 252), (336, 252), (320, 240), (320, 240))
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights"


def load_metadata(directory):
    config = yaml.safe_load((directory / "config.yaml").read_text())
    stats = json.loads((directory / "normalization_stats.json").read_text())
    return config, stats


def load_component(module, directory, name):
    path = directory / f"{name}.safetensors"
    with path.open("rb") as f:
        if f.read(8) == b"version ":
            raise RuntimeError(f"{path.name} is a Git LFS pointer. Fetch the weights with git lfs pull.")
    module.load_state_dict(load_file(path))
    return module


def load_policy(directory, device):
    """Assemble the full policy from the same EMA weights used in split inference."""
    config, stats = load_metadata(directory)
    model = DiffusionPolicy(config, stats)
    load_component(model.visual, directory, "visual_encoder")
    load_component(model.action, directory, "action_policy")
    return model.to(device).eval()


def load_split(directory, device):
    """Return standalone vision and action models for a two-frame streaming cache."""
    config, stats = load_metadata(directory)
    visual = load_component(VisualEncoder(config), directory, "visual_encoder")
    action = load_component(ActionPolicy(config, stats), directory, "action_policy")
    return visual.to(device).eval(), action.to(device).eval()


def load_observation(path, device):
    images = []
    with np.load(path, allow_pickle=False) as data:
        for name, size in zip(CAMERAS, SIZES, strict=True):
            rgb = data[name]
            if rgb.shape != (2, 480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"{name} must have shape (2, 480, 640, 3) and RGB uint8 dtype")
            resized = np.stack([cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in rgb])
            chw = np.ascontiguousarray(resized.transpose(0, 3, 1, 2))
            images.append(torch.from_numpy(chw).unsqueeze(0).to(device))
        state = np.asarray(data["state"], dtype=np.float32)
        if state.shape != (2, 15) or not np.isfinite(state).all():
            raise ValueError("state must be finite with shape (2, 15)")
    return tuple(images), torch.from_numpy(state).unsqueeze(0).to(device)


def predict_cached(visual, action, images, states, steps, noise):
    history = ObservationHistory(visual, action)
    for frame in range(states.shape[1]):
        history.append(tuple(x[:, frame] for x in images), states[:, frame])
    return history.predict(steps, noise)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path, help="NPZ containing two aligned frames")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("full", "split", "verify"), default="split")
    parser.add_argument("--steps", type=int, choices=(10, 20), default=20)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in the active PyTorch environment")
    if args.precision == "fp16" and device.type != "cuda":
        parser.error("FP16 requires a CUDA device")
    config, _ = load_metadata(args.weights)
    images, state = load_observation(args.observation, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn((len(state), config["horizon"], config["action_dim"]),
                        generator=generator, device=device)
    if args.mode in ("full", "verify"):
        model = load_policy(args.weights, device)
    if args.mode in ("split", "verify"):
        visual, action = load_split(args.weights, device)

    with torch.inference_mode(), torch.autocast(device.type, torch.float16, enabled=args.precision == "fp16"):
        if args.mode == "full":
            prediction = model.infer(images, state, args.steps, noise)
        else:
            prediction = predict_cached(visual, action, images, state, args.steps, noise)
        if not torch.isfinite(prediction).all().item():
            raise RuntimeError("policy returned a non-finite action")
        result = {
            "checkpoint_step": config["checkpoint_step"],
            "steps": args.steps,
            "space": "raw_gello",
            "actions": prediction.cpu().tolist(),
        }
        if args.mode == "verify":
            complete = model.infer(images, state, args.steps, noise)
            torch.testing.assert_close(complete, prediction, atol=1e-5, rtol=1e-5)
            result["full_split_max_abs_error"] = (complete - prediction).abs().max().item()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
