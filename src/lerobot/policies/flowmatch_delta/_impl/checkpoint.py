"""Strict legacy-100k admission and version-3 whole/split checkpoint contracts."""

from dataclasses import asdict
from pathlib import Path

import torch

from ._core.config import ModelConfig
from ._core.models import SplitPolicy
from .io import json_id, output_path, sha256, write_json
from .semantics import ANCHOR, RELATIVE, Normalizer

LEGACY_SHA = {
    "vision": "698b40396d140a343a4998a8fdd72d95c3018541b31d1ec6832c4d94754ebae7",
    "action": "ed6672115629b1233f0228d55b3bca93b0aef236242a585840498ae7b51b503d",
    "whole": "c4fea24085f8d1f41036e00294d0bceee2a4d5dd396fbacf99fd8aeaaf670db4",
}
LEGACY_BUNDLE = "c63e3a25e947188852e7af43c55cbec112cf9bf290b51a7ee5f474807950be93"


def tensor_id(weights):
    import hashlib

    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def contract(payload):
    keys = (
        "format_version",
        "action_representation",
        "anchor",
        "config",
        "stats",
        "tasks",
        "source_inventory",
        "manifest_id",
        "mapping",
        "filter",
        "nominal_hz",
        "step",
        "trained",
        "component_tensor_ids",
    )
    return {key: payload[key] for key in keys}


def inference_metadata(payload):
    """Never serialize optimizer/RNG tensors into a native JSON descriptor."""
    result = {
        **contract(payload),
        "metadata_id": payload["metadata_id"],
        "bundle_id": payload["bundle_id"],
    }
    if "test_fixture" in payload:
        result["test_fixture"] = payload["test_fixture"]
    return result


def validate_v3(payload, require_trained=True):
    if (
        payload.get("format_version") != 3
        or payload.get("action_representation") != RELATIVE
        or payload.get("anchor") != ANCHOR
    ):
        raise ValueError("Not a version-3 measured-anchor joint-delta checkpoint")
    if require_trained and (payload.get("trained") is not True or payload.get("step", 0) <= 0):
        raise ValueError("Untrained weights cannot be used for inference")
    cfg = ModelConfig(**payload["config"])
    if (
        len(payload["tasks"]) != cfg.num_tasks
        or len(set(payload["tasks"])) != cfg.num_tasks
        or payload["nominal_hz"] != 30.0
        or cfg.horizon != 16
        or cfg.flow_steps != 10
        or cfg.action_dim != 8
    ):
        raise ValueError("Task/horizon/time metadata mismatch")
    Normalizer(payload["stats"])
    if json_id(contract(payload)) != payload.get("metadata_id"):
        raise ValueError("Checkpoint metadata identity mismatch")
    return cfg


def load_component(path, kind, *, allow_legacy=True):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format_version") == 2:
        if (
            not allow_legacy
            or sha256(path) != LEGACY_SHA[kind]
            or payload.get("trained") is not True
            or payload.get("step") != 100000
            or payload.get("bundle_id") != LEGACY_BUNDLE
        ):
            raise ValueError("Legacy component is not the published original 100k asset")
        Normalizer(payload["stats"])
    else:
        validate_v3(payload)
        if tensor_id(payload["weights"]) != payload["component_tensor_ids"][kind]:
            raise ValueError("Component tensor identity mismatch")
    if payload.get("component") != kind or "weights" not in payload:
        raise ValueError("Wrong component kind")
    return payload


def legacy_meta(payload, mapping):
    return {
        **{k: v for k, v in payload.items() if k != "weights"},
        "mapping": mapping,
        "action_representation": "absolute_q7_open_fraction",
        "anchor": "none",
        "nominal_hz": 30.0,
    }


def new_delta_model(manifest, vision_checkpoint, *, device="cpu"):
    vision = load_component(vision_checkpoint, "vision")
    cfg = ModelConfig(**vision["config"])
    cfg.num_tasks, cfg.vision_trainable_layers = len(manifest["tasks"]), -1
    if list(vision["tasks"]) != list(manifest["tasks"]):
        raise ValueError("Vision source and delta manifest task vocabularies differ")
    model = SplitPolicy(cfg, initialize_pretrained=False)
    model.vision.load_state_dict(vision["weights"], strict=True)
    model.vision.set_finetuning(-1)
    return model.to(device)


def make_payload(model, manifest, step, *, trained=True, **extra):
    weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    components = {
        kind: {
            key.removeprefix(kind + "."): value
            for key, value in weights.items()
            if key.startswith(kind + ".")
        }
        for kind in ("vision", "action")
    }
    payload = {
        "format_version": 3,
        "action_representation": RELATIVE,
        "anchor": ANCHOR,
        "config": asdict(model.cfg),
        "model": weights,
        "stats": manifest["stats"],
        "tasks": manifest["tasks"],
        "source_inventory": manifest["source_inventory"],
        "manifest_id": manifest["manifest_id"],
        "mapping": manifest["mapping"],
        "filter": manifest["filter"],
        "nominal_hz": manifest["nominal_hz"],
        "step": int(step),
        "trained": bool(trained and step > 0),
        "component_tensor_ids": {kind: tensor_id(value) for kind, value in components.items()},
        "bundle_id": tensor_id(weights),
        **extra,
    }
    payload["metadata_id"] = json_id(contract(payload))
    return payload


def save_payload(path, payload):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    temporary.replace(path)
    return path


def load_whole(path, *, device="cpu"):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    payload.pop("optimizer", None)
    cfg = validate_v3(payload)
    if tensor_id(payload["model"]) != payload["bundle_id"]:
        raise ValueError("Whole model tensor identity mismatch")
    model = SplitPolicy(cfg, initialize_pretrained=False)
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval().requires_grad_(False), payload


def export_components(payload, output):
    from .io import new_directory

    validate_v3(payload)
    if tensor_id(payload["model"]) != payload["bundle_id"]:
        raise ValueError("Cannot export mismatched whole weights")
    folder = new_directory(output)
    common = inference_metadata(payload)
    files = {}
    for kind in ("vision", "action"):
        weights = {
            key.removeprefix(kind + "."): value
            for key, value in payload["model"].items()
            if key.startswith(kind + ".")
        }
        component = {**common, "component": kind, "weights": weights}
        path = save_payload(folder / f"{kind}.pt", component)
        files[kind] = {"file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size}
    write_json(
        folder / "manifest.json",
        {
            "format_version": 3,
            "bundle_id": payload["bundle_id"],
            "metadata_id": payload["metadata_id"],
            "action_representation": RELATIVE,
            "files": files,
        },
    )
    return folder


def load_pair(vision_path, action_path):
    vision, action = load_component(vision_path, "vision"), load_component(action_path, "action")
    keys = ("format_version", "config", "stats", "tasks", "source_inventory", "step", "bundle_id")
    if vision["format_version"] == 3:
        keys += ("metadata_id", "component_tensor_ids")
    if any(vision.get(key) != action.get(key) for key in keys):
        raise ValueError("Split bundle/config/action-representation mismatch")
    weights = {
        **{"vision." + k: v for k, v in vision["weights"].items()},
        **{"action." + k: v for k, v in action["weights"].items()},
    }
    if tensor_id(weights) != vision["bundle_id"]:
        raise ValueError("Split components do not reproduce their bundle")
    return vision, action
