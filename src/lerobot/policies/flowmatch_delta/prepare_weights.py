"""Standalone CPU-only checkpoint packaging; requires only torch/numpy and stdlib.

Run this FILE directly in the original training environment or on downloaded files.
It does not import LeRobot, instantiate a model, train, or open robot/data interfaces.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

REPRESENTATION = "measured_anchor_relative_q7_open_fraction"
ANCHOR = "measured_q_at_source_observation"
CONTRACT_KEYS = (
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
SOURCES = {"best_action": "best_action.pt", "best_ema": "best_ema.pt", "final": "last_resume.pt"}


def tensor_id(weights):
    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def metadata(payload):
    if (
        payload.get("format_version") != 3
        or payload.get("action_representation") != REPRESENTATION
        or payload.get("anchor") != ANCHOR
        or payload.get("trained") is not True
        or payload.get("step", 0) <= 0
    ):
        raise ValueError("Expected a trained v3 measured-anchor delta checkpoint")
    result = {key: payload[key] for key in CONTRACT_KEYS}
    digest = hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if digest != payload.get("metadata_id") or tensor_id(payload["model"]) != payload.get("bundle_id"):
        raise ValueError("Checkpoint metadata/model identity mismatch")
    result.update(metadata_id=payload["metadata_id"], bundle_id=payload["bundle_id"])
    if "test_fixture" in payload:
        result["test_fixture"] = payload["test_fixture"]
    return result


def save_pt(path, payload):
    with Path(path).open("xb") as stream:
        torch.save(payload, stream)
    return {"file": str(Path(path).name), "bytes": Path(path).stat().st_size, "sha256": file_hash(path)}


def prepare(run_dir, output, variants=("best_action", "best_ema", "final")):
    run_dir, output = Path(run_dir).resolve(strict=True), Path(output).resolve()
    if not variants or len(set(variants)) != len(variants) or any(v not in SOURCES for v in variants):
        raise ValueError("Choose distinct best_action / best_ema / final variants")
    if output == run_dir or output.is_relative_to(run_dir):
        raise ValueError("Use a new export directory outside the original training run")
    paths = [run_dir / SOURCES[variant] for variant in variants]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=False)
    entries = {}
    for variant, source in zip(variants, paths):
        before = source.stat()
        loaded = torch.load(source, map_location="cpu", weights_only=True)
        meta = metadata(loaded)
        whole = {**meta, "model": loaded["model"]}
        del loaded  # Optimizer/EMA/RNG state is deliberately absent from inference exports.
        folder = output / variant
        (folder / "components").mkdir(parents=True)
        whole_file = save_pt(folder / "policy.pt", whole)
        parts = {}
        for kind in ("vision", "action"):
            weights = {
                key.removeprefix(kind + "."): value
                for key, value in whole["model"].items()
                if key.startswith(kind + ".")
            }
            if tensor_id(weights) != meta["component_tensor_ids"][kind]:
                raise ValueError("Whole/component tensor identity mismatch")
            parts[kind] = save_pt(
                folder / "components" / f"{kind}.pt", {**meta, "component": kind, "weights": weights}
            )
        write_json(
            folder / "components/manifest.json",
            {
                "format_version": 3,
                "bundle_id": meta["bundle_id"],
                "metadata_id": meta["metadata_id"],
                "action_representation": REPRESENTATION,
                "files": parts,
            },
        )
        write_json(folder / "model_info.json", meta)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("Input checkpoint metadata changed during CPU packaging")
        entries[variant] = {
            "source_file": source.name,
            "source_step": meta["step"],
            "bundle_id": meta["bundle_id"],
            "metadata_id": meta["metadata_id"],
            "whole": whole_file,
            "components": parts,
            "source_bytes": before.st_size,
            "source_mtime_ns": before.st_mtime_ns,
            "source_size_mtime_unchanged": True,
        }
        print(json.dumps({"variant": variant, "step": meta["step"], "output": str(folder)}), flush=True)
        del whole, weights
    validation = []
    for path in sorted(run_dir.glob("validation_epoch_*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        validation.append(
            {
                "epoch": int(path.stem.rsplit("_", 1)[1]),
                "online": value["online"]["joint_mae_rad_trajectory_equal_weight"],
                "ema": value["ema"]["joint_mae_rad_trajectory_equal_weight"],
            }
        )
    if validation:
        write_json(
            output / "validation_summary.json",
            {
                "metric": "trajectory-equal-weight generated joint MAE, radians",
                "selection_window": 4,
                "epochs": validation,
                "online_best": min(validation, key=lambda x: x["online"]["4"]),
                "ema_best": min(validation, key=lambda x: x["ema"]["4"]),
                "closed_loop_task_success_established": False,
            },
        )
    receipt = {
        "format_version": 3,
        "variants": entries,
        "weights_updated": False,
        "optimizer_state_exported": False,
        "hardware_connected": False,
        "input_HDF5_read": False,
        "pairing_rule": "Use whole OR vision/action from the same variant and bundle",
    }
    write_json(output / "MODEL_INDEX.json", receipt)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--variants", nargs="+", choices=tuple(SOURCES), default=["best_action", "best_ema", "final"]
    )
    args = parser.parse_args(argv)
    print(prepare(args.run_dir, args.output, tuple(args.variants)))


if __name__ == "__main__":
    main()
