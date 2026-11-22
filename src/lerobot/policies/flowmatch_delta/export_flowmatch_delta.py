"""Native v3 folder export. Only a new explicit output directory is written."""

from ._impl.checkpoint import export_components, inference_metadata, load_whole
from ._impl.io import new_directory, read_json, write_json
from ._impl.safety import GuardConfig
from .configuration_flowmatch_delta import FlowMatchDeltaConfig
from .modeling_flowmatch_delta import FlowMatchDeltaPolicy
from .processor_flowmatch_delta import make_flowmatch_delta_pre_post_processors


def export_native(checkpoint, output, *, execution_mode="whole", calibration=None, task_id=None):
    model, payload = load_whole(checkpoint)
    if execution_mode not in ("whole", "split"):
        raise ValueError("Expected whole or split")
    guard = read_json(calibration) if calibration else GuardConfig().__dict__.copy()
    if calibration:
        GuardConfig(**guard).require_live_calibration()
    folder = new_directory(output)
    config = FlowMatchDeltaConfig(
        model=payload["config"],
        checkpoint_metadata=inference_metadata(payload),
        camera_map=payload["mapping"]["camera_map"],
        default_task_id=task_id,
        guard=guard,
        execution_mode=execution_mode,
        runtime_mode="offline",
        device="cpu",
        push_to_hub=False,
        vision_checkpoint="components/vision.pt",
        action_checkpoint="components/action.pt",
    )
    config.save_pretrained(folder)
    if execution_mode == "whole":
        policy = FlowMatchDeltaPolicy(config)
        policy.model.load_state_dict(model.state_dict(), strict=True)
        policy._loaded = True
        policy.save_pretrained(folder)
    else:
        export_components(payload, folder / "components")
    pre, post = make_flowmatch_delta_pre_post_processors(config)
    pre.save_pretrained(folder)
    post.save_pretrained(folder)
    write_json(
        folder / "export_receipt.json",
        {
            "format_version": 3,
            "execution_mode": execution_mode,
            "bundle_id": payload["bundle_id"],
            "metadata_id": payload["metadata_id"],
            "source_step": payload["step"],
            "runtime_mode": "offline",
            "default_task_id": task_id,
            "weights_updated": False,
            "hardware_connected": False,
        },
    )
    return folder
