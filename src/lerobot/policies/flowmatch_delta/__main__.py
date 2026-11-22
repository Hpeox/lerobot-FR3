"""Policy-only tools. Hardware import occurs only in the explicitly admitted live command."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="FR3 measured-anchor delta policy, checkpoint v3")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--checkpoint", required=True)
    export = commands.add_parser("export")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--execution-mode", choices=("whole", "split"), default="whole")
    export.add_argument("--task-id", type=int)
    export.add_argument("--calibration")
    live = commands.add_parser("live")
    live.add_argument("--policy-path", required=True)
    live.add_argument("--allow-robot-motion", action="store_true")
    live.add_argument("rollout_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "inspect":
        import torch

        from ._impl.checkpoint import tensor_id, validate_v3

        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        validate_v3(payload)
        if tensor_id(payload["model"]) != payload["bundle_id"]:
            raise ValueError("Whole model identity mismatch")
        result = {
            key: payload[key]
            for key in (
                "format_version",
                "action_representation",
                "anchor",
                "step",
                "config",
                "tasks",
                "mapping",
                "filter",
                "bundle_id",
                "metadata_id",
            )
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "export":
        from .export_flowmatch_delta import export_native

        print(
            export_native(
                args.checkpoint,
                args.output,
                execution_mode=args.execution_mode,
                calibration=args.calibration,
                task_id=args.task_id,
            )
        )
    elif args.command == "live":
        if not args.allow_robot_motion:
            raise ValueError("No robot is opened without --allow-robot-motion")
        from ._impl.io import read_json
        from ._impl.safety import GuardConfig

        config = read_json(Path(args.policy_path) / "config.json")
        GuardConfig(**config["guard"]).require_live_calibration()
        extra = args.rollout_args[1:] if args.rollout_args[:1] == ["--"] else args.rollout_args
        if any(
            value.startswith(("--policy.", "--fps", "--interpolation_multiplier", "--inference."))
            for value in extra
        ):
            raise ValueError("Passthrough cannot override admitted policy/FPS/interpolation/backend")
        from .runtime_bridge import install_field_runtime_bridge

        install_field_runtime_bridge()
        import runpy
        import sys

        sys.argv = [
            "lerobot-rollout",
            f"--policy.path={args.policy_path}",
            "--policy.runtime_mode=live_confirmed",
            "--fps=30",
            "--interpolation_multiplier=1",
            "--inference.type=sync",
            *extra,
        ]
        runpy.run_module("lerobot.scripts.lerobot_rollout", run_name="__main__")


if __name__ == "__main__":
    main()
