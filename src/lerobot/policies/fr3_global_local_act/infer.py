"""Predict a 30-step FR3 action chunk from an archived RGB observation."""
import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .policy import TASKS, OfflinePolicy, load_observation
else:
    from policy import TASKS, OfflinePolicy, load_observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("observation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights-dir", type=Path, help="Use weights from an existing checkpoint directory.")
    parser.add_argument("--mode", choices=("full", "split"), default="full")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    args = parser.parse_args()

    policy = OfflinePolicy(
        args.task, weights_dir=args.weights_dir, split=args.mode == "split",
        device=args.device, precision=args.precision,
    )
    images, state = load_observation(args.observation)
    prediction = policy.predict(images, state)
    with args.output.open("xb") as stream:
        np.save(stream, prediction.cpu().numpy())


if __name__ == "__main__":
    main()
