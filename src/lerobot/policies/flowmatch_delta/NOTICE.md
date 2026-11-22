# Attribution and evidence boundaries

- The copied architecture in _impl/_core was taken from the user's prior
  FlowMatch integration. Its action architecture derives from Meta's DiT,
  Copyright (c) Meta Platforms, Inc. and affiliates, CC BY-NC 4.0. Preserve
  LICENSE-DiT.txt. No blanket MIT/Apache relicensing is asserted.
- SigLIP uses the official Google pretrained architecture via HuggingFace
  Transformers. Existing fine-tuned weights remain unmodified inputs.
- The inference-time RTC equations are adapted from HuggingFace LeRobot RTC,
  Copyright HuggingFace Inc., Apache-2.0, based on Physical Intelligence's
  real-time-chunking-kinetix. Preserve LICENSE-LeRobot.txt.
- Data and model software are not a certified robot safety controller.
  Nominal-FK command checks and replay do not prove physical tracking, collision
  avoidance, TCP calibration, insertion accuracy, or task success.
- Significant AI assistance is disclosed. This project is a new implementation,
  not an official OpenPI/LeRobot release.

