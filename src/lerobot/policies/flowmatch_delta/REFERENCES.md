# Official sources

1. Franka FR3 kinematics:
   https://github.com/frankarobotics/franka_description/blob/main/robots/fr3/kinematics.yaml
2. Franka control requirements, FR3 limits and derivatives:
   https://frankarobotics.github.io/docs/robot_specifications.html
3. OpenPI relative actions, mask excluding the gripper:
   https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/transforms.py
4. RTC primary research and the original simulation:
   https://www.pi.website/research/real_time_chunking
   https://github.com/Physical-Intelligence/real-time-chunking-kinetix
5. HuggingFace LeRobot RTC guidance:
   https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/rtc/modeling_rtc.py
6. DiT adaLN-Zero architecture:
   https://github.com/facebookresearch/DiT
7. Official SigLIP model and Transformers implementation:
   https://huggingface.co/google/siglip-base-patch16-224
   https://github.com/huggingface/transformers/tree/main/src/transformers/models/siglip
8. Classical Diffusion Policy training EMA:
   https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/model/diffusion/ema_model.py

The actual legacy architecture files were copied read-only from the prior local
FlowMatch integration. Upstream FR3 baseline bdb548f3c91570f7a934f74aedf71d7f646006fc;
uploaded policy dfd1da26b4aa20ad56d4e65ade354d8e3a2170a3.
The local field snapshot contains additional bounded-command/expiry/trace changes.
Recorded file identities and numerical verification are in reports.

The new EMA schedule follows the documented inverse-power mechanism; the RTC
gradient is evaluated with requires_grad enabled before velocity evaluation.
These are explicit adaptations to this model, not claims of bitwise equivalence
to another policy's complete training or robot runtime.

