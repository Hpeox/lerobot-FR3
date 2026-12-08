# FR3 Global-Local ACT

三个装配任务共用一套模型定义和离线推理入口，各自使用独立的权重和训练集归一化统计。模型由 Top、Side 两路 DINOv2、两路腕相机 ResNet18 和接收四个相机 token 的 ACT 组成。

## 放置权重

每个任务从原训练项目的对应 checkpoint 中选取一组权重，保留文件名。

| 任务 | 推荐来源 | 本目录中的目标位置 |
| --- | --- | --- |
| 16mmbar | `outputs/16mmbar/checkpoints/best/` | `weights/16mmbar/` |
| gear | `outputs/gear/checkpoints/best/` | `weights/gear/` |
| 16mmpeg | `outputs/16mmpeg/checkpoints/best/` | `weights/16mmpeg/` |

- 完整推理使用 `full_policy.pt`。
- 拆分推理使用同一 checkpoint 的 `visual_encoder.pt` 和 `action_policy.pt`。
- 两种模式都需要时放入以上三个文件。配置和每个任务的 `normalization_stats.json` 已包含在本目录，`training_state.pt` 用于原项目续训。

`best` 按固定验证集的归一化动作 L1 选出。也可以选择该任务的固定步数 checkpoint。每个 `.pt` 都超过 GitHub 普通 Git 的 100 MiB 单文件上限。若要提交权重，本目录已为上述权重路径声明 Git LFS。只提交源代码时，可把权重复制到部署机器。 [GitHub 大文件说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

## 离线推理

使用 Python 3.12。已验证的环境为 PyTorch 2.7.1、TorchVision 0.22.1 和 Transformers 5.2.0。PyTorch 和 TorchVision 安装所需的 CPU 或 CUDA 构建，然后安装本目录的其他依赖。该入口可独立运行，直接从 checkpoint 装载视觉和动作权重。

~~~bash
policy=src/lerobot/policies/fr3_global_local_act
python -m pip install -r "$policy/requirements-inference.txt"
python "$policy/infer.py" 16mmbar obs.npz bar_actions.npy --mode full --device cuda --precision fp16
python "$policy/infer.py" gear obs.npz gear_actions.npy --mode split --device cuda --precision fp16
python "$policy/infer.py" 16mmpeg obs.npz peg_actions.npy --mode full --device cpu
~~~

`obs.npz` 包含同一时刻的四张 RGB uint8 图像 `top`、`side`、`wrist_left`、`wrist_right`，每张为 `(480,640,3)`。腕相机顺序为 wrist1、wrist2。另提供 `state`，依次是 7 个实际关节位置（rad）、7 个实际关节速度（rad/s）及原始 Robotiq `gPO`，形状为 `(15,)`。四路图像和状态也可同时提供同样大小的批维。固定 ROI 和缩放规则见 `image_preprocessing.yaml`。

输出 `.npy` 形状为 `(B,30,8)`。前 7 维为绝对 FR3 关节目标（rad），第 8 维为 GELLO 夹爪张开比例，0 表示闭合，1 表示张开。离线调用可用 `OfflinePolicy.next_action()` 消费动作队列，默认每 5 步重新预测，支持 1、3、5、10 步，用 `reset()` 清空队列。通过 `--weights-dir` 可以直接读取已有 checkpoint 的模型文件，任务归一化统计仍取本目录对应任务。

`act_core.py` 保留训练所用 LeFlexiTac ACT 编码器和解码器，部署时输入零潜变量。`policy.py` 保留本项目的视觉结构与权重名称，支持严格装载原始 checkpoint。该入口处理保存的观测。 [LeFlexiTac 训练提交](https://github.com/TNA001-AI/lerobot_tactile/commit/6e59779ac4a711155474477e7ab6997d7160ead0)

用三个任务的实际 checkpoint 和各自的一帧验证观测核对过 CPU FP32 完整及拆分输出，三者均与原工程推理逐元素一致。16mmpeg 的 CUDA FP16 完整及拆分推理也在 RTX A6000 上通过同样的对照。
