# FR3 16 mm Peg-in-Hole Diffusion Policy

离线推理包。正式训练完成 100,000 步，发布固定验证集上表现最好的 EMA 权重（第 14,000 步，噪声预测 MSE 为 0.01615046）。视觉和动作权重均为 FP32 safetensors，完整策略和拆分推理从同一份权重加载。版本和文件 SHA-256 见 `weights/manifest.json`。

## 下载与环境

在推理电脑上检出 `Hpeox/lerobot-FR3` 的 `fr3` 分支。以下命令从仓库根目录执行，只下载本策略的 LFS 文件。

```bash
policy='src/lerobot/policies/FR3 16 mm Peg-in-Hole Diffusion Policy'
git lfs pull --include="$policy/weights/*.safetensors"
```

使用已安装 CUDA PyTorch 的 Python 3.12 环境。项目训练和推理基线为 PyTorch 2.7.1、torchvision 0.22.1 和 CUDA 12.6，对应的 RTX 2080 Ti 推理模式为 FP16。以下是在新环境安装基线的命令。

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[diffusion]' -r "$policy/requirements-inference.txt"
```

## 推理

`obs.npz` 含 `top`、`side`、`wrist_left`、`wrist_right` 四个 `(2,480,640,3)` RGB uint8 数组，以及 `(2,15)` 的 `state`。两帧按旧到新排列。每帧状态依次为 FR3 七关节实测位置（rad）、七关节实测速度（rad/s）和原始 Robotiq `gPO`。腕部左路对应 `wrist1`，右路对应 `wrist2`。

```bash
python "$policy/infer.py" obs.npz --mode split --steps 20 --precision fp16
python "$policy/infer.py" obs.npz --mode full --steps 10 --precision fp16
python "$policy/infer.py" obs.npz --mode verify --steps 20 --precision fp16
```

输出为 `(1,4,8)` 的 JSON 动作序列，依次为当前帧起的四个动作。前七维是绝对关节目标（rad）。末维是 GELLO 夹爪张开比例，0 表示闭合，1 表示张开。此入口只在保存的观测上推理。

流式调用使用 `ObservationHistory`。每次新观测用 `append` 编码一次，`predict` 在 DDIM 去噪循环复用视觉特征，回合开始时用 `reset` 清理上下文。视觉特征为 512 维，动作模块接收两帧视觉和两帧 15 维状态。训练实现基于 LeFlexiTac 固定提交 `6e59779ac4a711155474477e7ab6997d7160ead0`。本目录复用 `fr3` 分支已有的 Diffusion U-Net 和 Spatial Softmax。
