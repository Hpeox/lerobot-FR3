# FlowMatch Delta：FR3增量策略

这是旧flowmatch绝对动作策略之后的新策略，类型为flowmatch_delta。
本文件夹包含推理所需实现，可独立放在src/lerobot/policies/下；
不需要安装原fr3delta训练项目，不覆盖旧flowmatch，不修改其他策略或工厂文件。
包含显著AI辅助实现，非官方OpenPI权重。许可和官方依据见NOTICE.md / REFERENCES.md。

## 本次训练与权重

用户报告本次训练正常结束：20轮、75,280次优化器更新、1,204,360次窗口抽取。
代码交接包不包含新权重。已读取三份真实checkpoint，并完成11条轨迹、每条32点、基准种子101/202/303的离线复核。整体与匹配组件在保存的真实RGB上输出一致；实际步数、bundle与评估结果见MODEL_RELEASE.json。尚未验证真机任务成功率。

| 保存文件 | 内容 | 用途 |
|---|---|---|
| best_action.pt | 普通权重中前4步生成关节MAE最低的checkpoint | 离线候选 |
| best_ema.pt | EMA权重中同指标最低的checkpoint | 离线候选 |
| last_resume.pt | 第75,280步普通权重、优化器、EMA和恢复状态 | 恢复训练／提取最终普通权重 |

最佳checkpoint可能早于最后一步；best_ema与best_action也须比较实际指标，
不能仅凭文件名认定其中一个适合部署。每轮只保存验证JSON，最佳文件会被覆盖更新；
这次训练并非留下20份checkpoint。

prepare_weights.py可以只用CPU把上述三份整理为best_action / best_ema / final三组。
每组都有policy.pt整体模型及components/vision.pt、action.pt独立组件；
原训练checkpoint不改动。final提取的是最后普通模型，不是最后EMA。
恢复优化器不会进入导出的推理权重。MODEL_INDEX.json和model_info.json记录实际步数、
bundle、统计、映射、过滤条件及SHA256；配对必须来自同一组。

在原训练服务器运行此文件不需要安装LeRobot：

~~~bash
.venv/bin/python src/lerobot/policies/flowmatch_delta/prepare_weights.py \
  --run-dir outputs/实际训练目录 \
  --output outputs/new_weight_delivery
~~~

若该文件被单独上传到scripts/prepare_weights.py，直接改用该路径。
只下载了两份最佳权重时，增加--variants best_action best_ema。
不将pt/safetensors上传到Git代码目录；权重单独拷贝，或后续作为GitHub Release附件分发。

## 模型与物理语义

- 四路共享SigLIP base patch16-224；12层、宽768，官方PIL像素处理，输入完整RGB。
- side=cam3，top=cam4，wrist1=cam1，wrist2=cam2；实际输入键见checkpoint mapping。
- 独立动作流模块：宽256、6层、8头，预测16步，Euler流采样10步。
- 七关节标签：delta[t,k]=映射后的示教目标[t+k]-当前实测q[t]。
  整块反归一化、用同一个观测基准恢复一次绝对关节目标；出队时不再次累加。
- 夹爪训练标签是连续张开比例：0闭1开。驱动输出为gPO/255：0开1闭。
- 输入state为七个实测关节角rad及实测gPO/255；输出为七个绝对关节目标rad及目标gPO/255。
- 训练沿用92/11轨迹划分；10°名义记录EE筛选的60,218/5,998个合格窗口，
  要求当前及未来完整16步实测和示教目标均合格。
- 视觉从旧100k初始化、全部有效视觉层微调，动作重新初始化；
  微批4/累积4、FP32、视觉3e-6、动作1e-4、预热/余弦、EMA/梯度裁剪。
- checkpoint中有10个任务ID。任务字符串必须与checkpoint完全对应；不重新编号。
  新接口不悄悄默认任务0。调用时显式给task_id，或传入checkpoint中的精确任务字符串。

旧100k的绝对动作checkpoint不能当成新增量模型，两个版本的vision/action不能混搭。

## 在LeRobot里读取

目标是已安装LeRobot0.6的Python3.12环境。可查看requirements-flowmatch_delta.txt；
保留现场已验收的PyTorch/CUDA组合。本机验证为Torch2.7.1 CPU / Transformers5.5.4，
不代表2080Ti已通过性能验收。

把本文件夹放入仓库src/lerobot/policies/后，显式导入会注册新策略：

~~~python
from lerobot.policies.flowmatch_delta import FlowMatchDeltaPolicy

# 整体：直接读训练checkpoint或prepare_weights导出的policy.pt
policy = FlowMatchDeltaPolicy.from_checkpoint(
    "/path/to/best_ema.pt",
    device="cuda",
    task_id=0,  # 0只作示例，请选实际任务
)
chunk = policy.predict_action_chunk(saved_batch)  # [1,16,8]，原生绝对目标
policy.close()
~~~

saved_batch["observation.state"]为[1,8]；四个RGB键使用checkpoint里的camera_map，
图片为[1,3,480,640] uint8或float[0,1]，必须为RGB，不能替换成BGR或局部ROI。
checkpoint的stats在策略内部使用，外部processor不再次归一化或加关节基准。

真正独立的视觉/动作进程：

~~~python
policy = FlowMatchDeltaPolicy.from_components(
    "/path/to/best_ema/components/vision.pt",
    "/path/to/best_ema/components/action.pt",
    vision_device="cuda",
    action_device="cuda",
    task_id=0,
)
try:
    chunk = policy.predict_action_chunk(saved_batch)
finally:
    policy.close()
~~~

视觉子进程只持有视觉模块，动作主进程只持有动作模块；完整uint8图像通过有界共享内存传递，
特征和小型元数据经Pipe传递。完整脚本中应放在if __name__ == "__main__"保护内，
防止spawn重入。拆分加载不承诺比整体更快，实际性能须测。

若需要标准config.json / model.safetensors及processor目录：

~~~bash
python -m lerobot.policies.flowmatch_delta export \
  --checkpoint /path/to/best_ema.pt --execution-mode whole \
  --output outputs/flowmatch_delta/native_whole

python -m lerobot.policies.flowmatch_delta export \
  --checkpoint /path/to/best_ema.pt --execution-mode split \
  --output outputs/flowmatch_delta/native_split
~~~

之后使用FlowMatchDeltaPolicy.from_pretrained目录读取。目录必须是新路径。
可以用--task-id明确固定任务；默认从batch的task_id或任务字符串读取。
所有工具写入路径限定在当前目录（或明确指定的FLOWMATCH_DELTA_ARTIFACT_ROOT）之下。

## 真机接口与边界

默认只允许离线predict_action_chunk；select_action默认拒绝运动。
新策略包含联合关节限位、实测包络、v/a/jerk、FR3位置相关速度界及工具轴朝下圆锥，
允许yaw；保留0.2s视觉和0.25s命令源年龄门限。
后台推理与带时间的队列/RTC软前缀改善动作衔接，不直接平均两条轨迹。

physical_calibration.example.json是未确认模板：真实flange_to_ee为null，
工具轴、基座方向、实际NUC版本和参数均须现场确认。名义数据筛选角度不是已标定的工件TCP角度。
超时、过期、无解和发送异常进入停止流程；这不等于真实机器人安全或任务成功已验证。

runtime_bridge.py针对已提供的现场instrumented FR3接口，读取
_flowmatch_last_metadata与_flowmatch_last_send，保留真实SHM发布时间、帧序号及本地接受时间，
保持float64关节目标并处理夹爪1/255量化。
仅拉取原始GitHub分支、缺少这些现场字段的部署副本，不能直接进入真机模式：
先由集成者保留/接入真实元数据和发送确认，缺失时会拒绝继续。
普通lerobot-rollout入口不会自动安装这个进程内适配器；显式live入口才会安装。

在已标定的原生导出目录上，未来可使用：

~~~bash
python -m lerobot.policies.flowmatch_delta live \
  --policy-path /path/to/admitted_native_export --allow-robot-motion -- \
  其余已验收的现场机器人参数
~~~

上述是接口形式，不是已填妥的真机命令。入口固定30Hz、同步发送外壳、插值倍率1；
模型在后台推理。实际2080Ti含RTC的P95≤100ms、真实发送节拍、NUC插值与停止/初始化路径
仍须验收。本次整理不连接机器人，也不更改现场参数。
