# π₀.₅ Windows 推理 / Linux SO-101 执行交接

> **更新（RTC）**：Linux `so101_bridge`（`ros2_inference` 分支）已实现本文契约，并新增 RTC 契约：bridge 发布 `/so101/policy_cursor`（`TimeReference`），Windows 默认发布 `frame_id=policy_action_rtc:<delay>:<source>`、`header.stamp`=Jetson 观测时间的 40 点轨迹。下文的 `stamp=0`、15 点内容是旧版 `--no-rtc` 契约。完整说明见 README 的 “实时动作块（RTC）” 一节。

这份文档交给 Linux 侧开发 agent。目标是让 Windows 电脑常驻运行 LeRobot π₀.₅，接收 Jetson 上的两路图像与 SO-101 follower 状态，每次生成一段关节目标轨迹，再由 Jetson 以 30 Hz 执行。当前仓库**没有 Linux ROS2 bridge 实现**，真实微调 checkpoint 也尚未提供；不能直接启用电机。

## 为什么修改

1. 本机 `pi05_base` 的 `config.json` 是三路图像、32 维状态、32 维动作，处理器统计量为空。它能完成 GPU 推理测试，但输出不是六关节的校准位置。
2. 旧 Windows 适配器用 `LeRobotDatasetMetadata` 重建处理器；π₀.₅ 需要使用微调 checkpoint 中保存的 tokenizer、状态归一化和动作反归一化。旧加载路径还会以 checkpoint 的 `float32` 配置构造模型，在 12 GB 显存上可能失败。
3. 用户在 RTX 5070 Ti Laptop 上测得预热后平均约 292 ms/次。旧服务器的 250 ms 结果时限会丢弃新动作；`select_action()` 又缓存 50 步，按 30 Hz 单步发布会在每次重算时造成长间隙。
4. 旧消息 `/so101/policy_action` 是单个 `JointState`，没有动作块内的时间信息。改用 ROS2 标准 `trajectory_msgs/msg/JointTrajectory`，由 Jetson 负责稳定播放。

## Windows 已改内容

- `policy.py` 只接受**本地、已微调**的 π₀.₅ checkpoint。启动前验证 `config.json` 的相机键为 `observation.images.head` 和 `observation.images.wrist`，`observation.state`/`action` 都为六维；数据集 `meta/info.json` 的状态和动作名称都必须按下方六关节顺序排列。基座模型、GR00T checkpoint、12 维 padding 数据集会被拒绝。
- 加载模型前设置 `config.device="cuda"`、`config.dtype=torch.bfloat16`；使用 checkpoint 自带的 `policy_preprocessor.json` 和 `policy_postprocessor.json`。检查权重加载成功标记，避免 LeRobot 加载异常后意外运行随机初始化模型。
- 每次输入包含 RGB `head`/`wrist` 图像、六维状态、固定任务文字；调用 `predict_action_chunk()`，对整个动作块做 checkpoint 后处理，只保留前 `--chunk-steps` 步，并逐步校验六维且数值有限。
- `server.py` 默认以 `--infer-hz 3` 计算，每块取 `--chunk-steps 15`，按 `--control-hz 30` 生成每点相对时间。输入消息接收年龄上限为 250 ms，推理完成后同一批输入的年龄上限为 500 ms；时间戳最大偏差为 100 ms。超限则不发布。
- Windows 不再发布单步 `/so101/policy_action`，改为 `/so101/policy_trajectory`。旧 Linux 执行节点必须按下述契约更新。

## ROS2 传输契约

| 方向 | Topic | 消息 | 要求 |
| --- | --- | --- | --- |
| Jetson → Windows | `/so101/head/image/compressed` | `sensor_msgs/msg/CompressedImage` | OAK-D head RGB；JPEG/PNG 编码；`header.stamp` 为 Jetson 采集时间 |
| Jetson → Windows | `/so101/wrist/image/compressed` | `sensor_msgs/msg/CompressedImage` | wrist RGB；时间戳同上 |
| Jetson → Windows | `/so101/joint_states` | `sensor_msgs/msg/JointState` | 六个 LeRobot 校准 `.pos`，可按 name 重排；与图像同一采样时刻 |
| Windows → Jetson | `/so101/policy_trajectory` | `trajectory_msgs/msg/JointTrajectory` | `joint_names` 为以下固定顺序；默认 15 个目标点；`header.frame_id="policy_action"`，`header.stamp=0` |

固定关节顺序：

```text
shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos,
wrist_flex.pos, wrist_roll.pos, gripper.pos
```

默认轨迹点 0 的 `time_from_start=0`，点 1 为约 33.333 ms，点 14 为约 466.667 ms。轨迹是**绝对目标位置**，不是速度，也不是电机 ticks。Windows 使用 reliable、depth 1 发布轨迹；图像和状态订阅使用 ROS2 sensor-data QoS。Linux 侧订阅 QoS 必须兼容。ROS2 两端需同一 `ROS_DOMAIN_ID`、兼容 DDS/RMW，并验证有线网络双向发现。

## Linux agent 需要实现

1. **一个 `robot_bridge` 节点持有 follower 串口和相机。** 不要让发布节点和执行节点分别连接同一 SO-101。使用与训练采集相同的 LeRobot 校准、图像方向、RGB 颜色顺序、关节单位和 30 Hz 频率。
2. 读取 follower 观测后，用同一 Jetson ROS 时间戳发布两张压缩图像和一条 `JointState`。`JointState.name` 必须包含上方六个名称；`position` 是 LeRobot `.pos` 值。发布端应只保留最新帧，避免排队发送旧图像。
3. 订阅 `/so101/policy_trajectory`，验证 `frame_id`、关节名称与顺序、点数、每点六个有限数值、`time_from_start` 严格递增且与预期 30 Hz 相符。**收到新轨迹时替换未执行的旧轨迹**；以 Jetson 本地单调时钟记录接收时刻，并依 `time_from_start` 调度，不依赖 Windows 与 Jetson 的时钟同步。
4. Linux 的 30 Hz 执行循环应独立于相机发布及 ROS 回调。执行前应用关节范围、单步变化和速度限制；控制权切换、人工急停优先于 policy。轨迹耗尽或持续约 600 ms 未收到新轨迹时停止消费旧动作，进入预先定义的安全保持/停止状态。不要反复发送最后一个目标来伪装成新动作。
5. 首轮只记录轨迹，不调用 `send_action()`；检查名称、单位、数值范围、相邻目标变化、超时和断网行为。之后再做低速、电机有人看护测试。ROS2 `JointTrajectory` 的 `header.stamp=0` 表示 Windows 不提供可跨机比较的绝对开始时间；接收端以本地接收时间作为播放起点。

## 训练与部署输入必须一致

H200 微调时要保存完整 LeRobot π₀.₅ `pretrained_model` 目录，而不只是 `model.safetensors`。Windows 需要四个文件：`config.json`、`model.safetensors`、`policy_preprocessor.json`、`policy_postprocessor.json`。还要提供对应数据集根目录下的 `meta/info.json`。当前 `dataset/Gr00t1029` 只有 `meta/` 且状态/动作为 12 维，不能作为该服务的六关节 π₀.₅ 数据集。

训练时相机 feature 必须命名为 `observation.images.head`、`observation.images.wrist`，状态/动作 feature 都为按固定顺序排列的六维 `.pos`。checkpoint 的处理器应包含状态量化归一化统计和动作反归一化统计。训练任务文字与 Windows `--task` 必须一致。若训练时改用别的相机名、关节表示、相对动作或轨迹频率，必须同时修改 Windows 适配器与本文契约，不能仅改启动路径。

## 默认时间关系与限制

单次 π₀.₅ 推理实测约 292 ms；Windows 默认每 333 ms 请求一次新动作块，每块包含 500 ms 的 30 Hz 目标。因此新块正常情况下会覆盖旧块未执行的尾部。这个设计给推理和网络留出约 200 ms 缓冲，但仍需真实图像、ROS2 传输和 Linux 执行端联调。当前的 292 ms 来自虚拟 224×224 图像；真实端到端延迟未测。

Windows 当前虚拟环境可以导入 LeRobot，**不能导入 `rclpy` 或 `sensor_msgs`**。必须安装并加载与 Python 环境兼容的 Windows ROS2，再执行跨机测试。验证顺序：静态单元测试 → checkpoint 预检 → ROS2 topic 互通 → 轨迹只记录 → 安全限幅与超时 → 电机执行。
