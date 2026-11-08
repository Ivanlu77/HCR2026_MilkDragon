# Windows π₀.₅ 推理服务器

本目录把 Windows 电脑作为 SO-101 follower 的 ROS2 推理节点。Jetson/Linux 发送 `head`、`wrist` 两路压缩图像和六关节状态；Windows 用**微调后的 LeRobot π₀.₅** 生成动作块，并发布 `JointTrajectory`；Jetson 以 30 Hz 执行。Linux 侧的明确开发契约见 [PI05_LINUX_HANDOFF.md](PI05_LINUX_HANDOFF.md)。

## 实时动作块（RTC，默认）

当前模型 `Pi05_rtc`（Linux 仓库 `models/Pi05_rtc`，复制到 Windows 即可）是用 `rtc_training_max_delay=15` 训练的 π₀.₅：状态/动作为 12 维，前 6 维是 SO-101 关节，后 6 维是恒为 0 的 `padding_*`；`chunk_size=40`。服务以 LeRobot 的 `trained` RTC 模式运行：

```text
Jetson 观测 (stamp T) + /so101/policy_cursor (T → 正在执行的块 P)
  → Windows 取 P 在 T 之后尚未执行的动作（模型空间）作为前缀，
    delay = ceil((实测往返 + transport margin) × 30 Hz)，上限 15
  → 推理：前 delay 步被硬性替换为前缀，其余为新预测
  → JointTrajectory: frame_id=policy_action_rtc:<delay>:<P 的 stamp>，
    header.stamp = 对齐到 P 的 30 Hz 网格的观测时间，40 点
  → Jetson 按自身时钟 stamp + time_from_start 执行，跳过传输中已过去的点
```

因为所有时间戳都来自 Jetson，两台电脑**无需时钟同步**。状态输入自动补 6 个 0，输出只取前 6 维。服务在机器人确认收到上一块（cursor 指向它）之后才开始下一次推理，最多等 `--confirm-timeout-ms`（250 ms）。若推理加传输超过 15 步（约 500 ms），续接块会被 Jetson 拒绝；启动预热会给出警告。`--no-rtc` 恢复旧的 15 点、`stamp=0` 契约。

运行 RTC 需要 Linux 端 `HCR_ws/lerobot` 同一版本的 LeRobot（含 `rtc_training_max_delay` 和 `RTCConfig(mode="trained")`），旧的 `d3793b7e` 无法加载该 checkpoint。

## 历史状态

- `trained_models/pi05_base` 是可做 GPU 冒烟测试的**基座模型**，它的三路图像、32 维状态/动作及空统计量不符合本服务的机器人输出要求；服务会拒绝加载它。
- `trained_models/Gr00t1029` 是 GR00T N1.5，不是 LeRobot π₀.₅；`dataset/Gr00t1029` 只有 metadata，且状态/动作为 12 维。它们不能作为本服务的 checkpoint 与训练数据路径。
- 尚无满足六维、双相机契约的 π₀.₅ 微调 checkpoint；也尚无 Linux `robot_bridge`。本机 `venv` 可以运行 π₀.₅ 冒烟测试，但当前未装 Windows ROS2 的 `rclpy`/`sensor_msgs`。因此真实 ROS2 端到端链路尚未验证。

## 文件与流程

- `policy.py`：预检 checkpoint、数据集 feature 名称、状态与动作统计量；以 CUDA BF16 加载模型与其自带处理器；生成六关节动作块。
- `server.py`：保存最新的三条 ROS2 观测，检查到达年龄与时间戳偏差，调用模型并发布轨迹。
- `protocol.py`：六关节名称、有限值校验、每个轨迹点的相对时间。

```text
Jetson 2×CompressedImage + JointState
  → Windows 检查时间戳/新鲜度 → π₀.₅ 推理约 292 ms
  → JointTrajectory (默认 15 点、30 Hz 相对时间)
  → Jetson 接收后按本地单调时钟执行、限幅、超时停止
```

默认 Windows 每 333 ms 产生一个新动作块，Linux 每 33.3 ms 播放一步。新块取代旧块未执行的尾部。一次 15 步轨迹约覆盖 500 ms，留出模型计算和网络缓冲。推理与执行频率是不同参数；不要把 `--infer-hz` 设置成 30。292 ms 是本机虚拟输入的预热后平均推理时间，未包含真实相机、ROS2 和执行延迟。

## 模型与数据要求

微调 checkpoint 目录必须含有 `config.json`、`model.safetensors`、`policy_preprocessor.json`、`policy_postprocessor.json`。数据集根目录必须有 `meta/info.json`，其中的 state/action feature 为六维，名称和顺序如下：

```text
shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos,
wrist_flex.pos, wrist_roll.pos, gripper.pos
```

checkpoint 的 `config.json` 类型须为 `pi05`，图像 feature 恰为 `observation.images.head` 与 `observation.images.wrist`，状态与动作 feature 都为六维；处理器须含状态归一化和动作反归一化统计量。推理时通过 `--task` 输入训练使用的任务描述。若微调模型使用不同名字、维度或动作语义，修改适配器和 Linux 契约后再部署；不要把 32 维基座输出截成前六维。

## Windows 准备

完整的分步安装说明（网络、ROS 2 Jazzy、Python 包、模型拷贝、启动与验证）见仓库根目录 [README.md](../README.md) 的 “Windows policy inference” 一节。要点：

- 在已加载 ROS 2 Jazzy（`ros2_env.txt`）的同一个 PowerShell / Python 中安装 CUDA PyTorch 与 LeRobot，**同一个 Python** 必须能导入 `torch`、`lerobot`、`rclpy`、`sensor_msgs`、`trajectory_msgs`。
- LeRobot 必须是提交 `dd5313e305ff7aaa5b6c7b4769d1b26650ce250b`（与 Jetson 相同），安装 `pip install -e ".[pi]"`；旧的 `d3793b7e` 无法加载 RTC checkpoint。
- 模型目录 `Pi05_rtc` 必须包含 `tokenizer\` 子文件夹。

在已加载 ROS2 环境的终端执行：

```powershell
python -c "import torch, lerobot, rclpy, sensor_msgs, trajectory_msgs; print(torch.cuda.is_available())"
python -m unittest discover -s local_inference_windows/tests -v
```

两端需设置相同 `ROS_DOMAIN_ID`，使用兼容的 DDS/RMW。网线直连或同一千兆交换机均可；例如 Jetson 为 `192.168.50.1/24`、Windows 为 `192.168.50.2/24`，直连网口无需默认网关。先互相 `ping`，再用 ROS2 talker/listener 验证双向发现。多网卡、VPN 与 Windows 防火墙可能影响 DDS 选网卡和发现。

## 启动

先在 Jetson 启动 `so101_bridge`，再在 Windows 启动服务。PowerShell 中先加载 ROS 2 环境（`ros2_env.txt`），进入仓库根目录，把路径换成实际模型位置，`--task` 换成训练数据集中的任务文字：

```powershell
$env:ROS_DOMAIN_ID = "10"
python -m local_inference_windows.server `
  --checkpoint D:\models\Pi05_rtc `
  --task "<与训练数据集相同的任务描述>" `
  --device cuda --infer-hz 3 --control-hz 30
```

RTC 默认每块发布 checkpoint 的全部 40 点；`--infer-hz 3` 使每块约执行 10 步后被下一块接替。`--dataset-root` 现在可选，只用于额外核对 `meta/info.json`。`--transport-margin-ms 60` 是在实测往返上额外预留的网络时间，`--confirm-timeout-ms 250` 是等待 Jetson 确认上一块的时间。

其他参数：`--max-age-ms 250` 检查推理开始时输入接收年龄，`--max-result-age-ms 500` 检查推理完成后同一输入年龄，`--max-skew-ms 100` 检查三条消息的采集时间戳偏差。结果超时或输入无效时不发布轨迹。

已缓存 PaliGemma tokenizer 后，可以在**确认缓存完整**的情况下设置 `$env:HF_HUB_OFFLINE="1"`，避免启动时检查 Hub；如果缓存不完整，离线模式会明确报错。不要把 Hugging Face 令牌写进代码。

## ROS2 消息

| 方向 | Topic | 类型 |
| --- | --- | --- |
| Jetson → Windows | `/so101/head/image/compressed` | `sensor_msgs/msg/CompressedImage` |
| Jetson → Windows | `/so101/wrist/image/compressed` | `sensor_msgs/msg/CompressedImage` |
| Jetson → Windows | `/so101/joint_states` | `sensor_msgs/msg/JointState` |
| Jetson → Windows | `/so101/policy_cursor` | `sensor_msgs/msg/TimeReference`（RTC） |
| Windows → Jetson | `/so101/policy_trajectory` | `trajectory_msgs/msg/JointTrajectory` |

两图像必须解码为与训练一致的 RGB；状态是 LeRobot 校准 `.pos`，不是原始 ticks 或擅自转换的弧度。三条观测都需带 Jetson 采集时间戳。RTC 轨迹的 `header.stamp` 是 Jetson 观测时间，点的 `time_from_start` 相对于该时间；旧版（`--no-rtc`）轨迹 `header.stamp=0`，相对于 Jetson 接收轨迹的时刻。Linux 端负责校验、限幅、控制权、急停和轨迹耗尽后的安全处理；详见交接文档。

## 验证次序

1. 单元测试和真实 checkpoint 预检；基座被拒绝是正确结果。
2. Windows 与 Jetson ROS2 topic 可见，三条观测名称、时间戳、图像颜色顺序与数据频率正确。
3. Linux 端只记录轨迹，不驱动电机；测量从相机采集到轨迹接收的端到端延迟。
4. Linux 实现关节限幅、速度限制、超时和急停，注入缺帧/断网验证。
5. 最后低速、短时、有人看护地进行电机测试。
