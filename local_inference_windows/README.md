# 单 SO-101 follower：Windows 推理与 Linux ROS2 接口

当前分支的 `commands/record.sh` 使用 LeRobot `d3793b7e`，采集 `head`（OAK-D）和 `wrist` 两路 640×480 图像、单个 SO-101 follower，数据频率为 30 Hz。本目录的 Windows 程序按这套数据约定调用 LeRobot policy。Linux 端的发布和电机执行节点尚未编写；下面给出了它们的明确接口。

## 连接方式

Jetson 和 Windows 电脑用千兆网线直连，或接在同一千兆交换机。可先将网口设为 `192.168.50.1/24`（Jetson）和 `192.168.50.2/24`（Windows），不需要在这个网口上设置默认网关。互相 `ping` 后，再用 ROS2 的 talker/listener 验证双向发现和传输。两端设置相同的 `ROS_DOMAIN_ID`，采用兼容的 ROS2 发行版和同一种 DDS/RMW；检查 Windows 防火墙、网卡配置，以及 ROS2 没有被限定为仅本机发现。若有 Wi-Fi、VPN 等其他网卡，先排除 DDS 选错接口的问题。

## ROS2 消息契约

| 方向 | Topic | 类型 | 内容 |
| --- | --- | --- | --- |
| Jetson → Windows | `/so101/head/image/compressed` | `sensor_msgs/msg/CompressedImage` | `format="jpeg"` 或 `"png"`；解码后必须是训练时 `head` 对应的 RGB 图像 |
| Jetson → Windows | `/so101/wrist/image/compressed` | `sensor_msgs/msg/CompressedImage` | 同上，对应 `wrist` |
| Jetson → Windows | `/so101/joint_states` | `sensor_msgs/msg/JointState` | 六个 **LeRobot 校准后的 `.pos` 值**；不是原始电机 ticks，也不要擅自改成弧度 |
| Windows → Jetson | `/so101/policy_action` | `sensor_msgs/msg/JointState` | 六个 LeRobot `.pos` 目标值；`header.frame_id="policy_action"` |

六关节标准名称和顺序为：

```text
shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos,
wrist_flex.pos, wrist_roll.pos, gripper.pos
```

Windows 接收状态时按 `name` 重排，因此状态消息自身的顺序可以不同；动作消息始终按上面的顺序发布。两个相机和关节状态的 `header.stamp` 都必须是 **Jetson 上采集时的 ROS 时间**，且三者相差不超过默认 100 ms。Windows 侧只保留每个 topic 的最新消息；消息接收超过默认 250 ms、时间戳不匹配或数据非法时不发布动作。相机和状态使用 ROS2 sensor-data QoS。动作订阅端使用与发布端兼容的 QoS（Windows 发布端目前是 reliable、depth 1）。

`JointState` 在这里作为首版的六维命名向量载体。它不表达轨迹或速度；Linux 端必须把动作解释为**目标位置**，不能当速度命令。若以后需要动作批次、明确的有效期和执行确认，再引入专用消息包。

## Windows 启动

1. 安装与 Jetson 端兼容的 ROS2，并确保当前命令行的 `python` 能导入 `rclpy`、`sensor_msgs`。Windows 上 ROS2 与 Python 的版本必须匹配；不要在不兼容的独立 Python 环境中直接 `pip install rclpy`。
2. 在**同一个 Python 环境**安装 PyTorch（按显卡和 CUDA 版本选官方安装命令）、Pillow、NumPy，以及与本仓库一致的 LeRobot 提交 `d3793b7e`。本节点不需要 Windows 连接 Feetech 串口。
3. 把训练所得的 `pretrained_model` checkpoint 和训练数据集的 metadata（包括 `meta/info.json`、统计量）放到 Windows，或者确保 LeRobot 可以从 Hub 找到它们。启动前检查：

```powershell
python -c "import rclpy, sensor_msgs, torch, lerobot, PIL, numpy; print('imports OK')"
$env:ROS_DOMAIN_ID = '42'
python -m local_inference_windows.server --checkpoint C:\models\so101\pretrained_model --dataset your_name/my_dataset --device cuda
```

在仓库根目录运行以上命令。如果训练数据集只在本地，追加 `--dataset-root C:\data\my_dataset`，其中应有 `meta/` 目录。无 NVIDIA GPU 时用 `--device cpu`，但可能赶不上 30 Hz。`--hz`、`--max-age-ms` 和 `--max-skew-ms` 可调。必须使用与该 checkpoint 配套的训练数据集 metadata；程序启动时会检查动作维度名称及顺序是否为这六个关节。模型的输入图像尺寸和相机名称也必须与训练时一致。若 checkpoint 是历史版本且处理器无法从训练数据统计量重建，需要按该 checkpoint 的 LeRobot 版本调整 `policy.py`。

## Linux 端该怎么写

建议建两个 ROS2 Python 节点，运行在 Jetson 上。保持现有 LeRobot 版本和校准文件，不要绕过 LeRobot 自己转换 motor ticks。

### 1. `observation_publisher`

- 用与 `commands/record.sh` 相同的 follower ID、串口和两路相机配置创建 `SO101Follower`，`connect()` 后周期性调用 `get_observation()`。这个字典包含 `shoulder_pan.pos` 等六个校准位置，以及 `head`、`wrist` 图像。
- 每次读取后用同一个 ROS 时间戳填写三条消息的 `header.stamp`。先检查相机数组的颜色顺序；LeRobot 观测图像应按 RGB 传给编码器，OpenCV `imencode` 前应转为 BGR。图像按 checkpoint 要求的尺寸发布，不要无意改变裁切、旋转或镜像。
- 六个 `.pos` 值放入 `JointState.name` 和 `position`。三个 publisher 采用 sensor-data QoS，并使用最新帧队列，避免网络堵塞后补发旧图像。先以 10 Hz 验证，再尝试训练时的 30 Hz。
- **同一时刻只能有一个进程拥有相机和 follower 串口**。现有 `lerobot-record`、`lerobot-teleoperate` 或 Web 控制程序若占用设备，需要先退出或统一到同一个机器人驱动节点。

关键映射示意：

```python
obs = robot.get_observation()
stamp = node.get_clock().now().to_msg()
state = JointState()
state.header.stamp = stamp
state.name = list(JOINT_NAMES)
state.position = [float(obs[name]) for name in JOINT_NAMES]
# 对 obs["head"]、obs["wrist"] 分别编码为 CompressedImage；
# 两条图像消息的 header.stamp 都设为 stamp，然后发布三条消息。
```

### 2. `action_executor`

- 订阅 `/so101/policy_action`，先检查 `frame_id`、六个名称、六个有限数值和 ROS2 QoS。只允许一个控制源；急停或人工控制优先于 policy。
- 记录动作**到达时的单调时钟时间**。不要仅依赖 Windows 发来的时间戳判断超时，因为两台电脑的时钟可能不同。建议动作超时阈值从 250 ms 起步；超时后禁止继续执行旧目标，并进入安全保持或停止状态。不要自动反复执行最后一次动作。
- 对目标加关节范围、单步变化和速度限制，再调用 `robot.send_action({name: value, ...})`。首测把机械臂放到安全位置、降低速度，观察实际值与目标值。`SO101Follower.send_action()` 本身有相对目标限幅配置，但执行节点仍应显式检查输入。
- 如果 publisher 和 executor 是两个独立进程，**不能各自连接同一个 follower 串口**。实际实现建议合并为一个 Jetson `robot_bridge` 节点：同一个 `robot` 对象负责 `get_observation()` 和 `send_action()`，分别完成上述两项逻辑。

## 验收顺序

1. 不接电机动作，只验证三路观测在 Windows 可见，名称、尺寸、时间戳和 ROS2 QoS 正确。
2. 用 `--device cpu` 或 GPU 对真实观测推理，仅打印 `/so101/policy_action`，检查六个目标值是否在合理范围。
3. Linux 执行端先只记录并拒绝动作，验证超时、断网、缺帧和急停。
4. 最后才启用电机，低速、短时、有人看护地测试。

这里的 Windows 程序已经完成静态检查和不依赖 ROS2 的协议单元测试；当前开发环境没有安装 `rclpy` 或 `lerobot`，因此跨机运行和真实 checkpoint 推理仍需在目标电脑上按上述步骤验证。
