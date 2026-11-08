# SO-101 与 Windows Pi0.5 推理：ROS 2 数据流说明

## 先回答问题

是的，设计与当前代码的数据流如下：Linux 机器人电脑上的 `so101_bridge` 发布头部相机图像、腕部相机图像和六关节状态；Windows 上的 `local_inference_windows.server` 订阅这三个 ROS 2 topic，运行微调后的 Pi0.5，随后把一段带相对时间的关节目标发布到第四个 topic；Linux bridge 订阅该轨迹，并在自己的控制循环中逐点执行。

这里传输的是**连续的 JPEG 图片帧**，不是一个视频文件。Windows 也不是通过指定 IP 地址调用 HTTP 推理接口：两端的 ROS 2 节点通过以太网和 DDS 自动发现彼此，并按 topic 传递消息。必须在两台电脑上分别启动对应程序，且 ROS 2 网络发现正常；代码本身不能保证 Windows 已经收到消息。真实跨机链路和机械臂运动仍需在目标设备上验证。

```text
Linux / Jetson                                     Windows
OAK-D CAM_A ──JPEG──┐
腕部 USB 相机 ─JPEG─┼──> 3 个 ROS 2 观测 topic ──> Pi0.5 推理节点
SO-101 六关节 ─状态──┘                                │
                                                      └──> 15 点 JointTrajectory
                                                             │
Linux so101_bridge <── /so101/policy_trajectory ──────────────┘
       │
       └── 30 Hz 播放、校验和限幅 ──> LeRobot send_action() ──> SO-101
```

## 四条主要 topic

| 方向 | Topic | ROS 2 消息类型 | 内容 |
| --- | --- | --- | --- |
| Linux → Windows | `/so101/head/image/compressed` | `sensor_msgs/msg/CompressedImage` | OAK-D CAM_A 的头部画面，JPEG |
| Linux → Windows | `/so101/wrist/image/compressed` | `sensor_msgs/msg/CompressedImage` | 腕部 USB 相机画面，JPEG |
| Linux → Windows | `/so101/joint_states` | `sensor_msgs/msg/JointState` | 六个 LeRobot 校准后的 `.pos` 读数 |
| Windows → Linux | `/so101/policy_trajectory` | `trajectory_msgs/msg/JointTrajectory` | Pi0.5 输出的多步目标位置和各点相对时间 |

另有 Linux 侧的 `/so101/estop`（`std_msgs/msg/Bool`）：收到 `true` 后，bridge 锁定急停状态，拒绝后续轨迹，直到重启。旧版 `/so101/policy_action` 单点 topic **已不再用于 Pi0.5**。

六个关节的固定顺序为：

```text
shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos,
wrist_flex.pos, wrist_roll.pos, gripper.pos
```

这些数字是 LeRobot 对已校准 SO-101 的位置表示。Windows 输出的轨迹点也是同一表示下的**绝对目标位置**；它们不是电机原始 tick、速度命令，也不能未经核对就解释成 ROS 常见的弧度关节角。训练数据、checkpoint、Linux 校准文件必须使用一致的关节定义与图像配置。

## 第一步：Linux 采集并发布观测

`mlkdrg_control/so101_bridge.py` 中只有一个节点持有 follower 串口和两台相机，避免多个进程抢占设备。它用 LeRobot 的 `SO101Follower` 读取六个校准位置及腕部相机图像；优先用 DepthAI 读取 OAK-D CAM_A，未检测到 OAK-D 时改用 `/dev/video0`。腕部相机优先使用 `/dev/v4l/by-path/pci-0000:04:00.3-usb-0:2.2:1.0-video-index0`，该链接不存在时改用 `/dev/video2`。相机配置为 640×480、30 fps。头部图像从 BGR 帧编码成 JPEG；腕部相机的 LeRobot RGB 数组先转为 OpenCV 所需的 BGR，再编码成 JPEG，因此 Windows 解码后得到 RGB 图像。启用模型控制前应核对回退相机的实际画面与训练数据一致。

bridge 默认每秒尝试发布 30 组观测（`observation_hz=30`）。每组有两张 `CompressedImage` 和一条 `JointState`；它们使用**同一个由 Linux ROS 时钟生成的 `header.stamp`**。当前代码在读取完观测后赋这个时间戳，并没有使用相机硬件曝光时间。因此，共用时间戳说明它们来自同一轮 bridge 读取，不能单凭它证明两台相机的曝光严格同步，也不能识别相机驱动内部缓存的旧帧。实际接收频率与图像延迟仍要实测。

这三个 publisher 使用 ROS 2 的 `sensor_data` QoS（尽量保持最新观测，通常为 best effort）。Windows 端使用兼容的 QoS 订阅，只保存每个 topic 的最新一条消息，不积压旧画面。

## 第二步：Windows 检查输入并运行 Pi0.5

Windows 端 `local_inference_windows/server.py` 需要分别收到 `head`、`wrist` 和 `state`。它检查三条消息在 Windows 端的**接收年龄**，默认都不得超过 250 ms；还检查三条 `header.stamp` 均有效且相差不超过 100 ms。关节状态按名称重排为上述六关节顺序。图像由 JPEG 解码为 RGB。若输入缺失、过期或不合法，这轮不调用模型，也不会发布新轨迹。

默认 `--infer-hz 3`，即约每 333 ms 尝试一次推理。模型输入为两张图像、六个位置值和启动时提供的任务文字 `--task`。服务端只接受与这套输入输出相符的**本地微调 Pi0.5 checkpoint**及对应数据集元数据；通用基座模型不能直接作为六关节控制模型。模型生成一段动作，服务端默认取前 `--chunk-steps 15` 个六维目标。推理完成后，若最早输入在 Windows 端的接收年龄已超过默认 500 ms，这次结果也会被丢弃。

**RTC（默认）**：bridge 每次发布观测时还发布 `/so101/policy_cursor`（`sensor_msgs/msg/TimeReference`，`header.stamp` 等于观测时间戳，`time_ref` 是当时正在执行的 RTC 动作块的时间戳，空闲时为 0）。Windows 用这个信息取出机械臂在推理期间将要执行的旧动作，作为 trained RTC 的硬前缀（最多 `rtc_training_max_delay=15` 步）。RTC 轨迹的 `frame_id` 为 `policy_action_rtc:<delay>:<source>`，`header.stamp` 为对齐的 Jetson 观测时间，各点按 Jetson 时钟的 `stamp + time_from_start` 执行，因此两台电脑无需时钟同步。bridge 只在 `<source>` 是正在执行的块、且迟到不超过 `<delay>` 步时接受续接块，否则继续执行旧块。详见 README 的 “Real-time chunking” 一节。以下为旧版（`--no-rtc`）契约。

输出是 `JointTrajectory`：`joint_names` 固定为六关节顺序，`header.frame_id` 为 `policy_action`，`header.stamp` 为零。每个 `JointTrajectoryPoint.positions` 放六个绝对目标；`time_from_start` 是从 Linux **收到这条轨迹**起计算的相对时间。默认 `--control-hz 30` 时，第 0 点为 0 ms，第 1 点约 33.3 ms，第 14 点约 466.7 ms。Windows 轨迹 publisher 使用 reliable、队列深度 1；Linux 订阅端与之兼容。

## 第三步：Linux 接收、调度并执行轨迹

bridge 收到 `/so101/policy_trajectory` 后，先检查 `frame_id`、零时间戳、关节名称及顺序、点数（默认必须恰好 15）、每点六个有限位置值、关节范围，以及严格递增且接近 30 Hz 的相对时间。额外的速度、加速度或力矩字段也会被拒绝。通过检查后，它用 Linux 本地**单调时钟**记下接收时刻，并用新轨迹替换旧轨迹尚未播放的部分。Windows 与 Linux 的墙上时钟无需同步才能执行相对时间。

bridge 有独立于相机发布回调的控制线程，默认以 `control_hz=30` 运行。每次只选当前时间已经到达的**最新**轨迹点；如果执行线程晚了一拍，中间过期点会跳过，不会在一次循环中连续补发多条电机命令。Linux 读取相机/关节和写电机时共享一个硬件锁，避免同时操作 follower 总线；总线调用过慢仍可能降低实际执行频率，因此必须实测。

真正调用 `SO101Follower.send_action()` 前，bridge 用当前测得的位置、配置的 `joint_min`/`joint_max`、单步上限 `max_step` 和速度上限 `max_speed` 限制命令。默认 `max_step=2.0`、`max_speed=60.0`，单位都是该机器人 LeRobot 校准位置所用的单位；默认关节范围只是占位值，启用电机前必须根据机械臂实际校准范围设置。如果测量位置和速度限制无法同时满足，控制线程报错并停止，而不是越界发送目标。

轨迹播完、连续约 600 ms 没有新轨迹，或者最近关节观测超过默认 150 ms 时，bridge 清掉旧轨迹，并**发送一次**基于测量位置的保持命令；它不会把最后一个模型目标当作新动作反复发送。收到 `/so101/estop` 的 `true` 会锁定这一状态。读取或电机写入出错时，节点停止并断开 follower。软件超时和 ROS 急停不能替代机械臂的物理断电/急停装置。

## 什么条件下两台电脑才真正连通

1. 两端以太网互通，能相互 `ping`；ROS 2 使用相同 `ROS_DOMAIN_ID`、兼容的 DDS/RMW，并允许 Windows 防火墙中的 DDS 流量。Wi-Fi、VPN 或多网卡可能让 DDS 选错接口。
2. Linux 已构建并启动 `so101_bridge`。默认 `use_arm=true`；**`enable_hardware=false` 只关闭目标位置写入，仍要求真实机械臂和相机在线**。没有机械臂时可运行 `ros2 launch mlkdrg_control so101_bridge.launch.py use_arm:=false`：此模式不打开串口，发布两张图像和带 `simulated_no_arm` 标记的六关节模拟状态，只完整打印收到的动作块，不执行动作。它适合检查通讯和消息格式，模拟关节值不能证明真实控制有效。两种模式都需要两台相机在线；没有 OAK-D 时可使用上述视频回退。
3. Windows 已安装与其 Python 匹配的 ROS 2，并能导入 `rclpy`、`sensor_msgs`、`trajectory_msgs`；微调 checkpoint、数据集元数据和任务文字都符合服务端要求；推理服务进程正在运行。
4. 在 Windows 检查三个观测 topic 的实际接收频率，在 Linux 检查 `/so101/policy_trajectory` 的消息类型、关节名、15 个点及相对时间。先保持 `enable_hardware=false`，此时 bridge 会记录接收轨迹的首尾目标，但不会调用 `send_action()` 写目标。

可先在 Linux 查看 topic 的发布/订阅端与 QoS，再检查轨迹内容：

```bash
ros2 topic info -v /so101/head/image/compressed
ros2 topic info -v /so101/joint_states
ros2 topic info -v /so101/policy_trajectory
ros2 topic echo /so101/policy_trajectory --once
```

`ros2 topic info -v` 能证明当前 ROS 图中发现了端点；只有看到 Windows 侧实际接收的消息、Linux 侧实际收到的轨迹，以及合格的频率和延迟，才能确认端到端数据流。具体构建、启动命令和参数示例见根目录 `README.md` 的“Run Pi0.5 SO-101 arm inference on a Windows PC”一节。当前代码已有单元测试与构建验证，但不能据此宣称跨机推理和真实机械臂执行已经完成验证。
