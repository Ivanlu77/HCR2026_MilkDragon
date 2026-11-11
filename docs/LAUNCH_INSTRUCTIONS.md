# 启动说明：任务管理器与整机

接口和状态机的定义见 [XLeRobot_四任务状态机与ROS2接口规范_V1.md](XLeRobot_四任务状态机与ROS2接口规范_V1.md)。本文件只讲怎么启动和怎么手动测试。

## 一键启动

`scripts/start.sh`（工作区根目录有同名链接 `~/HCR_ws/start.sh`）把下面各节的步骤合成一条命令：source ROS 和工作区、接口或 `setup.py` 等有改动时自动重新构建、检查串口和麦克风、启动、自动打开调试控制台。在任何目录、任何终端都可以直接运行，不用先 source。

**不带任何参数就是整机启动**（第 5 节）：导航在另一个终端窗口里启动，加任务管理器和语音，**电机使能，轮子会转**。

```bash
~/HCR_ws/start.sh                       # 第 5 节：整机（导航 + 任务管理器 + 语音，电机使能）
~/HCR_ws/start.sh --dry --no-voice      # 整机，但不写电机、不启动语音
~/HCR_ws/start.sh nomap                 # 第 1 节：只有任务管理器和底盘，空跑
~/HCR_ws/start.sh nomap --hw --voice    # 第 1、4 节：真机 + 语音，不需要地图
~/HCR_ws/start.sh sim                   # 第 2 节：模拟导航和机械臂，空跑
```

| 模式 | 电机 | 语音 | 说明 |
|---|---|---|---|
| `full`（默认） | 使能（`--dry` 关闭） | 启动（`--no-voice` 关闭） | 整机，需要地图和路点 |
| `nomap` | 不写（`--hw` 使能） | 不启动（`--voice` 启动） | 唤醒、转向、听指令 |
| `sim` | 不写（`--hw` 使能） | 不启动（`--voice` 启动） | 演练任务流程 |

其余 `name:=value` 原样传给 `task_manager.launch.py`，并覆盖脚本的默认值，例如 `~/HCR_ws/start.sh sim "pause_after:=['all']"`。`-n` 只打印要执行的命令，`-h` 看全部选项。

- 语音默认带 `speaker:=default`（电脑扬声器）；要用 reSpeaker 的输出，加 `speaker:=''`。
- API Key 可以写在 `~/HCR_ws/.env` 里（如 `GEMINI_API_KEY=...`），脚本启动时读取。
- 整机模式下 Ctrl+C 会把导航一起停掉。
- 电机使能时底盘串口不存在，脚本直接报错退出，不会启动。

## 0. 一次性准备

**构建**（改了接口文件或新增节点后重新执行；只改 Python 代码不用重建）：

```bash
cd ~/HCR_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install \
  --base-paths src src/HCR2026_MilkDragon/xlerobot_interfaces \
  --packages-select xlerobot_interfaces mlkdrg_control \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
```

**语音需要的系统依赖**（只有用 `voice:=true` 时才需要）：

```bash
sudo apt install libportaudio2
sudo cp ~/HCR_ws/src/HCR2026_MilkDragon/config/99-mlkdrg-respeaker.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
# 然后重新插拔 reSpeaker 麦克风
```

语音的 Python 依赖和模型已经装在 `~/HCR_ws/venv` 和 `voice/models/` 里。要用 LLM 理解指令，先设置 `GEMINI_API_KEY`（或换 `llm:=deepseek` / `llm:=openai` 并设置对应的 Key）；不设置则只用关键词规则。

**每个新终端都要执行：**

```bash
source /opt/ros/jazzy/setup.bash
source ~/HCR_ws/install/setup.bash
```

## 1. 只启动任务管理器（不需要地图）

这一档能做：唤醒 → 转向用户 → 听指令。四个任务会在第一步导航时失败，因为地图和路点还没有。

```bash
# 空跑：不写电机，用来检查消息和状态
ros2 launch mlkdrg_control task_manager.launch.py

# 真机：轮子会转。第一次请架空轮子或清空周围
ros2 launch mlkdrg_control task_manager.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]'
```

启动的节点：底盘（`omni_drive`、EKF、鼠标里程计、手机指南针）、`move_to_server`、`task_manager`。

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `enable_hardware` | `false` | `true` 才写电机，同时必须给 `wheel_ids` |
| `use_compass` | `true` | 手机指南针修正转向航向。手机上打开 Phone IMU 应用，目标设为本机 IP 的 5005 端口。没有数据时自动只用轮式里程计 |
| `phone_ip` | 空 | 只接受这个地址的指南针数据 |
| `use_mouse` | `true` | 鼠标里程计 |
| `nav` | `real` | `sim`：路点导航不移动，3 秒后成功。见第 2 节 |
| `arm` | `real` | `sim`：启动模拟机械臂和模拟 `/robot/state`。见第 2 节 |
| `realign_min_deg` | `20.0` | 再次转向的阈值（度）。机器人已经转向用户之后（`LISTENING`，或停在 `turn_to_user` 断点），又听到一次唤醒词，且这次声源偏离正前方不小于该值，就认为上一次没转到位，按新方向再转一次。小于该值不转。`0` 关闭。交接托盘（`WAIT_LOAD` / `WAIT_TAKE`）时永远不转。运行中可改：`ros2 param set /task_manager realign_min_deg 30.0` |
| `pause_after` | 空 | 调试断点，见第 7 节 |
| `start_at` | 空 | 任务从哪一步开始，见第 7 节 |
| `console` | `true` | 浏览器调试控制台，见第 8 节 |
| `console_host` | `127.0.0.1` | 控制台监听地址；`0.0.0.0` 允许局域网内其他电脑访问 |
| `console_port` | `8090` | 控制台端口 |
| `voice` | `false` | 见第 4 节 |
| `require_robot_state` | `false` | 起步前检查 `/robot/state` 的安全互锁。还没有真实发布者，保持 `false` |

## 2. 演练完整任务流程（模拟导航和机械臂）

`nav` 和 `arm` 两个开关互相独立：导航就绪而机械臂没有就绪时用 `nav:=real arm:=sim`，反过来用 `nav:=sim arm:=real`。

地图、路点和机械臂模块就绪之前，用这一档走通四个任务的状态流转。导航 goal 不移动、延时 3 秒后成功；机械臂是模拟的。**唤醒转向和 180° 转向仍然是真的**：加了 `enable_hardware:=true` 轮子就会转。

```bash
ros2 launch mlkdrg_control task_manager.launch.py nav:=sim arm:=sim
```

## 3. 手动测试（代替语音模块）

另开一个终端看状态：

```bash
ros2 topic echo /task/status
```

**转向测试**（真机第一步）：正角度必须让机器人向**左**转（俯视逆时针）。方向反了就停下，先查底盘的角速度符号。

```bash
ros2 service call /interaction/wake xlerobot_interfaces/srv/Wake \
  "{has_direction: true, yaw_degrees: 30.0}"
```

状态应为 `TURNING_TO_USER` → `LISTENING`，30 秒内不提交任务会回到 `IDLE`。

**丢垃圾**（需要 `nav:=sim arm:=sim` 或真实导航和机械臂）：

```bash
ros2 service call /interaction/wake xlerobot_interfaces/srv/Wake "{has_direction: false}"
ros2 service call /task/submit xlerobot_interfaces/srv/SubmitTask "{task_type: THROW_TRASH}"
# 机器人到用户面前转 180°，停在 WAIT_LOAD。模拟用户说"好了"：
ros2 service call /task/control xlerobot_interfaces/srv/TaskControl "{operation: CONFIRM}"
```

**取物**：

```bash
ros2 service call /task/submit xlerobot_interfaces/srv/SubmitTask \
  "{task_type: FETCH_TABLE, object_name: pen, description: red}"
# 抓取后到用户面前转 180°，停在 WAIT_TAKE。模拟用户说"拿走了"：
ros2 service call /task/control xlerobot_interfaces/srv/TaskControl "{operation: CONFIRM}"
```

**关灯**：

```bash
ros2 service call /task/submit xlerobot_interfaces/srv/SubmitTask "{task_type: TURN_OFF_LIGHT}"
```

**取消和复位**：

```bash
ros2 service call /task/control xlerobot_interfaces/srv/TaskControl "{operation: CANCEL}"
# 任务失败后停在 FAILED，处理完现场再复位：
ros2 service call /task/control xlerobot_interfaces/srv/TaskControl "{operation: RESET}"
```

只测底盘转向、不经过任务管理器：

```bash
ros2 action send_goal /navigation/move_to xlerobot_interfaces/action/MoveTo \
  "{target_type: TURN, yaw_degrees: 180.0}"
```

## 4. 加上语音

```bash
ros2 launch mlkdrg_control task_manager.launch.py voice:=true speaker:=default
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `speaker` | 空（reSpeaker 的输出） | `default` 用电脑扬声器 |
| `llm` | `gemini` | `gemini` / `deepseek` / `openai` |
| `mic_service` | `inprocess` | `inprocess`：节点内启动麦克风服务并读声源方向；`external`：用已经在跑的 `sound_localization/server.py`；`none`：普通麦克风，没有方向，不转向 |

第一次用真机转向前，先标定麦克风方向和底盘转向的对应关系（任务管理器要先在运行，且不带 `voice:=true`，否则两边抢麦克风）：

```bash
ros2 run mlkdrg_control direction_calibrate                          # 标定
ros2 run mlkdrg_control direction_calibrate --ros-args -p mode:=follow   # 验证：听声转向 90 秒
```

标定不需要有人守在键盘前，电机要使能、周围清空：

1. 站到机器人正前方约 1 米，终端提示（并响铃）后连续拍手 8 秒 → 得到零点（麦克风哪个角度是正前方）。
2. 机器人向左转 60°（转了多少以指南针为准），人站在原地不动，再拍手 → 得到符号（麦克风角度是顺时针还是逆时针增大）。
3. 机器人转回去，再拍手 → 复核，应与第 1 步一致。

三项检查（转角比例 0.6–1.4、复核误差 20° 以内、方向集中）都通过才保存。结果在 `~/.ros/mlkdrg_direction_calibration.json`，零点同时写入 `sound_localization/orientation.json`，语音节点启动时读取。换算关系：声音相对车头的角度 = 符号 × (麦克风角度 − 正前方的麦克风角度)，左正右负，这就是要转的角度。

只采用麦克风测到声音能量（`AEC_SPENERGY_VALUES` 大于 `min_energy`，默认 1e5）时的读数。麦克风自带的语音标志在安静环境下也经常为真，那时角度是乱跳的，不能用。

2026-11-11 的标定结果：麦克风 175.1° 为正前方，符号 −1（顺时针增大），比例 1.12，复核误差 +0.6°。动过麦克风的安装就要重新标定。

**方向标准**：2026-11-11 这次标定已作为项目标准存进仓库 `config/direction_calibration.json`。语音节点启动时先找本机的 `~/.ros/mlkdrg_direction_calibration.json`（本机重新标定过就用它），没有就用仓库里的标准，并在启动日志里打印用的是哪一个。要把新的标定定为标准，把 `~/.ros` 里的文件覆盖到 `config/direction_calibration.json` 再提交。

**唤醒词转向**：语音节点听到唤醒词后，取唤醒词前 1.5 秒内的声源方向，按上面的换算得到要转的角度，经 `/interaction/wake` 交给任务管理器转向。方向读数每秒约 30 次，并且只在麦克风测到声音能量（大于 `min_doa_energy`，默认 2e4；说话在 1–2 米处是 3e4 到 5e6）时才算数。

使用顺序：说唤醒词（"Hi Milk Dragon" / "Hey 奶龙"）→ 机器人应答并转向你 → 听到提示音后说指令。交接物品时：机器人背对你停下后，把东西放上/拿下托盘，再说唤醒词 → 提示音 → "done"。

**没转到位时再喊一次**：提示音之后（机器人在等指令时）再说一次唤醒词，语音节点会把它当作第二次唤醒而不是指令。这次声源偏离正前方不小于 `realign_min_deg`（默认 20°）时，机器人按新方向再转一次，转完重新提示、重新听指令；小于该值不转，只重新听指令。每次唤醒词来自不同方位时可以一直这样转下去。

**没听懂时会询问**：等指令时听到噪声或听不懂的话，机器人播放询问音（两声低音；放一个 `voice/sounds/ask.wav` 就改播这段录音），随后再响提示音重新听，直到听懂、或聆听超时（`listen_timeout_s`，默认 30 秒）回到待机。完全没有声音则直接回到待机。

注意：语音节点还没有用真实音频跑通过；本机上 reSpeaker 目前直接 `arecord` 会报 I/O 错误，先确认麦克风能录音（换 USB 口或重新插拔）。

## 5. 整机：导航 + 任务管理器 + 语音

地图建好、六个路点（`box`、`table`、`light_switch`、`rubbish_bin`、`user_delivery`、`home`）录进 `config/waypoints.yaml` 之后用这一档。建图和录点见 [MAPPING_SETUP.md](MAPPING_SETUP.md) 和仓库 `README.md` 第 11 节。

底盘由导航的 launch 启动，所以任务管理器这边要加 `base:=false`，并让转向指令走 `twist_mux`：

```bash
# 终端 1：底盘 + 定位 + Nav2
ros2 launch mlkdrg_control navigation.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]'

# 终端 2：任务管理器（+ 语音）
ros2 launch mlkdrg_control task_manager.launch.py \
  base:=false cmd_vel_topic:=/cmd_vel_turn voice:=true speaker:=default

# 终端 3：看状态
ros2 topic echo /task/status
```

这一档里机械臂的 `/manipulation/execute` 还没有真实服务端，带机械臂操作的步骤会因 `ARM_SERVER_UNAVAILABLE` 失败。想先只验证真实导航，可以单独起模拟机械臂：

```bash
ros2 run mlkdrg_control sim_robot
```

速度指令优先级：键盘遥控 > 原地转向 > Nav2。`navigation.launch.py` 加 `teleop:=true` 可以随时用键盘接管。

`user_delivery` 路点的朝向要让机器人**正面**对着用户，任务里随后的 180° 转向再把背后的托盘转过去。

## 6. 日志与排查

| 内容 | 位置 |
|---|---|
| 任务管理器每一步（JSON Lines，每次启动一个文件） | `~/.ros/mlkdrg_task_logs/` |
| 语音每次交互 | `~/.ros/mlkdrg_voice_logs/` |
| 每条语音指令的原文与解析结果（一行一条，跨启动累积） | `~/.ros/mlkdrg_voice_logs/commands.log` |
| 麦克风方向标定结果 | `~/.ros/mlkdrg_direction_calibration.json` |

| 现象 | 原因 |
|---|---|
| 提交任务返回 `BUSY` | 不在 `IDLE` / `LISTENING`，有任务在执行 |
| 返回 `FAILED_NEEDS_RESET` | 上一个任务失败，发 `RESET` |
| 任务失败，`error` 为 `UNKNOWN_WAYPOINT` | 路点还没录进 `config/waypoints.yaml` |
| `NOT_LOCALIZED` | RTAB-Map 还没认出当前位置，把相机对准建图时扫过的区域 |
| `NAV_SERVER_UNAVAILABLE` / `ARM_SERVER_UNAVAILABLE` | 对应的 action 服务端没启动 |
| 转向报 `NO_ODOMETRY` | 没有 `/wheel/odom`，底盘没起来 |
| 转向角度明显不准 | 车上磁场干扰指南针，用 `use_compass:=false` 对比 |
| 唤醒后不转向 | 声源方向不可靠或小于 10°；或返回了 `BUSY` |
| `WAIT_LOAD_TIMEOUT` / `WAIT_TAKE_TIMEOUT` | 120 秒内没有收到 `CONFIRM` |

停止：在 launch 的终端按 Ctrl+C。底盘 0.5 秒收不到速度指令会自己停。

## 7. 分阶段调试：断点

状态机的每一步都有名字（完整列表见规范文档 3.1），可以让流程在某一步完成后停在 `PAUSED`，检查完再继续。`PAUSED` 时机器人静止、不计超时。

| 任务 | 步骤名（按顺序） |
|---|---|
| 所有任务之前 | `turn_to_user` → `listen` |
| 拿东西 | `go_to_source` → `pick` → `go_to_user` → `present_tray` → `wait_take` → `return_home` |
| 丢垃圾 | `go_to_user` → `present_tray` → `wait_load` → `go_to_bin` → `drop` → `return_home` |
| 关灯 | `go_to_switch` → `switch_off` → `return_home` |

**设断点**（启动时，或运行中随时改）：

```bash
# 启动时
ros2 launch mlkdrg_control task_manager.launch.py "pause_after:=['turn_to_user', 'pick']"
# 运行中
ros2 param set /task_manager debug_pause_after "['go_to_source']"
ros2 param set /task_manager debug_pause_after "['all']"     # 单步：每一步之后都停
ros2 param set /task_manager debug_pause_after "['']"        # 清除
```

**停下之后**：

```bash
ros2 topic echo /task/status      # state: PAUSED，step: 刚完成的步骤
# 继续下一步
ros2 service call /task/control xlerobot_interfaces/srv/TaskControl "{operation: CONTINUE}"
# 或者到此为止
ros2 service call /task/control xlerobot_interfaces/srv/TaskControl "{operation: CANCEL}"
```

**从中间开始**：`start_at` 跳过前面的步骤。机器人必须已经在那一步需要的位置，状态机不检查。

```bash
# 人工把机器人放到垃圾桶前，只测倒垃圾和回 Home
ros2 launch mlkdrg_control task_manager.launch.py start_at:=drop
ros2 service call /task/submit xlerobot_interfaces/srv/SubmitTask "{task_type: THROW_TRASH}"
# 运行中修改 / 清除
ros2 param set /task_manager debug_start_at pick
ros2 param set /task_manager debug_start_at "''"
```

`start_at` 对之后提交的每个任务都生效；步骤名不属于该任务时提交被拒绝（`UNKNOWN_START_STEP`）。

**建议的调试顺序**

| 阶段 | 启动参数 | 检查什么 |
|---|---|---|
| 1. 听声辨位和转向 | `voice:=true "pause_after:=['turn_to_user']"` | 转完是否正对说话人；不对先做方向标定 |
| 2. 指令识别 | `voice:=true nav:=sim arm:=sim "pause_after:=['listen']"` | `/task/status` 里的 `task_type` 是否与说的一致 |
| 3. 单段导航 | `base:=false cmd_vel_topic:=/cmd_vel_turn arm:=sim "pause_after:=['all']"` | 每个路点的到位位置和朝向 |
| 4. 交接 | 同上，断点设在 `present_tray` | 转 180° 后托盘是否正对用户 |
| 5. 机械臂 | `nav:=sim start_at:=pick`（或 `drop`、`switch_off`） | 人工把机器人摆到操作点，只测机械臂动作 |
| 6. 全流程 | 不设断点 | 连续执行 |

| 现象 | 原因 |
|---|---|
| `CONTINUE` 返回 `NOT_PAUSED` | 当前不在断点上 |
| 提交任务返回 `UNKNOWN_START_STEP` | `debug_start_at` 不是这个任务的步骤 |
| 状态一直是 `PAUSED` | 正常：断点不会超时，等 `CONTINUE` 或 `CANCEL` |

## 8. 浏览器调试控制台

第 7 节的断点操作都可以在浏览器里点。`task_manager.launch.py` 默认会一起启动控制台，打开：

```text
http://127.0.0.1:8090
```

也可以单独启动（什么都没起来时也能用，只看设备连接情况）：

```bash
ros2 run mlkdrg_control debug_console
```

页面分三栏：

| 栏 | 内容 |
|---|---|
| 左：设备 | **模块开关**：见下。**硬件连接**：底盘舵机串口、机械臂串口、光电鼠标、OAK-D、reSpeaker 是否插着、有没有权限。**软件模块**：任务管理器、MoveTo、底盘里程计、鼠标里程计、指南针、相机图像、定位、导航、机械臂服务端、`/robot/state`、语音节点是否在运行，话题带实时频率。每秒刷新 |
| 中：调试流程 | 选任务 → 点步骤左边的圆点设断点 → 可选“从这里开始” → **开始调试** |
| 右：状态 | 当前状态、步骤、错误，以及任务管理器 / MoveTo / 语音节点的实时日志 |

圆点颜色：绿 = 正常，黄 = 连上了但有问题（比如没权限），红 = 硬件没插或数据中断，灰 = 模块没启动。

**一键开始调试**做的事：

1. 把页面上的断点和起始步骤写进任务管理器（`debug_pause_after`、`debug_start_at`）。
2. 记住所选任务，按钮变成“等待唤醒词…”。**页面不会唤醒机器人，也不会让它转向**：对机器人说唤醒词，由麦克风测到的方向决定转向；进入 `LISTENING` 后页面自动提交所选任务。
3. 点开始时已经是 `LISTENING`（刚用语音唤醒过）：立即提交任务。等待期间点**取消任务**只是不再等待。

之后按钮随状态变化：`PAUSED` 时出现**继续下一步**，`WAIT_LOAD` / `WAIT_TAKE` 时出现**用户已确认**，`FAILED` 时出现**复位**；**取消任务**一直在。任务运行中也可以增减断点，立即生效。

**模块开关**（左栏最上面）：可以在页面上启动和关闭的模块。目前有一个：

| 开关 | 打开时做什么 | 显示什么 |
|---|---|---|
| 手机指南针 | 启动 `phone_compass` 节点，监听 UDP 5005 | **本机 IP 和端口**（填到手机 Phone IMU App 的目标里）、**手机 IP**（数据是从哪台手机来的）、**是否已连接** |

指南针的几种状态：

| 显示 | 含义 |
|---|---|
| 灰：未开启 | 节点没有运行 |
| 黄：等待手机数据 | 节点在运行，但没有收到手机的数据。检查 App 里的目标 IP / 端口，手机和机器人是否在同一网络 |
| 黄：手机已连接，但磁场受干扰 | 收到数据，但读数被判为不可信、没有被采用 |
| 绿：已连接，N Hz，机器人朝向 X° | 正常 |

如果指南针是 launch 启动的（`use_compass:=true`，默认），页面照样显示 IP 和连接状态，但开关是锁住的，不能在页面上关。想用页面开关控制，启动时加 `use_compass:=false`。页面启动的模块会在控制台退出时一起关闭。

连接状态来自 `phone_compass` 每秒发布的 `/phone/compass_status`（JSON 字符串：端口、发送方 IP、距上一个数据包 / 上一次被采用的秒数、磁场强度、朝向）。

要加新的开关，在 `mlkdrg_control/debug_console.py` 的 `SWITCHES` 里加一项（名字、节点名、可执行文件、参数文件）。

**键盘驾驶（Keyboard drive）**：左栏最上面的开关。打开后在页面上按住按键开车，松开即停：

| 键 | 动作 |
|---|---|
| `W` / `S` | 前进 / 后退 |
| `A` / `D` | 向左 / 向右平移 |
| `Q` / `E` | 原地左转 / 右转 |

- launch 弹出的键盘窗口（`teleop:=true`，节点 `keyboard_teleop`）用的是同一套键位，同样按住走、松开停；终端收不到松键事件，所以松开后约 0.2 s 才停，也不能多键同按。
- 页面上可以同时按多个键（例如 `W`+`Q` 边走边转）；也可以用鼠标或触屏按住页面上的六个键。
- 速度在开关下面改，上限 0.25 m/s、1.6 rad/s（`debug_console.py` 里的 `DRIVE_MAX_LINEAR` / `DRIVE_MAX_ANGULAR`）。
- 有 `twist_mux`（`navigation.launch.py`）时指令发到 `/cmd_vel_teleop`，按键期间优先于 Nav2，和键盘窗口一样；否则直接发到 `/cmd_vel`。这种情况下不要在任务转向（`turn_to_user` 等）的同时按键，两边会同时写 `/cmd_vel`。
- 安全：开关每次刷新页面后都是关的；页面失去焦点、关闭或断网时，后端 0.4 s 内发零速停车。光标在输入框里时按键不会开车。
- 建图时也可以用：`mapping.launch.py` 会一起启动控制台（`console:=false` 关掉，`console_host` / `console_port` 同上）。加 `teleop:=false` 可以不开键盘窗口，只用页面开车。

**地图和航点（Map and waypoints）**：页面下方显示 `/map` 的 2D 占据栅格（白 = 空闲，黑 = 障碍，灰 = 未知）、机器人当前位姿（黑色箭头）和任务用到的 6 个位姿。建图或导航在跑时才有地图。

| 页面上的名字 | 航点名 | 用途 |
|---|---|---|
| Home (initial pose) | `home` | 初始位姿，四个任务结束后都回到这里 |
| In front of the user | `user_delivery` | 到用户面前的位姿（取物送达、收垃圾） |
| Box | `box` | 从箱子取物 |
| Table | `table` | 从桌子取物 |
| Light switch | `light_switch` | 关灯 |
| Rubbish bin | `rubbish_bin` | 扔垃圾 |

- 设置位姿和 RViz 的 2D Goal Pose 一样：点某一行的 **Place**，在地图上要停的位置按下鼠标，朝希望车面对的方向拖动，松开即保存。只点不拖则只改位置、保留原来的朝向。`Esc` 取消。
- **Robot is here**：把机器人当前位姿存成这个点（把车开到位再点，比在图上点更准）。**Clear**：删除这个点。
- 不在放置状态时：拖动平移地图，滚轮缩放，**Fit** 显示全图，**Robot** 以机器人为中心。
- **Costmap**（地图右上角的勾选框）：在地图上叠加全局 costmap，配色和 RViz 的 costmap 一样：紫 = 障碍，青 = 车中心到这里就会碰到障碍，蓝→红 = 代价由低到高，空闲和未知不上色。导航时取 `/global_costmap/costmap`，建图时取 `/mapping_costmap/costmap`，约每秒更新一次。全局 costmap = 整张 `/map` + 相机实时看到的障碍 + 膨胀，不只是相机当前视野。
- 设置位姿（Place / Robot is here）只是保存，不会让车动。
- **Go**：让车开到这个点，走的是和任务一样的路径（`move_to_server` → Nav2，会先确认定位）。行驶中这一行显示阶段和剩余距离，**Stop** 取消。电机使能时会先弹窗确认。有任务在跑、或 `move_to_server` 没起来时 Go 是灰的；一次只能去一个点。按住键盘驾驶的键可以随时接管。
- **Map set**（地图上方的下拉框 + Load）：切换到另一套地图。导航在跑时，RTAB-Map 会当场加载那一套的 `map.db`（大的库要等几秒到几十秒），页面和 `move_to_server` 同时换成那一套的点，车需要在新地图里重新定位。导航没跑时只是记下选择，下次启动生效。选择会一直保留（记在 `~/.ros/mlkdrg_maps/active`），优先于 `config/map_sets.yaml` 里的 `active`。还没有地图的套会标 "no map yet"，要先建图。
- 位姿保存在当前地图套的 `waypoints.yaml` 里（见下面"地图套"），和那套的地图数据库放在一起，不随 build 被覆盖。`move_to_server` 和 `nav_goal` 读同一个文件，每次导航目标都会重新读，改完不用重启。

**地图套（map sets）**：一套 = 一张地图 + 在这张图上设的点，放在一个文件夹里：

```
~/.ros/mlkdrg_maps/<名字>/
    map.db           RTAB-Map 地图数据库
    waypoints.yaml   页面上设的位姿
```

- 默认用哪一套写在 `config/map_sets.yaml` 的 `active`（现在是 `"1"`）。改这一行就是永久切换。
- 临时用另一套：给 launch 或 `start.sh` 加 `map:=<名字>`，例如 `map:=2`。名字只能用字母、数字、`-`、`_`。
- **建图存成第几套**：`ros2 launch mlkdrg_control mapping.launch.py map:=2`。这个名字的文件夹还不存在就是新开一张空图；已存在就是在那张图上接着建。
- 导航和任务要用同一套：`./start.sh map:=2` 会同时传给两边；手动起的话 `navigation.launch.py` 和 `task_manager.launch.py` 都要带 `map:=2`。
- launch 启动时日志里会打印一行 `Map set '2': …/map.db (existing map / no map yet), waypoints …`，可以确认用的是哪一套。
- 新的一套会带一份默认点（`home` 在地图原点，也就是建图起点），其余的点在页面上重新设。
- `database_path:=<路径>` 仍然可用，会覆盖这一套的 `map.db`，点还是用这一套的。
- 导出：`scripts/export_map.sh <名字>` 导出当前套；`MAP_SET=2 scripts/export_map.sh <名字>` 导出第 2 套。

几点注意：

- 页面顶部会显示底盘是“空跑”还是“**电机已使能**”。电机使能时点开始会先弹窗确认。
- 步骤下面出现“未就绪：……”表示这一步要用的模块没起来，走到那一步会失败。
- 页面没有“模拟唤醒”：每一次流程都要语音节点（`voice:=true`）用麦克风听到唤醒词才开始。语音节点没运行时点开始，日志里会有提示。不点开始直接喊唤醒词也可以，页面照样显示进度。
- 默认只有本机能打开。要用笔记本连机器人：`console_host:=0.0.0.0`，然后访问 `http://<机器人IP>:8090`。**页面没有密码，同一网络里任何人都能让机器人动**，只在可信网络里这样开。
- 硬件检测用的设备路径是参数（`wheel_port`、`arm_port`、`mouse_device`），换了驱动板要跟着改。
