# XLeRobot 四任务状态机与 ROS 2 接口规范（V1.0 精简版）

## 1. 设计目标

目前只支持四种任务：

| 任务 ID | 任务名称 | 执行流程 |
|---|---|---|
| `FETCH_BOX` | 从盒子里拿东西 | 前往盒子 → 抓取到托盘 → 到用户面前 → 转 180° → 等用户取走并语音确认 → 返回 |
| `FETCH_TABLE` | 从桌上拿东西 | 前往桌子 → 抓取到托盘 → 到用户面前 → 转 180° → 等用户取走并语音确认 → 返回 |
| `TURN_OFF_LIGHT` | 关灯 | 前往开关 → 关灯并确认 → 返回 |
| `THROW_TRASH` | 丢垃圾 | 到用户面前 → 转 180° → 等用户把垃圾放上托盘并语音确认 → 前往垃圾桶 → 倒垃圾 → 返回 |

每个任务之前都有一段**交互**，也由状态机管理：听到唤醒词 → 判断声源方位 → 底盘转向面对用户 → 听用户的具体指令。

**第一版约定：**
- 托盘装在机器人背后。所以凡是要和用户交接物品，机器人都先开到用户面前，再原地转 180°，让托盘朝向用户。
- 交接结束不靠检测托盘，而靠用户的语音：唤醒词 + 确认指令。
- 盒子、桌子、开关、垃圾桶和用户位置由本地配置提供（导航路点文件 `config/waypoints.yaml`）。
- 关灯应验证灯已经关闭，避免误将灯打开。
- 同一时刻只执行一项任务。

系统分为四个模块：

1. **Multimodal（多模态）**：语音、视觉、LLM，理解用户指令并输出结构化任务。
2. **Task Manager（任务管理器）**：维护状态机、分配任务、处理超时/取消/错误及安全检查。
3. **Navigation（底盘）**：按路点名或地图位姿导航到目标、取消并停止。
4. **Manipulation（机械臂）**：抓取到托盘、关灯、倒垃圾以及收回机械臂。

核心原则：**Task Manager 不直接控制电机，只调度模块并根据反馈转换状态。**

## 2. 系统架构

```text
  ┌─────────────────────────────┐
  │ Multimodal                  │
  │ 语音 / 视觉 / LLM          │
  └──────────────┬──────────────┘
                 │ Wake.srv / SubmitTask.srv / TaskControl.srv
                 ▼
  ┌─────────────────────────────┐
  │ Task Manager                │
  │ 状态机 / 调度 / 安全检查    │
  └───────┬─────────────┬───────┘
          │             │
   MoveTo.action   ArmTask.action
          │             │
          ▼             ▼
  ┌────────────┐  ┌──────────────┐
  │ Navigation │  │ Manipulation │
  │ 底盘       │  │ 机械臂       │
  └────────────┘  └──────────────┘

  RobotState.msg → Task Manager → TaskStatus.msg
```

唤醒词、TTS、相机图像、VLA 张量、Nav2 内部消息和具体驱动命令均保留在所属模块内部，不纳入第一版公共任务接口。

## 3. 精简状态机

所有任务共用一套状态机，由任务步骤表驱动。任务之前的交互（转向用户、听指令）也在同一个状态机里，因为它需要语音模块和底盘配合：只有 Task Manager 知道此刻能不能转、该不该转。

| 状态 | 行为 | 进入下一状态的条件 |
|---|---|---|
| `IDLE` | 等待唤醒词 | 收到唤醒（`/interaction/wake`） |
| `TURNING_TO_USER` | 底盘原地转向声源方向 | 转向结束（成功、失败或超时都进入 `LISTENING`） |
| `LISTENING` | 已面向用户，等语音模块提交指令；同时仍接受唤醒词 | 收到有效任务；再次唤醒且方向偏离较大则回到 `TURNING_TO_USER`；没有声音或超时则回 `IDLE` |
| `NAVIGATING` | 导航至操作点或用户位置，或在用户面前转 180° | 导航/转向成功、底盘已停止 |
| `MANIPULATING` | 执行机械臂操作 | 操作成功、完成验证、机械臂已收回 |
| `WAIT_LOAD` | 托盘朝向用户，等用户把垃圾放上托盘 | 用户语音确认（`CONFIRM`） |
| `WAIT_TAKE` | 托盘朝向用户，等用户取走物品 | 用户语音确认（`CONFIRM`） |
| `RETURNING` | 返回 Home | 导航成功、底盘已停止 |
| `PAUSED` | 调试断点：上一步已完成，机器人静止，不计超时 | `/task/control` 的 `CONTINUE` 继续下一步；`CANCEL` 结束 |
| `COMPLETED` | 发布任务完成 | 记录完成后返回 `IDLE` |
| `FAILED` | 记录失败并停止自动调度 | 人工处理后通过 `/task/control` 的 `RESET` 回到 `IDLE` |
| `CANCELED` | 取消执行并安全停止 | 停止确认后回到 `IDLE` |

```text
IDLE
  │ 唤醒词（带声源方向）
  ▼
TURNING_TO_USER ──(无方向 / 用户已在正前方则跳过)──┐
  │ 转向结束                                        │
  ▼                                                 │
LISTENING ◄─────────────────────────────────────────┘
  │   ├─ 再次唤醒，偏离 ≥ realign_min_deg ──► TURNING_TO_USER（转完回到 LISTENING，可反复）
  │   ├─ 再次唤醒，偏离较小 ──► 不动，继续 LISTENING
  │   └─ 噪声 / 没听懂 ──► 语音模块询问后继续 LISTENING
  │ 提交任务                    没有声音 / 超时 ──► IDLE
  ▼
┌──────────────── FETCH_BOX / FETCH_TABLE ────────────────┐
│ NAVIGATING(盒子/桌子) → MANIPULATING(抓取到托盘)         │
│   → NAVIGATING(用户面前) → NAVIGATING(转 180°)           │
│   → WAIT_TAKE ──用户语音确认──► RETURNING                │
├──────────────────── THROW_TRASH ────────────────────────┤
│ NAVIGATING(用户面前) → NAVIGATING(转 180°)               │
│   → WAIT_LOAD ──用户语音确认──► NAVIGATING(垃圾桶)       │
│   → MANIPULATING(倒垃圾) → RETURNING                     │
├─────────────────── TURN_OFF_LIGHT ──────────────────────┤
│ NAVIGATING(开关) → MANIPULATING(关灯) → RETURNING        │
└──────────────────────────────────────────────────────────┘
  │
  ▼
COMPLETED → IDLE

任意活动状态 ──执行失败/超时──► FAILED ──RESET──► IDLE
任意活动状态 ──用户取消──────► CANCELED（须先确认安全停止）→ IDLE
任意一步完成且该步设了断点 ──► PAUSED ──CONTINUE──► 下一步（见 3.2）
```

**关于唤醒的几条规则**

- `IDLE` 时唤醒：有可靠方向且偏离正前方不小于 10°（`min_turn_deg`）就转向，否则直接进入 `LISTENING`。转向失败不影响听指令。
- `LISTENING` 时唤醒（机器人已经转向过用户）：有可靠方向且偏离正前方不小于 20°（`realign_min_deg`）说明上一次没转到位，或者换了一个人在别的方位叫它，**再转一次**，转完回到 `LISTENING`；可以一直这样循环。偏离小于该值不转，只把聆听计时重新开始。`realign_min_deg` 设为 0 则 `LISTENING` 时永不再转。调试时停在 `turn_to_user` 断点（`PAUSED`）按同一规则处理，偏离小则仍返回 `BUSY`。
- `WAIT_LOAD` / `WAIT_TAKE` 时唤醒：**不转向**，状态不变。此时托盘正对着用户，一转就把托盘转走了。语音模块直接录音，等用户说确认。
- 其余状态（机器人在移动或操作）唤醒：拒绝（`BUSY`），不打断任务。语音模块仍应录音，这样 "stop" 才能取消任务。
- `LISTENING` 超过 30 秒（`listen_timeout_s`）没有收到任务，回到 `IDLE`。
- `WAIT_LOAD` / `WAIT_TAKE` 超过 120 秒（`wait_user_timeout_s`）没有确认，进入 `FAILED`。

### 3.1 四个任务的执行步骤

每个任务开始之前都先经过交互的两步：`turn_to_user`（听声辨位后转向用户）和 `listen`（听指令）。之后是任务自己的步骤。每一步有一个**步骤名**，断点和 `/task/status` 的 `step` 字段都用它。

| 步骤名 | 动作 | 所属 |
|---|---|---|
| `turn_to_user` | 原地转向声源方向 | 交互（所有任务之前） |
| `listen` | 等语音模块提交指令 | 交互（所有任务之前） |
| `go_to_source` | `NAVIGATE(box)` 或 `NAVIGATE(table)` | `FETCH_BOX` / `FETCH_TABLE` |
| `pick` | `PICK_TO_TRAY` | `FETCH_BOX` / `FETCH_TABLE` |
| `go_to_user` | `NAVIGATE(user_delivery)` | `FETCH_*` / `THROW_TRASH` |
| `present_tray` | `TURN(180)`，把背后的托盘转向用户 | `FETCH_*` / `THROW_TRASH` |
| `wait_take` | 等用户确认已取走 | `FETCH_BOX` / `FETCH_TABLE` |
| `wait_load` | 等用户确认已放好垃圾 | `THROW_TRASH` |
| `go_to_bin` | `NAVIGATE(rubbish_bin)` | `THROW_TRASH` |
| `drop` | `DROP_TRASH` | `THROW_TRASH` |
| `go_to_switch` | `NAVIGATE(light_switch)` | `TURN_OFF_LIGHT` |
| `switch_off` | `TURN_OFF_LIGHT` | `TURN_OFF_LIGHT` |
| `return_home` | `NAVIGATE(home)` | 所有任务的最后一步 |

| 任务 | 步骤（交互两步之后） |
|---|---|
| `FETCH_BOX` / `FETCH_TABLE` | `go_to_source` → `pick` → `go_to_user` → `present_tray` → `wait_take` → `return_home` |
| `TURN_OFF_LIGHT` | `go_to_switch` → `switch_off` → `return_home` |
| `THROW_TRASH` | `go_to_user` → `present_tray` → `wait_load` → `go_to_bin` → `drop` → `return_home` |

`user_delivery` 路点的朝向应让机器人**正面**对着用户，之后的 `present_tray` 再把背后的托盘转过来。

### 3.2 调试断点

联调时各模块就绪的时间不同，需要让流程停在某一步之后，检查完再继续。为此状态机提供断点，由 Task Manager 的两个参数控制：

| 参数 | 类型 | 默认 | 含义 |
|---|---|---|---|
| `debug_pause_after` | 字符串数组 | 空 | 这些步骤**成功完成之后**进入 `PAUSED`。写 `all` 表示每一步之后都停（单步执行） |
| `debug_start_at` | 字符串 | 空 | 任务从这一步开始，跳过它之前的步骤 |

规则：

- 断点在一步**成功完成之后**触发：该步的 goal 已结束、底盘和机械臂已停。失败不会进入 `PAUSED`，照常进入 `FAILED`。
- `PAUSED` 时没有任何 goal 在执行，也不计超时，可以停任意久。此时 `/task/status` 的 `state` 是 `PAUSED`，`step` 是刚完成的步骤名。
- `CONTINUE` 开始下一步；`CANCEL` 结束（有任务时经 `CANCELED` 回 `IDLE`，交互阶段直接回 `IDLE`）。`PAUSED` 时新的唤醒和任务提交都返回 `BUSY`。
- 交互的两步同样可以设断点：`turn_to_user` 之后停，可以检查转向角度是否对准了说话人，`CONTINUE` 后才进入 `LISTENING`；`listen` 之后停，可以在 `/task/status` 上核对识别出的任务，`CONTINUE` 后才开始执行第一步。唤醒时没有转向（没有可靠方向，或用户已在正前方）就没有 `turn_to_user` 这一步，也就不会在它之后停。
- `wait_load` / `wait_take` 的断点在用户 `CONFIRM` 之后触发。
- 最后一步（`return_home`）之后不停，直接 `COMPLETED`。
- `debug_start_at` 跳过的步骤视为已完成（例如从 `drop` 开始时认为托盘上已有垃圾、机器人已在垃圾桶前）。**机器人实际必须已经处在那一步要求的位置和状态**，状态机不检查。步骤名不属于所提交的任务时，`SubmitTask` 拒绝并返回 `UNKNOWN_START_STEP`。
- 两个参数都可以在运行中用 `ros2 param set` 修改，下一次判断时生效。正式运行时保持为空。
- 浏览器调试控制台（`ros2 run mlkdrg_control debug_console`，随 `task_manager.launch.py` 默认启动，`http://127.0.0.1:8090`）把这些操作做成了界面：显示各设备和模块的连接情况，选任务、点选断点、一键开始、继续。它只使用本文档定义的公共接口，用法见 `docs/LAUNCH_INSTRUCTIONS.md` 第 8 节。

```bash
# 抓取任务：到达盒子后停、抓完后停
ros2 param set /task_manager debug_pause_after "['go_to_source', 'pick']"
# 单步执行
ros2 param set /task_manager debug_pause_after "['all']"
# 清除断点
ros2 param set /task_manager debug_pause_after "['']"
# 从断点继续
ros2 service call /task/control xlerobot_interfaces/srv/TaskControl "{operation: CONTINUE}"
```

## 4. ROS 2 公共接口（2 Action + 3 Service + 2 Topic）

| 名称 | ROS 2 类型 | 方向 | 用途 |
|---|---|---|---|
| `/interaction/wake` | `Wake.srv` | 多模态 → Manager | 报告唤醒词和声源方向 |
| `/task/submit` | `SubmitTask.srv` | 多模态 → Manager | 提交结构化任务 |
| `/task/control` | `TaskControl.srv` | UI/本地控制/多模态 → Manager | 取消、用户确认、结束聆听、失败后复位 |
| `/navigation/move_to` | `MoveTo.action` | Manager → Navigation | 按路点名或地图位姿导航、原地转向 |
| `/manipulation/execute` | `ArmTask.action` | Manager → Manipulation | 执行机械臂操作 |
| `/robot/state` | `RobotState.msg` | 状态聚合 → Manager | 运动/托盘/安全观测 |
| `/task/status` | `TaskStatus.msg` | Manager → UI/日志 | 全局任务状态 |

所有自定义类型放在共享包 `xlerobot_interfaces`（已实现，见第 6 节）。下列文本即接口文件内容，ROS 字符串使用空串表示不适用；未知布尔值使用相应的 `_valid` 标记。

### 4.1 SubmitTask.srv

```text
# Request
string task_type       # FETCH_BOX / FETCH_TABLE / TURN_OFF_LIGHT / THROW_TRASH
string object_name     # 取物任务目标，其他任务填 ""
string description     # 用户提供的目标特征，可为空
---
# Response
bool accepted
string task_id
string error
```

示例应用层请求：

```json
{
  "task_type": "FETCH_BOX",
  "object_name": "medicine_bottle",
  "description": "red label"
}
```

- Task Manager 分配 `task_id`。
- 只在 `IDLE` 和 `LISTENING` 状态接受任务。其他状态返回 `accepted=false`、`error="BUSY"`；处于 `FAILED` 时返回 `FAILED_NEEDS_RESET`；任务类型未知、或取物任务既无 `object_name` 也无 `description` 时返回 `INVALID_TASK`。
- 任务坐标不由 LLM 提供；根据 `task_type` 和本地配置决定目标点。
- 只有有效、被允许的任务才可以进入执行队列。

### 4.2 MoveTo.action

本接口按当前底盘实际支持的指令类型定义，三种互斥：

| 指令类型 | 使用字段 | 含义 | 依赖 |
|---|---|---|---|
| `WAYPOINT` | `waypoint` | 前往 `config/waypoints.yaml` 中的命名路点 | RTAB-Map 定位 + Nav2（`navigation.launch.py`） |
| `POSE` | `x` / `y` / `yaw_degrees` | 前往 `map` 坐标系下的指定位姿 | 同上 |
| `TURN` | `yaw_degrees` | 原地转过指定角度，逆时针为正 | 只需底盘（`base.launch.py`），不需要地图 |

```text
# Goal
string task_id
string command_id
string target_type     # WAYPOINT / POSE / TURN
string waypoint        # WAYPOINT：路点名；其他填 ""
float64 x              # POSE：map 坐标系，米
float64 y              # POSE：map 坐标系，米
float64 yaw_degrees    # POSE：到位后的朝向，度。TURN：原地转过的角度，度，逆时针为正
float32 timeout_s      # 0 表示使用服务端默认值
---
# Result
bool success
string error           # 见下方错误码
float64 turned_degrees # TURN：实测转过的角度，逆时针为正；其他为 0
---
# Feedback
string stage           # LOCALIZING / MOVING / TURNING
float32 distance_remaining_m    # WAYPOINT / POSE
float32 angle_remaining_degrees # TURN
int16 number_of_recoveries
```

**路点**

- 路点文件格式为 `waypoints: {<名称>: {x, y, yaw_degrees}}`，三个字段缺一不可且必须是有限数值。
- 路点坐标只对当前这一份 RTAB-Map 数据库有效（地图原点是建图起始位置），重新建图后必须重新录入。
- 四个任务需要 `box`、`table`、`light_switch`、`rubbish_bin`、`user_delivery`、`home` 六个路点。**目前文件里只有 `home` 和示例点 `example_forward`，其余五个待真机录入。**
- Task Manager 只发 `WAYPOINT` 和 `TURN` 指令；`POSE` 用于调试和录点，坐标不由 LLM 提供。

**原地转向（`TURN`）**

- 用于两处：唤醒后转向用户（角度为声源方向），以及在用户面前转 180° 让托盘朝向用户。
- 按航向闭环：角速度与剩余角度成正比，限制在 0.2～0.6 rad/s，误差进入 ±1.5° 即停。可以超过 180°（按指定方向转，不走捷径）。
- 航向由轮式里程计（`/wheel/odom`）和手机指南针（`/phone/imu`，`phone_compass` 节点）融合：轮子快而平滑但会随打滑漂移；指南针不漂移，但经 Wi-Fi 晚到 50～250 ms。每个指南针读数按其测量时刻对齐，再叠加此后轮子测得的转角。没有指南针数据时自动只用轮子，日志里会写明航向来源（`compass+wheels` 或 `wheels`）。
- 超时默认为"转角 ÷ 最大角速度 + 3 秒"。转向期间里程计中断超过 0.5 秒即中止并返回 `NO_ODOMETRY`。
- 无论成功、失败还是取消，结束时都会发零速度停住底盘，`turned_degrees` 给出实际转过的角度。
- 转向不做避障，调用方需保证原地旋转的空间是空的。

**导航（`WAYPOINT` / `POSE`）**

- 底层为 Nav2 标准 Action `navigate_to_pose`（`nav2_msgs/action/NavigateToPose`），目标位姿在 `map` 坐标系。
- 发送目标前先进入 `LOCALIZING`：必须等到 RTAB-Map 把实时画面匹配到已保存地图（`/rtabmap/info` 的 `loop_closure_id` 或 `proximity_detection_id` 非零）且 `map -> base_link` 可用。仅有 TF 不算已定位。默认最多等 60 秒。
- `MOVING` 阶段的 `distance_remaining_m` 和 `number_of_recoveries` 直接取自 Nav2 反馈。
- `success=true` 表示 Nav2 判定到位：位置误差 ≤ 0.15 m、朝向误差 ≤ 0.20 rad（`config/nav2.yaml` 的 goal checker）。
- 取消使用标准 ROS 2 Action Cancel，导航侧向 Nav2 转发取消。
- `timeout_s` 到期时取消 Nav2 goal 并返回 `TIMEOUT`；Nav2 自身没有整体导航超时。
- 同一时刻只执行一个 goal，执行中收到的新 goal 会被拒绝。

**错误码（`error`）**

| 值 | 触发条件 |
|---|---|
| `""` | 成功 |
| `INVALID_TARGET` | `target_type` 非法、`WAYPOINT` 未给路点名、`POSE` 或 `TURN` 含非有限数值 |
| `UNKNOWN_WAYPOINT` | 路点文件中没有该名称，或该条目字段不全 |
| `NOT_LOCALIZED` | 定位等待超时 |
| `NAV_UNAVAILABLE` | `navigate_to_pose` 服务端不可用（导航栈未启动或未激活） |
| `REJECTED` | Nav2 拒绝目标 |
| `ABORTED` | Nav2 执行失败（无法规划、恢复行为用尽等） |
| `CANCELED` | 目标被取消 |
| `TIMEOUT` | 超过 `timeout_s` |
| `NO_ODOMETRY` | `TURN`：没有轮式里程计数据，或转向中数据中断 |

**当前导航不支持、因此不在接口里的内容**

- **精确对齐**：没有单独的 `ALIGNING` 阶段，到位精度即上面的 0.15 m / 0.20 rad。机械臂操作需自行容忍这一误差，或后续再加对齐指令。
- **载物模式**：没有 `loaded_tray` 之类的速度档位。速度上限固定为前进 0.10 m/s、横移 0.08 m/s、旋转 0.5 rad/s。
- **停止确认**：导航结果不含 `base_stopped`，Task Manager 以 `/robot/state` 的 `base_stopped` 为准。
- **多点路径**：Nav2 配置里启用了 `navigate_through_poses`，但 `nav_goal` 未使用，第一版不暴露。

**实现现状**

- 服务端为 `mlkdrg_control` 包的 `move_to_server` 节点。`TURN` 已在空跑模式（电机写入关闭）下验证，包括带延迟的模拟指南针数据；**还没有在真机上转过**。
- `WAYPOINT` / `POSE` 复用了 `nav_goal` 的路点读取和定位门控逻辑，但因为地图和路点还没建，尚未实际运行过。`simulate_navigation:=true` 时这两类 goal 不移动、延时后直接成功，用于提前演练任务流程。
- 调试入口不属于公共接口：RViz 的 **2D Goal Pose**，以及键盘遥控 `/cmd_vel_teleop`。与 `navigation.launch.py` 同时运行时，速度经 `twist_mux` 仲裁，优先级为键盘 > 原地转向（`/cmd_vel_turn`）> Nav2。
- 避障只依赖前向 OAK-D（约 70° 视场），侧面和后方无感知，且 Nav2 按半尺寸底盘建模（`robot_radius` 0.09 m，实际约 0.18 m）以便贴近目标，真机运行需有人看护。

### 4.3 ArmTask.action

```text
# Goal
string task_id
string command_id
string operation       # PICK_TO_TRAY / TURN_OFF_LIGHT / DROP_TRASH
string target_id
string object_name
string description
float32 timeout_s
---
# Result
bool success
bool arms_stowed
string error
---
# Feedback
string stage           # CHECKING / ACTING / VERIFYING / STOWING
```

| 操作 | 描述 | 成功条件 |
|---|---|---|
| `PICK_TO_TRAY` | 从盒子/桌子取物并放到托盘 | 目标身份正确、托盘装载成功、机械臂收回 |
| `TURN_OFF_LIGHT` | 操作灯开关 | 已确认关灯、机械臂收回 |
| `DROP_TRASH` | 把托盘垃圾倒进垃圾桶 | 托盘清空、机械臂收回 |

执行前必须确认底盘停止、已到达操作点、操作区域安全。导航到位误差可达 0.15 m / 0.20 rad（见 4.2），机械臂侧需依靠自身视觉补偿。`target_id` 使用与导航相同的路点名。机械臂内部负责相机、关节状态、动作控制和验证，不把低层数据暴露给 Task Manager。

### 4.4 RobotState.msg

```text
std_msgs/Header header

string tray_state               # EMPTY / LOADED / UNKNOWN
float32 empty_stable_seconds

bool base_stopped
bool base_stopped_valid

bool arms_stowed
bool arms_stowed_valid

bool hands_clear
bool hands_clear_valid

bool departure_area_clear
bool departure_area_clear_valid

bool safety_ok
bool safety_ok_valid
```

`WAIT_LOAD` / `WAIT_TAKE` 的结束不再看 `tray_state`，只看用户的语音确认；`tray_state` 只用于下面 5.3 的可选检查。建议 10 Hz 发布。Task Manager 检查接收数据时间、有效性和同步性。0.5 秒的数据年龄阈值可作为初始调试值，需在真机上验证。若安全关键值无效或未知，按不满足运动条件处理。

### 4.5 TaskStatus.msg

```text
std_msgs/Header header
string task_id
string task_type
string state
string step                # 正在执行的步骤名；PAUSED 时是刚完成的步骤名
string active_command_id
string error
```

示例应用层状态：

```json
{
  "task_id": "task_001",
  "task_type": "FETCH_TABLE",
  "state": "MANIPULATING",
  "step": "pick",
  "active_command_id": "arm_001",
  "error": ""
}
```

状态变化时发布；推荐 `RELIABLE + TRANSIENT_LOCAL` QoS，让新加入的 UI 能看到最新状态。

### 4.6 TaskControl.srv

```text
# Request
string task_id        # "" 表示当前任务
string command_id
string operation      # CANCEL / CONFIRM / LISTEN_END / CONTINUE / RESET
---
# Response
bool success
string state          # 调用返回时的状态
string error
```

| 操作 | 含义 | 何时有效 | 失败时的 `error` |
|---|---|---|---|
| `CANCEL` | 取消当前任务或当前交互 | 有任务在执行，或处于 `TURNING_TO_USER` / `LISTENING` / `PAUSED` | `NO_ACTIVE_TASK`、`TASK_MISMATCH` |
| `CONFIRM` | 用户确认已放好垃圾 / 已取走物品 | `WAIT_LOAD`、`WAIT_TAKE` | `NOT_WAITING` |
| `LISTEN_END` | 这次没有听到指令，或没听懂 | 任何状态都返回成功；只有 `LISTENING` 时会回到 `IDLE` | — |
| `CONTINUE` | 从调试断点继续下一步（见 3.2） | `PAUSED` | `NOT_PAUSED` |
| `RESET` | 失败后人工复位 | `FAILED` | `NOT_FAILED` |

- `CANCEL`：Task Manager 通过标准 ROS 2 Action Cancel API 取消当前 goal。服务立即返回，`success=true` 只表示取消请求已发出；**`CANCELED` 要等执行器确认停止后才在 `/task/status` 上发布**。5 秒内得不到停止确认则进入 `FAILED`（`STOP_NOT_CONFIRMED`），不会回到 `IDLE`。没有 goal 在执行时（等待起步条件、`WAIT_LOAD`、`WAIT_TAKE`、`LISTENING`）取消立即生效。
- `CONFIRM`：`WAIT_LOAD` 确认后前往垃圾桶，`WAIT_TAKE` 确认后返回 Home。Task Manager 不检查托盘，完全相信这次确认。

### 4.7 Wake.srv

```text
# Request
bool has_direction     # false：声源方向未知或不可靠
float32 yaw_degrees    # 声源相对机器人正前方的方向，度，逆时针为正（用户在左侧为正）
---
# Response
bool accepted          # false：机器人正在移动（BUSY）或处于 FAILED
bool turning           # true：底盘正在转向，等 /task/status 变为 LISTENING 再录音
string state           # 调用返回时 Task Manager 的状态
string error           # "" / BUSY / FAILED_NEEDS_RESET
```

语音模块每次检测到唤醒词都调用一次。是否转向由 Task Manager 决定，语音模块只需要按返回值行动：

| 返回 | 语音模块该做什么 |
|---|---|
| `accepted=true, turning=true` | 播放应答音；等 `/task/status` 的 `state` 变为 `LISTENING`；再播提示音并开始录音。`IDLE` 时的第一次唤醒和 `LISTENING` 时的再次唤醒都可能得到这个返回 |
| `accepted=true, turning=false` | 播放应答音后直接播提示音并录音（`state` 为 `LISTENING`、`WAIT_LOAD` 或 `WAIT_TAKE`） |
| `accepted=false` | 机器人在忙。仍然录音，但只处理 "stop"（转成 `CANCEL`） |

### 4.8 多模态模块对接流程

这是语音/多模态模块需要实现的全部对接，按一次交互的顺序：

```text
1. 检测到唤醒词，估计声源方向
      └─► 调用 /interaction/wake(has_direction, yaw_degrees)
2. 按 4.7 的表决定何时开始录音（turning=true 时等 LISTENING）
3. 录音 → 语音识别 → 理解，然后只做下面四件事之一：

   听到的内容                     当前状态                 调用
   ─────────────────────────────────────────────────────────────────────────
   stop / 停止类                  任意                     /task/control  CANCEL
   确认（done / 好了 / 拿走了）   WAIT_LOAD / WAIT_TAKE    /task/control  CONFIRM
   四种任务之一                   LISTENING                /task/submit
   唤醒词（等指令期间再次听到）   LISTENING                /interaction/wake（回到第 1 步）
   噪声 / 听不懂                  LISTENING                不调用：询问用户后重新录音
   没有声音                       LISTENING                /task/control  LISTEN_END
```

- 当前状态从 `/task/status` 读（`RELIABLE + TRANSIENT_LOCAL`，后加入也能拿到最新一条）。
- 等指令期间语音模块要同时检测唤醒词：听到就按第 1 步再调用一次 `/interaction/wake`，由 Task Manager 决定是否再转。
- `LISTENING` 里听到噪声或没听懂：询问用户（提示音或语音，属于模块内部）后重新录音，不调用任何服务。Task Manager 保持 `LISTENING`，直到提交任务或 `listen_timeout_s` 到时回 `IDLE`；语音模块从 `/task/status` 看到不再是 `LISTENING` 就停止询问。
- 在 `WAIT_LOAD` / `WAIT_TAKE` 里没听懂时什么都不用调，机器人继续等。
- 任务坐标不由多模态模块提供，只给任务类型、物品名和描述。
- `stop` 应在本地用关键词直接识别，不经过 LLM，保证断网也能停。
- 机器人说话（TTS）、提示音、录音和识别的细节都留在多模态模块内部，不进公共接口。

## 5. 状态机执行逻辑

推荐用 Python `rclpy` 实现。状态机保存当前任务、步骤序列、步骤索引和当前 Action Goal Handle。

### 5.1 任务步骤表

```python
TASK_FLOWS = {
    "FETCH_BOX": [
        ("NAVIGATE", "box", "go_to_source"),
        ("MANIPULATE", "PICK_TO_TRAY", "pick"),
        ("NAVIGATE", "user_delivery", "go_to_user"),
        ("TURN", 180.0, "present_tray"),
        ("WAIT_TAKE", None, "wait_take"),
        ("NAVIGATE", "home", "return_home"),
    ],
    "FETCH_TABLE": [
        ("NAVIGATE", "table", "go_to_source"),
        ("MANIPULATE", "PICK_TO_TRAY", "pick"),
        ("NAVIGATE", "user_delivery", "go_to_user"),
        ("TURN", 180.0, "present_tray"),
        ("WAIT_TAKE", None, "wait_take"),
        ("NAVIGATE", "home", "return_home"),
    ],
    "TURN_OFF_LIGHT": [
        ("NAVIGATE", "light_switch", "go_to_switch"),
        ("MANIPULATE", "TURN_OFF_LIGHT", "switch_off"),
        ("NAVIGATE", "home", "return_home"),
    ],
    "THROW_TRASH": [
        ("NAVIGATE", "user_delivery", "go_to_user"),
        ("TURN", 180.0, "present_tray"),
        ("WAIT_LOAD", None, "wait_load"),
        ("NAVIGATE", "rubbish_bin", "go_to_bin"),
        ("MANIPULATE", "DROP_TRASH", "drop"),
        ("NAVIGATE", "home", "return_home"),
    ],
}
```

每一步是 `(类型, 目标, 步骤名)`。`NAVIGATE` 步骤的第二项即路点名，发送为 `MoveTo` 的 `target_type="WAYPOINT"`、`waypoint=<路点名>`。`TURN` 步骤发送为 `target_type="TURN"`，第二项是角度。`WAIT_LOAD` / `WAIT_TAKE` 不发任何 goal，只等 `CONFIRM`。实际步骤表在 `mlkdrg_control/task_fsm.py`。

### 5.2 任务管理器伪代码

```python
def start_task(task):
    if state != "IDLE":
        return reject("BUSY")
    if not validate_task(task):
        return reject("INVALID_TASK")

    task_id = new_task_id()
    steps = TASK_FLOWS[task.task_type]
    step_index = 0
    execute_next_step()


def execute_next_step():
    if step_index >= len(steps):
        finish_task()
        return

    operation, target = steps[step_index]

    if operation == "NAVIGATE":
        state = "RETURNING" if target == "home" else "NAVIGATING"
        check_and_send_navigation_goal(target)

    elif operation == "MANIPULATE":
        state = "MANIPULATING"
        check_and_send_arm_goal(target)

    elif operation in ("WAIT_LOAD", "WAIT_TAKE"):
        state = operation
        begin_wait_for_user_confirm()   # 等 /task/control 的 CONFIRM


def on_action_result(result):
    if not is_current_goal(result):
        return
    if not result.success:
        fail_task(result.error)
        return
    if not verify_step_result(result):
        fail_task("VERIFICATION_FAILED")
        return

    step_index += 1
    execute_next_step()
```

以上是流程伪代码。实际实现为 `mlkdrg_control/task_fsm.py`（纯 Python 状态机，不依赖 ROS，带单元测试）和 `mlkdrg_control/task_manager_node.py`（接 ROS 的节点，异步 Action Client）。每一步都会写入 `~/.ros/mlkdrg_task_logs/` 下的 JSON Lines 日志。

### 5.3 必须保留的安全约束

第 1～4 条依赖 `/robot/state`。目前还没有真实的状态聚合节点发布它，所以这些检查由参数 `require_robot_state` 控制，**默认关闭**（关闭时启动会打印警告，底盘和机械臂起步前不做互锁检查）。`WAIT_LOAD` / `WAIT_TAKE` 不依赖 `/robot/state`。状态聚合节点就绪后应把该参数设为 `true`。

1. **底盘与机械臂互锁**：底盘开始移动前确认机械臂已收回；机械臂操作前确认底盘停止、已到位且工作区域安全。不能只凭上一个 Action 的成功推断当前状态安全。
2. **取物验证**：`PICK_TO_TRAY` 后确认物体匹配且托盘为 `LOADED`，不只依赖 VLA 的自报告。
3. **用户交接**：`WAIT_LOAD` / `WAIT_TAKE` 以用户的语音确认为准，不检测托盘；期间唤醒不转向；等待有超时。搬运途中托盘意外变空仍视为掉落异常。
4. **丢垃圾前置检查**：进入 `DROP_TRASH` 前确认托盘已装载；完成后确认清空。
5. **超时**：导航、机械臂操作和等待取物都必须设置超时；超时后停止调度和安全处理，不能无限等待。
6. **取消**：只取消活动的 Action Goal；对于持物状态使用安全保持策略，不得在取消时无条件张开夹爪。
7. **幂等和任务关联**：每个任务有 `task_id`；每次实际动作有独立 `command_id`。相同 `command_id` 的重投递不能再次造成移动或抓取。忽略不属于当前活动调用的迟到反馈。
8. **失败不自动跳下一步**：状态进入 `FAILED` 后保留错误信息，明确恢复方式，不能继续调用后续动作。

## 6. 代码位置、构建与运行

第一版没有拆成多个包：接口单独成包，其余节点都在现有的 `mlkdrg_control` 包里。

```text
HCR_ws/src/HCR2026_MilkDragon/           # mlkdrg_control 包（ament_python）
├── xlerobot_interfaces/                 # 接口包（ament_cmake），嵌套在仓库内
│   ├── srv/   Wake.srv  SubmitTask.srv  TaskControl.srv
│   ├── action/ MoveTo.action  ArmTask.action
│   └── msg/   RobotState.msg  TaskStatus.msg
├── mlkdrg_control/
│   ├── task_fsm.py              # 任务状态机（纯 Python）
│   ├── task_manager_node.py     # Task Manager 节点
│   ├── move_to_server.py        # /navigation/move_to 服务端
│   ├── base_turn.py             # 转向控制与航向融合（纯 Python）
│   ├── voice_node.py            # 语音节点（Multimodal）
│   ├── task_parser.py           # 语音文本 → 任务（纯 Python）
│   ├── xvf_service.py           # 麦克风服务（Linux，进程内读取声源方向）
│   ├── direction_calibrate.py   # 麦克风方向与底盘转向的标定工具
│   ├── direction_calibration.py # 标定算法（纯 Python）
│   └── sim_robot.py             # 模拟机械臂与 /robot/state，仅用于测试
├── launch/task_manager.launch.py
├── voice/  sound_localization/  # 从 feature/task-manager 分支原样带入
└── config/waypoints.yaml  config/99-mlkdrg-respeaker.rules
```

地图目标位姿由 Navigation 模块维护（`config/waypoints.yaml`），Task Manager 只使用路点名。机械臂模块（`/manipulation/execute` 的真实服务端）和 `/robot/state` 的状态聚合节点还没有实现。

**构建**

接口包嵌套在 `mlkdrg_control` 的目录里，colcon 默认不会进入一个包的子目录，所以要显式加一个搜索路径。本机 CMake 会找到 `~/.local/bin` 里不带 `empy` 的 Python，需要指定系统 Python：

```bash
cd ~/HCR_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install \
  --base-paths src src/HCR2026_MilkDragon/xlerobot_interfaces \
  --packages-select xlerobot_interfaces mlkdrg_control \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
```

**运行**

```bash
# 底盘（空跑，不写电机）+ MoveTo 服务端 + Task Manager
ros2 launch mlkdrg_control task_manager.launch.py

# 真机
ros2 launch mlkdrg_control task_manager.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]'

# 加上模拟机械臂和模拟导航，演练四条任务流程
ros2 launch mlkdrg_control task_manager.launch.py nav:=sim arm:=sim

# 带断点启动：每一步之后都停，发 CONTINUE 才继续（见 3.2）
ros2 launch mlkdrg_control task_manager.launch.py nav:=sim arm:=sim "pause_after:=['all']"

# 加上语音
ros2 launch mlkdrg_control task_manager.launch.py voice:=true speaker:=default
```

完整的启动步骤见 [LAUNCH_INSTRUCTIONS.md](LAUNCH_INSTRUCTIONS.md)。不接语音时，可以手动模拟语音模块的调用：

```bash
# 唤醒，声源在左前方 30°：正角度必须让机器人向左（俯视逆时针）转
ros2 service call /interaction/wake xlerobot_interfaces/srv/Wake \
  "{has_direction: true, yaw_degrees: 30.0}"

# 提交任务
ros2 service call /task/submit xlerobot_interfaces/srv/SubmitTask \
  "{task_type: THROW_TRASH}"

# 机器人到用户面前转 180° 后停在 WAIT_LOAD，模拟用户说"好了"
ros2 service call /task/control xlerobot_interfaces/srv/TaskControl "{operation: CONFIRM}"

ros2 service call /task/control xlerobot_interfaces/srv/TaskControl "{operation: CANCEL}"
ros2 topic echo /task/status
```

指南针默认开启（`use_compass:=true`）：手机上打开 Phone IMU 应用并把目标设为本机的 5005 端口即可，没有数据时转向自动只用轮式里程计。

### 6.1 语音节点现状

对接流程见 4.8。仓库里的 `voice_node` 已按该流程做了最小适配（原样运行 `voice/voice_command.py` 的语音循环，把唤醒、指令、确认接到上面三个服务），但**没有用真实音频跑过**，可以直接替换成别的实现，只要遵守 4.7 和 4.8。

- 文本转任务：含 stop / halt / cancel 等词直接取消，不经过 LLM；等待交接时含 done / ready / okay / taken 等词即确认；其余优先交给 LLM（输出限定为四种任务类型），没有 API Key 或 LLM 失败时退回关键词规则。
- 每次交互写入 `~/.ros/mlkdrg_voice_logs/`，其中 `user_after_turn_deg` 是转向后用户说指令时的方向，接近 0 说明麦克风与底盘已对齐。
- 麦克风方向与底盘转向的符号和零点用 `ros2 run mlkdrg_control direction_calibrate` 标定，结果存在 `~/.ros/mlkdrg_direction_calibration.json`。

本机运行语音前还需要三件事（都需要人工操作）：

1. `sudo apt install libportaudio2`：`sounddevice` 依赖的 PortAudio 库本机没有装。
2. 安装 `config/99-mlkdrg-respeaker.rules`（文件内有命令）并重新插拔麦克风，否则没有权限读取声源方向。
3. 检查 reSpeaker 的音频：目前在本机直接 `arecord -D hw:2,0 -f S16_LE -r 16000 -c 2` 会报 I/O 错误，PipeWire 也录不到数据，与本仓库代码无关，可能需要重新插拔或换一个 USB 口。

## 7. 实施进度

1. **任务管理器（已完成）**：状态机、交互（唤醒→转向→听指令）、四条任务流程、语音确认、取消、超时和失败处理、调试断点，单元测试覆盖；配合模拟导航和模拟机械臂跑通过。
2. **转向（空跑已完成，真机待测）**：唤醒转向和交接前的 180° 转向都经 `MoveTo` 的 `TURN` 执行，航向融合指南针。
3. **底盘导航接入**：建图后在 `config/waypoints.yaml` 录入 `box`、`table`、`light_switch`、`rubbish_bin`、`user_delivery`、`home` 六个路点。
4. **机械臂接入**：实现 `/manipulation/execute` 的真实服务端和 `/robot/state` 的状态聚合，然后打开 `require_robot_state`。
5. **语音真机联调**：按 4.8 对接，用真实音频跑通唤醒 → 转向 → 指令 → 任务 → 语音确认。

## 8. 设计总结

第一版只保留：

- **4 种业务任务**：盒子取物、桌上取物、关灯、丢垃圾；任务前有唤醒 → 转向用户 → 听指令的交互。
- **11 个状态**：`IDLE`、`TURNING_TO_USER`、`LISTENING`、`NAVIGATING`、`MANIPULATING`、`WAIT_LOAD`、`WAIT_TAKE`、`RETURNING`、`COMPLETED`、`FAILED`、`CANCELED`。
- **7 个 ROS 2 公共接口**：3 个 Service、2 个 Action、2 个 Topic。

核心采用 **统一状态机 + 可配置任务步骤表**。未来新增任务时，优先组合已有的导航与机械臂动作，不必复制独立状态机。
