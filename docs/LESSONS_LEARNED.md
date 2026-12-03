# 踩过的坑：现象、原因、解决

做项目时遇到过的问题，留作以后排查的经验。每条写清楚**现象**（当时看到什么）、
**原因**和**解决 / 以后怎么做**。新遇到的问题请按同样格式往下加。

相关文档：[ARM_JETSON.md](ARM_JETSON.md)、[LAUNCH_INSTRUCTIONS.md](LAUNCH_INSTRUCTIONS.md)、
[DATA_COLLECTION.md](DATA_COLLECTION.md)、[SMOLVLA_TENSORRT.md](SMOLVLA_TENSORRT.md)。

---

## 启动与运行

### 页面一直显示“底盘在动”，机械臂不肯动

- **现象**：没连底盘（或启动后才连），控制台提示“不能开始：底盘在动：底盘停稳后机械臂才会动”。
- **原因**：`robot_state` 根据 `/wheel/odom`（0.5 s 内）判断 `base_stopped`。没有里程计时按“没停稳”
  处理（`BASE_NOT_STOPPED`），这是有意的安全设计。底盘没接上时 `omni_drive` 启动就退出了，之后插上
  也不会自己恢复。
- **解决**：**先接好底盘再跑 `./start.sh`**。启动后才接的，要重启 `start.sh`。

### 笔记本 `start.sh` 编译 arm_station 报错 “can't copy …py”

- **现象**：切换或回退分支后，colcon 报某个 `.py` 无法复制。
- **原因**：`--symlink-install` 在 `build/`、`install/` 里留下了指向已删除文件的旧符号链接。
- **解决**：`rm -rf build/arm_station install/arm_station` 后重新编译。切分支后遇到奇怪的编译错误，
  先试这个。

### Jetson 上 `colcon build --packages-select arm_station` 说找不到包

- **原因**：Jetson 的工作区只编译它需要的包，要带 `--base-paths`（见 `scripts/start_arm.sh`）。
- **解决**：
  ```bash
  cd ~/HCR_ws && colcon build --symlink-install \
      --base-paths src/HCR2026_MilkDragon/arm_station --packages-select arm_station
  ```
  只改已有的 `.py`（符号链接）不用重编；**新增文件**要重编，否则 install 里没有它。

### arm_station 启动后模型不预加载

- **原因**：预加载要等两条机械臂都在收起姿态（误差 8° 以内）。
- **解决**：启动 `start_arm.sh` 前先把机械臂摆回收起姿态。

### 停 arm_station 时机械臂往下掉

- **原因**：正常关闭会断扭矩。关闭可能要 15 s 以上（先 SIGINT，超时再 SIGTERM）。
- **解决**：停之前先扶住机械臂，或者先让它回到收起姿态。反过来，SIGKILL 不会发断扭矩命令，
  舵机会停在原位撑住。

### 重启 arm_station 被拒绝 “already running”

- **原因**：之前的实例（比如别人手动开的）还在运行。
- **解决**：按 PID 停掉旧实例。**不要**用 `pkill -f "lib/arm_station/"` 这种宽泛的模式：它会匹配到
  自己这条命令所在的 ssh shell，把自己也杀掉。用带锚定的 `pgrep -f '^/usr/bin/python3 .*lib/arm_station/'`
  先看清楚再杀。

### Jetson 关机

- `sudo poweroff` 需要密码，远程自动化做不到。先停掉 arm_station、执行一次 `sync`，再在本机上
  关机或拔电。

---

## 模型与部署

### 新模型的 chunk_size 变了，TensorRT 校验数据生成失败

- **现象**：`verify_smolvla_trt --generate` 报噪声形状不对（期望 50，实际 40）。
- **原因**：新的 SmolVLA 检查点 `chunk_size` 是 50（旧的 40），ACT 是 100（旧的 50）。脚本里写死了
  `(1, 40, 32)`。
- **解决**：从配置里读 `chunk_size` 和 `max_action_dim`，不要写死。换模型后先检查这两个参数。
  ACT 运行时仍用 `n_action_steps=20`。

### 重新导出 ONNX 后 `checksums.json` 对不上

- **原因**：`export_onnx.py` 先写校验和，`export_rtc.py` 之后又改了 `manifest.json` 并加了 RTC 文件。
- **解决**：按顺序 `export_onnx.py` → `export_rtc.py` → **最后重新算一遍** `checksums.json`。
  Jetson 上用 `build_engines_rtc.py --root ~/HCR_ws/deployment/smolvla --precision fp32 --rtc`
  建 engine。这些脚本的 `--root` 默认值不对，一定要手动传。

### 任务句子要和训练数据一字不差

- **现象**：box 任务发出去的是 table 的句子。
- **原因**：语言条件的 SmolVLA 对句子敏感，而 box 和 table 共用同一个操作 `PICK_TO_TRAY`。
- **解决**：句子统一从训练数据的 `meta/tasks.parquet` 里取。`config/arm_instructions.yaml` 支持
  `操作@地点` 的键（如 `PICK_TO_TRAY@box`）按地点覆盖。数据页的任务描述改成了只能从四个训练句子里选。

---

## DAgger / 数据采集

### 一直显示“保存 0 条”，实际什么都没存

- **原因**：新版 LeRobot 把正在录的 episode 缓冲放到了 `dataset.writer.episode_buffer`，代码还在读
  `dataset.episode_buffer`，帧数永远是 0，每次保存都被当成空的跳过。
- **解决**：从 writer 上读（`DaggerControl.buffered()`）。**升级 LeRobot 后要实际录一条再看磁盘上有没有
  `data/`、`videos/`、`meta/episodes/`**，不能只看界面上的数字。

### `Cannot call 'add_frame()' after finalize()`

- **原因**：每一轮结束时，LeRobot 的 `VideoEncodingManager` 会 `finalize()` 数据集，同一个会话里第二次
  “运行策略”就写不进去了。
- **解决**：每轮开始前如果数据集已经 finalize，就用 `LeRobotDataset.resume()` 重新打开
  （`reopen_dataset`）。

### 点“保存并继续”后卡住，再也不动

- **现象**：保存一直不返回；有 3 个子进程 CPU 时间是 0，卡在 `futex_wait`。
- **原因**：LeRobot 保存时默认 fork 进程，每个相机一个进程并行编码视频。DAgger 进程里已经有
  CUDA/TensorRT 和相机线程，fork 出来的子进程会在锁上死锁。笔记本上测试没有 CUDA，所以发现不了。
- **解决**：保存时传 `parallel_encoding=False`，在本进程内依次编码。实测 Jetson 上每个相机约 4.4 s
  （约 260 帧），三个相机一共约 13 s，期间机械臂暂停。**教训：在带 CUDA 或多线程的进程里不要 fork。**

### Ctrl+C 停了 arm_station，DAgger 进程却还在；下一次加载 engine 报 OutOfMemory

- **现象**：`Failed to deserialize …expert_rtc_step.engine`，日志里是 `NvMapMemAllocInternalTagged failed: error 12`。
- **原因**：worker 用 `start_new_session=True` 启动，终端的 Ctrl+C 传不到它。arm_station 关闭时要等它
  60 s + 15 s，但 `ros2 launch` 几秒后就把 arm_station 杀了，worker 成了孤儿，一直占着约 4.7 GB 内存。
  Jetson 内存是 CPU 和 GPU 共用的，新进程就分配不到了。
- **解决**：stdin 关闭（arm_station 没了）后，worker 有 90 s 正常关闭，超时就自己退出
  （`commands/orphan.py`）。遇到 OOM 先查有没有残留进程：
  `ps -eo pid,lstart,cmd | grep commands.data_worker`。

### 数据集名字和任务对不上（bin 的数据存进了 `rollout_dagger_box`）

- **原因**：数据集名字只记住上次输入的内容，换模型时不会跟着变。
- **解决**：选模型时自动填 `owner/dagger_<任务>`（手动改过的除外）。录之前看一眼名字。

### 数据要拷回笔记本

- 数据写在 Jetson 的 `~/HCR_ws/data/<owner>/<name>`。数据页可以拷到笔记本（默认 `~/HCR_ws/data`），
  也可以手动：
  ```bash
  rsync -a -e "ssh -i ~/.ssh/id_ed25519_jetson" \
      milk-dragon@192.168.50.2:HCR_ws/data/jay/<name> ~/HCR_ws/data/jay/
  ```
- 改名直接改文件夹名就行，LeRobot 不在数据里存名字。但会话还开着时不要改。
- 拷完用 `LeRobotDataset(repo_id, root=...)` 加载一次，读第一帧和最后一帧，确认数据是完整的。

---

## 远程操作 Jetson

- 地址 `milk-dragon@192.168.50.2`（网线直连，笔记本是 `192.168.50.1`），用密钥
  `~/.ssh/id_ed25519_jetson` 登录。密钥丢了要在**笔记本上**重新 `ssh-keygen` + `ssh-copy-id`
  （不是在 Jetson 上）。
- Jetson 关机后网线链路就断了，`ssh` 会超时。
- 手动部署到 Jetson 的文件，先在 `~/HCR_ws/model_backups/` 下备份旧版本，部署后对比 md5。
  长期来说，应该让 Jetson 直接 checkout 对应分支，不要一直手动拷文件。
