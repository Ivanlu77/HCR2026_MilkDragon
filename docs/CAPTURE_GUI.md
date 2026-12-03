# Head 相机训练图像采集

已有功能：`object_locator take_photo` 通过 `/object_locator/capture` 拍照；
调试控制台可以保存训练照片；`auto_photo` 会移动底盘按预设视角采集。
这里的独立桌面 GUI 用于手动调整底盘位置并采集图像。

在机器人的桌面终端执行（相机和底盘节点需已启动）：

```bash
cd ~/HCR_ws/src/HCR2026_MilkDragon
bash scripts/capture_gui.sh
```

启动脚本会加载项目的 ROS 域和网络设置，不需要先重新构建。
依赖：系统 Python 的 `rclpy`、`sensor_msgs`、`geometry_msgs`、
`std_msgs`、OpenCV、NumPy 和 Tk（缺 Tk 时安装 `python3-tk`）。
构建 `mlkdrg_control` 并 source 工作区后也可以：

```bash
ros2 run mlkdrg_control capture_gui --object trash_bin
```

1. 默认订阅 `/oak/rgb/head/compressed`，与现有 `arm_head_camera` 的输入一致。
   不重复打开 OAK-D，不依赖机械臂唤醒。可用 `--topic` 改话题：
   `/oak/rgb/image_raw` 为原始图；`/arm/head/image/compressed` 是机械臂用的
   裁剪缩放图，通常仅机械臂唤醒时有图。以 `/compressed` 结尾的话题按
   `sensor_msgs/CompressedImage` 读取，其他按 `sensor_msgs/Image`。
2. 选择保存根目录和物体名（小写英文字母、数字、下划线，最多 40 字符）。
   图像保存到 `~/HCR_ws/photos/<物体名>/*.jpg`；仅预览缩放，保存保留
   收到的完整分辨率，不绘制文字或检测框。压缩输入本身的压缩损失无法恢复。
3. 点击“拍一张”，或设置间隔和张数后开始连拍。连拍开始时固定保存目录和
   物体名；中途修改用于下一次采集。相机断流、重复帧或写盘失败时停止连拍。
4. 勾选“启用底盘控制”，按住六个方向按钮移动，松开或移出按钮停止。
   两个滑块分别调整平移和转向速度。失去窗口焦点也停止移动。
   控制通过 `/cmd_vel_teleop` 接入现有 `twist_mux`；启用期间空闲也发布
   零速度，接管低优先级导航。取消勾选或退出后其他控制器可重新接管。
   默认平移 0.10 m/s，转向 0.35 rad/s。独立 ROS 线程以 20 Hz 发布，
   GUI 心跳超过 0.3 秒未更新时发布零速度。
5. “停止”、空格、Esc 发送项目全局 `/stop`，同时停止连拍。
   “急停”发送 `/estop=true`，保持锁定；“解除急停”发送 false。
   全局停止功能依赖正在运行的 `safety_stop` 节点；窗口显示其安全停止状态。

这是检测训练的图像采集阶段，物体文件夹不等于 YOLO 检测框标注。
后续用 `identification/object_locator/training/finetune.py` 的现有流程
自动标注、检查预览并训练，或将图像导入标注工具手动标框。
ZX1 旧数据已经导入；与新照片一起训练见 [联合训练说明](TRAINING_DATA.md)。
采集时变换距离、物体角度、背景和光照。连拍允许移动中拍照；需要静态清晰
图像时先松开移动按钮再拍。

未收到图像时检查相机驱动、话题名称和 ROS_DOMAIN_ID（项目默认 10）。
本工具需可用的桌面显示；纯 SSH 终端需连接桌面或配置图形转发。
