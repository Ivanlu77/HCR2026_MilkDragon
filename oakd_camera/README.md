# OAK-D 双目相机读取 / 实时预览

读取 Luxonis **OAK-D**（Movidius MyriadX）上的三个摄像头，并在相机上计算双目深度：

| 窗口 | 传感器 | 说明 |
|---|---|---|
| `OAK-D left` / `OAK-D right` | OV9282 ×2（1280×800） | 左右黑白相机（双目） |
| `OAK-D rgb` | IMX378 | 中间的彩色相机 |
| `OAK-D depth` | 双目计算 | 彩色深度图，暖色近、冷色远、黑色无效；中心十字处显示距离（mm） |

Windows / macOS / Linux 都能用。

## 安装

需要 Python 3.10 以上。

```bash
pip install -r requirements.txt
```

## 运行

**Windows**：双击 `preview_windows.bat`，或者：

```bat
python oakd_view.py
```

**macOS / Linux**：

```bash
python oakd_view.py
```

| 按键 / 参数 | 作用 |
|---|---|
| `q` / `Esc` | 退出 |
| `s` | 把当前画面保存到 `snapshots/`（深度另存一张 16 位 `_depth_raw.png`，单位 mm） |
| `--no-rgb` | 不开彩色相机 |
| `--no-depth` | 不计算深度 |
| `--size 1280x800` | 左右相机/深度用原始分辨率（默认 `640x400`） |
| `--rgb-size 1920x1080` | 彩色相机分辨率（默认 `640x480`） |
| `--fps 15` | 帧率（默认 30） |
| `--snapshot 目录` | 不弹窗口，拍一组存到该目录后退出 |

## 常见问题

- **`No OAK device found`**：检查 USB 线；尽量用 **USB 3** 口和线（蓝色口），确认没有别的程序（比如另一个预览窗口、DepthAI Viewer）在占用相机。
- **跑一会儿就断开（`X_LINK_ERROR` / `OAK-D disconnected`）**：基本都是供电不足。第一代 OAK-D 要**接自带的 5V 电源适配器**，只靠 USB 供电（尤其经过集线器）很容易掉线；另外要用 USB 3 线直连电脑。
- **深度图黑块多**：OAK-D 在 640×400 下大约 **35 cm 以内**测不出深度，物体太近、表面无纹理或反光的地方也会变黑。
- **刚启动画面过亮或过暗**：自动曝光需要一两秒才能稳定。
- 用的是 **depthai 3.x**，API 和网上不少 2.x 的旧教程不一样。
