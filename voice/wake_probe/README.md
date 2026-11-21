# HCR 双语唤醒词

使用 sherpa-onnx 在本地 CPU 上检测「奶龙」和 “Milk Dragon”。检测到唤醒词后，终端显示时间和词名，退出时显示各词的触发次数。此脚本用于独立测试，参数和机器人语音节点分别配置。

## Windows 试跑

从仓库根目录运行 `cd voice/wake_probe`，再在该目录执行以下命令。以下配置使用已经在 Windows 上试跑过的 Python 3.12 和依赖版本。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install sherpa-onnx==2.0.2 sounddevice==0.5.6
curl.exe -fL -o kws-model.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2
tar -xf kws-model.tar.bz2
.\.venv\Scripts\python.exe -X utf8 wake_test.py --levels --seconds 60
```

模型解压目录应为`voice/wake_probe/` 下的 `sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20/`。下载包、解压后的模型和虚拟环境均需在使用时准备。

看到 `Listening` 后，可以说「奶龙」或 “Milk Dragon”。`Mic peak` 显示每秒的麦克风峰值，`Wake detected` 表示检测到唤醒词。按 Ctrl+C 可以提前结束。

| 参数 | 用法 |
| --- | --- |
| `--devices` | 列出音频设备 |
| `--device 1` | 选择编号为 1 的麦克风，实际编号以设备列表为准 |
| `--levels` | 显示麦克风输入峰值 |
| `--seconds 60` | 监听 60 秒，省略时持续监听 |
| `--wav clip.wav` | 测试单声道 16 位 PCM WAV |
| `--keywords other.txt` | 使用指定唤醒词配置，默认使用 `keywords.txt` |
| `--threshold 0.25` | 设置默认触发阈值，默认值为 0.25 |

## Jetson

把脚本、关键词配置和解压后的模型目录放到 Jetson 上，在设备上创建 Linux Python 虚拟环境。根据 Jetson 型号、系统和 Python 版本选择匹配的 aarch64 sherpa-onnx 包或运行时，再验证麦克风和唤醒效果。Jetson 真机尚未验证。
