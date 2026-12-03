# ZX1 旧数据与新采集图像一起训练

本次数据来自 `/media/jay/ZX1 512G/HCR2026/datasets/yolo_identification/`。
使用 `dataset3` 的最新标注，`pill_bottle` 指紫色标签瓶子；
橙/黄色标签瓶子不属于该类别。盘上的旧模型仍按黄色瓶子训练，不能当成
已经适配紫瓶的新模型。

## 本机目录

| 路径（相对 `~/HCR_ws`） | 内容 |
|---|---|
| `datasets/zx1_purple/` | 已标注 YOLO 基础数据，类别 0 药瓶、1 纸箱、2 奶龙图案 |
| `photos/pill_bottle/` | 42 张原图，GUI 新照片也保存到这里 |
| `photos/cardboard_box/` | 33 张原图 |
| `photos/dragon_drawing/` | 63 张原图 |
| `finetune/<时间>/` | 每次准备的联合数据集、标注预览和后续训练输出 |

原始数据有 118 张训练图和 20 张验证图。有一张完全相同的图片同时在
训练集和验证集，标注也相同；本地保留验证图，将训练重复副本放入
`datasets/zx1_purple/excluded_duplicate/`，实际使用 **117 训练 + 20 验证**。
这 137 张图包含 40 个紫瓶框、74 个纸箱框、62 个奶龙框，以及 3 张空标注
背景图。原图仍保留全部 138 张，训练时按文件内容去重。

`data.yaml` 已修正为本地路径，并写入紫瓶外观描述；原配置保存在
`data.original.yaml`。来源和原图 SHA256 记录在 `import_manifest.json`。
ZX1 上的文件未修改。无需一直插着移动硬盘。

## 采集与准备

```bash
cd ~/HCR_ws/src/HCR2026_MilkDragon
bash scripts/capture_gui.sh
```

GUI 保存根目录保持 `~/HCR_ws/photos`，物体名使用 `pill_bottle`、
`cardboard_box`、`dragon_drawing`。`pill_bottle` 场景要包含目标紫瓶。
新增类别如 `trash_bin` 需提供外观说明。

先准备联合数据并检查标注，不启动训练：

```bash
bash scripts/train_yolo.sh --label-only
# 新增垃圾桶类别时：
bash scripts/train_yolo.sh --label-only --object 'trash_bin=rubbish bin'
```

脚本保留基础数据的框、类别顺序、背景图和验证集划分；SHA256 相同的
原图只保留基础数据版本。新图先按类别模型和 YOLO-World 自动标框，
再按固定随机种子分配训练/验证集。紫瓶使用外观描述，不采用旧黄色瓶子
模型给出的药瓶框。未找到本文件夹目标物体的新图会跳过。

预览在终端打印的 `finetune/<时间>/label_preview/` 中，数字对应
`photos.txt`。新增类别至少需要 20 个有效标注框才启动训练。
新图自动标注需要工作区 venv 中的 Ultralytics、YOLO-World 及相关权重，
首次使用可能下载模型；仅使用现有基础数据准备预览无需加载这些模型。

## 训练

基础数据现在即可训练。补拍后，以下命令会重新准备并合并全部数据：

```bash
cd ~/HCR_ws/src/HCR2026_MilkDragon
bash scripts/train_yolo.sh --epochs 100 --imgsz 640 --device cpu
```

有可用 CUDA 的训练机器可改成 `--device 0`，并将本机 `datasets/` 和
`photos/` 一起复制过去，修正 `data.yaml` 中的绝对 `path`。

检查或手工修正某次准备好的标注后，可以直接训练那一份固定的数据集，
避免下一次自动标注覆盖手工检查的结果：

```bash
~/HCR_ws/venv/bin/yolo detect train \
  model=~/HCR_ws/models/yolov8n.pt \
  data=~/HCR_ws/finetune/<时间>/dataset/data.yaml \
  epochs=100 imgsz=640 device=cpu \
  project=~/HCR_ws/finetune/manual_runs name=purple_combined
```

将 `<时间>` 替换成终端输出的目录名。最终模型先用实拍画面检查紫瓶与
橙/黄色瓶子的区分。`train_yolo.sh` 沿用原训练脚本的权重保存行为：
训练完成会写入 `~/HCR_ws/models/<类别名>_best.pt`，同名旧文件会备份；
若机器人配置已经指向这个同名模型，下次启动会加载新权重。
当前只完成了数据准备，尚未开始训练，也没有替换运行模型。
