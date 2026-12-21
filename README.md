# PCB 智检 · PCB Surface Defect Inspection

基于 **YOLOv8 + ONNX Runtime + PySide6** 的印刷电路板（PCB）表面缺陷检测桌面软件。

支持图片批量检测、摄像头实时检测、结果可视化与报表导出，可在无 Python 环境的 Windows 机器上以单文件 exe 运行，并可选 NVIDIA GPU 加速。

---

## 功能特性

- **缺陷检测**：识别 4 类常见 PCB 表面缺陷 —— 缺铜、多余铜、划痕、开路
- **双后端推理**：Ultralytics 原生推理（训练/评估）+ ONNX Runtime 独立推理（部署）
- **GPU 加速**：自动探测 CUDA，有显卡走 GPU，无显卡回退 CPU，功能一致
- **桌面界面**：PySide6 三栏布局（文件列表 / 图像预览 / 结果统计），浅色主题
- **实时检测**：支持 USB 摄像头取流检测
- **结果导出**：检测框叠加图、CSV / JSON 结构化结果
- **FP16 优化**：推理耗时约减半，精度损失小于 0.4 个百分点

## 检测类别

| 中文名 | 标签 | 说明 |
| --- | --- | --- |
| 缺铜 | `missing_copper` | 铜箔缺失或蚀刻过度 |
| 多余铜 | `spurious_copper` | 残留多余铜箔 |
| 划痕 | `scratch` | 表面机械划伤 |
| 开路 | `open_circuit` | 线路断开 |

> 完整 8 类模型（含 `mouse_bite`、`copper_burr`、`stain`、`short`）的训练配置见 `datasets/pcb_data.yaml`。

## 性能指标

基线模型 YOLOv8n，输入 640，独立测试集 478 张：

| 指标 | 数值 |
| --- | --- |
| mAP@50 | 74.48% |
| mAP@50-95 | 51.49% |
| Precision | 75.77% |
| Recall | 69.85% |

实例级统计（478 张测试图）：召回 84.28%，精确率 74.72%，漏检 86，误检 156。

**关于优化的诚实结论**：优化实验改善了稀有类检出（`short` +5.58、`open` +3.89），但整体 mAP 未超越基线 —— 强增强叠加 800 分辨率后，120 轮训练预算不足以让模型完全恢复收敛。这是一个真实的工程权衡记录，而非"全面提升"的宣传。

## 快速开始

### 方式一：直接运行打包版

下载 Releases 中的 `PCB智检.exe`，双击即可，无需安装 Python 或任何依赖。

首次启动加载模型约 1–2 秒，底部状态栏会显示当前推理后端：

```
模型就绪: best.onnx provider=CUDA (GPU) 4 类 imgsz=800
```

显示 `CUDA (GPU)` 表示正在使用显卡加速；显示 `CPU` 说明本机没有可用 NVIDIA 显卡或驱动，速度较慢但功能完全正常。

### 方式二：源码运行

```bash
# 1. 安装依赖（建议使用虚拟环境）
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. 启动图形界面
python application/main.py

# 3. 或使用命令行独立检测（不依赖 Ultralytics）
python detection/predict_onnx.py --image datasets/samples/5810_t_002.jpg
python detection/predict_onnx.py --image datasets/samples --limit 10
python detection/predict_onnx.py --image pcb.jpg --provider cpu
```

## 项目结构

```
pcb-inspector/
├── application/              # PySide6 桌面应用
│   ├── main.py               # 程序入口
│   ├── main_window.py        # 主窗口与三栏布局
│   ├── detector_engine.py    # 检测引擎封装
│   ├── camera_worker.py      # 摄像头取流线程
│   ├── image_viewer.py       # 图像预览与画框
│   ├── workers.py            # 检测工作线程
│   ├── cuda_bootstrap.py     # CUDA 动态库路径探测
│   ├── crashlog.py           # 崩溃日志
│   └── style.py              # 界面配色与样式
├── detection/
│   ├── predict_onnx.py       # ONNX 独立推理（手写后处理 + NMS）
│   └── predict_image.py      # Ultralytics 推理
├── train/
│   ├── train_baseline.py     # 基线训练
│   ├── train_optimized.py    # 优化训练
│   ├── evaluate_compare.py   # 模型对比评估
│   ├── evaluate_test_set.py  # 测试集评估
│   └── export_onnx.py        # 导出 ONNX
├── tools/
│   ├── check_dataset.py      # 数据集完整性检查
│   ├── day2_data_analysis.py # 数据分布可视化分析
│   ├── batch_eval.py         # 批量评估
│   └── compare_models.py     # 模型性能对比
├── models/
│   └── best.onnx             # 训练好的 4 类模型
├── datasets/
│   ├── pcb_data.yaml         # 训练数据配置
│   └── samples/              # 示例图片
├── docs/                     # 环境搭建说明
├── assets/                   # 图标资源
└── requirements.txt
```

## 训练自己的模型

```bash
# 1. 按 YOLO 格式准备数据集
#    datasets/PCB-IND/YOLO/images/{train,val,test}/
#    datasets/PCB-IND/YOLO/labels/{train,val,test}/

# 2. 检查数据集完整性
python tools/check_dataset.py

# 3. 开始训练
python train/train_baseline.py

# 4. 导出 ONNX
python train/export_onnx.py
```

`datasets/pcb_data.yaml` 中的 `path` 使用相对路径，请在项目根目录下执行训练命令。

## 环境要求

- Python 3.11+
- Windows 10 / 11（打包版）
- 可选：NVIDIA 显卡 + CUDA 12.x（启用 GPU 加速）

关键依赖：`ultralytics` / `onnxruntime` / `PySide6` / `opencv-python` / `torch`。完整版本锁定见 `requirements.txt`。

## 数据集

示例图片来自 **PCB-IND** 工业缺陷数据集。完整数据集（4789 张 300×300 图像，5931 个有效标注框）体积较大，未随仓库分发，请自行获取并按上述格式组织。

数据集已知情况：127 个空标签、1 条高度为 0 的无效标注，原始标签未作修改。

## 已知限制

- 数据集类别严重不平衡（最多类与最少类比例约 13:1），稀有类检出率偏低
- 短边小于 10 像素的极小目标（246 个标注框）容易漏检
- 小样本类别在跨批次图像上泛化能力有限

## 许可证

[MIT License](LICENSE)

## 致谢

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [ONNX Runtime](https://github.com/microsoft/onnxruntime)
- [PySide6](https://doc.qt.io/qtforpython/)
