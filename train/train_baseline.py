"""
PCB智检 - 阶段1：基线模型训练（YOLOv8n）

作用：建立 baseline，作为后续优化实验的对照。
运行：在 PyCharm 中用 .venv 解释器，右键 Run；或命令行：
      D:/PCB-ZhiJian/.venv/Scripts/python.exe D:/PCB-ZhiJian/train/train_baseline.py
产出：D:/PCB-ZhiJian/runs/baseline_yolov8n/weights/best.pt 及训练曲线
"""

from pathlib import Path
from ultralytics import YOLO

# ---------- 路径配置（按你的实际路径写死，避免相对路径歧义）----------
PROJECT = Path(r"D:\PCB-ZhiJian")
DATA_YAML = PROJECT / "datasets" / "pcb_data.yaml"
PRETRAINED = Path(r"C:\Users\Admin（无密码）\yolov8n.pt")
RUN_DIR = PROJECT / "runs"


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # 优先用本地已下载的 yolov8n.pt，避免联网下载失败
    weights = str(PRETRAINED) if PRETRAINED.exists() else "yolov8n.pt"
    model = YOLO(weights)

    print("=" * 60)
    print("基线训练 | 数据:", DATA_YAML)
    print("预训练权重:", weights)
    print("=" * 60)

    model.train(
        data=str(DATA_YAML),
        epochs=80,            # 基线先跑 80 轮，够看收敛趋势
        imgsz=640,            # 原图 300x300，放大到 640 有利于小缺陷
        batch=16,             # RTX 4060 Laptop 8G 显存足够
        device=0,             # 0 = 第一块 GPU；没 GPU 改成 cpu
        workers=2,            # Windows 下 2 比较稳，0 最稳但慢
        amp=True,             # 混合精度，提速省显存
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        hsv_h=0.015,          # 基线：轻度色彩扰动
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        close_mosaic=10,      # 最后 10 轮关掉 mosaic，稳定收敛
        val=True,
        plots=True,
        save=True,
        project=str(RUN_DIR),
        name="baseline_yolov8n",
        exist_ok=False,
    )

    print("\n基线训练完成。best.pt 在:", RUN_DIR / "baseline_yolov8n" / "weights" / "best.pt")


if __name__ == "__main__":
    main()
