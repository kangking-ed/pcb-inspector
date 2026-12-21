"""
PCB智检 - 阶段2：优化模型训练

针对数据集三大问题做优化：
  1) 类别不平衡：missing_copper 1364 框 vs open 101 框 -> 开启 copy_paste 增强稀有类
  2) 微小缺陷（copper_burr / mouse_bite）：提高输入分辨率到 800，开启多尺度
  3) 光照差异（HASL / ENIG 表面）：加强 HSV 扰动

运行：D:/PCB-ZhiJian/.venv/Scripts/python.exe D:/PCB-ZhiJian/train/train_optimized.py
产出：D:/PCB-ZhiJian/runs/optimized_yolov8n/weights/best.pt
"""

from pathlib import Path
from ultralytics import YOLO

PROJECT = Path(r"D:\PCB-ZhiJian")
DATA_YAML = PROJECT / "datasets" / "pcb_data.yaml"
PRETRAINED = Path(r"C:\Users\Admin（无密码）\yolov8n.pt")
BASELINE_BEST = PROJECT / "runs" / "baseline_yolov8n" / "weights" / "best.pt"
RUN_DIR = PROJECT / "runs"


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # 从基线 best.pt 继续训练（迁移学习），比从零开始收敛更快、上限更高
    if BASELINE_BEST.exists():
        weights = str(BASELINE_BEST)
        print("从基线 best.pt 继续训练（迁移学习）")
    else:
        weights = str(PRETRAINED) if PRETRAINED.exists() else "yolov8n.pt"
        print("未找到基线权重，从官方 yolov8n.pt 开始")

    model = YOLO(weights)

    print("=" * 60)
    print("优化训练 | imgsz=800 | copy_paste=0.3 | 强HSV")
    print("=" * 60)

    model.train(
        data=str(DATA_YAML),
        epochs=120,
        imgsz=800,            # 小缺陷更清晰（显存吃紧就改回 640）
        batch=12,             # 800 分辨率下适当降 batch
        device=0,
        workers=2,
        amp=True,
        optimizer="auto",
        lr0=0.008,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        # 强增强，针对光照与类别不平衡
        hsv_h=0.025,
        hsv_s=0.9,
        hsv_v=0.6,
        degrees=10.0,
        translate=0.15,
        scale=0.6,
        shear=2.0,
        fliplr=0.5,
        flipud=0.3,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.3,       # 关键：把稀有缺陷粘贴到其他板上，缓解不平衡
        close_mosaic=15,
        val=True,
        plots=True,
        save=True,
        project=str(RUN_DIR),
        name="optimized_yolov8n",
        exist_ok=False,
    )

    print("\n优化训练完成。best.pt 在:", RUN_DIR / "optimized_yolov8n" / "weights" / "best.pt")


if __name__ == "__main__":
    main()
