"""
PCB智检 - 阶段3：基线 vs 优化模型对比评估

作用：用独立测试集（478 张）产出大纲要求的"对比实验数据"。
运行：D:/PCB-ZhiJian/.venv/Scripts/python.exe D:/PCB-ZhiJian/train/evaluate_compare.py
产出：
  - D:/PCB-ZhiJian/reports/compare_summary.csv  （可直接贴进实验报告）
  - D:/PCB-ZhiJian/reports/per_class_ap.csv     （每类 AP，用于分析薄弱类别）
"""

from pathlib import Path
import csv
from ultralytics import YOLO

PROJECT = Path(r"D:\PCB-ZhiJian")
DATA_YAML = PROJECT / "datasets" / "pcb_data.yaml"
RUN_DIR = PROJECT / "runs"
REPORT_DIR = PROJECT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "baseline": RUN_DIR / "baseline_yolov8n" / "weights" / "best.pt",
    "optimized": RUN_DIR / "optimized_yolov8n" / "weights" / "best.pt",
}
CLASS_NAMES = ["mouse_bite", "missing_copper", "scratch", "spurious_copper",
               "copper_burr", "stain", "short", "open"]


def evaluate_one(name, weight_path):
    if not weight_path.exists():
        print(f"[跳过] {name}: 找不到 {weight_path}")
        return None
    print(f"\n>>> 评估 {name} ...")
    model = YOLO(str(weight_path))
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",         # 独立测试集，不参与训练
        imgsz=800 if name == "optimized" else 640,
        batch=16,
        device=0,
        plots=True,
        project=str(REPORT_DIR),
        name=f"val_{name}",
    )
    return metrics


def main():
    results = {}
    for name, path in MODELS.items():
        m = evaluate_one(name, path)
        if m is not None:
            results[name] = m

    if not results:
        print("没有可用模型，请先运行训练脚本。")
        return

    # 写汇总 CSV
    with open(REPORT_DIR / "compare_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "mAP50", "mAP50-95", "precision", "recall", "speed_ms_per_img"])
        for name, m in results.items():
            w.writerow([
                name,
                round(m.box.map50, 4),
                round(m.box.map, 4),
                round(m.box.mp, 4),
                round(m.box.mr, 4),
                round(m.speed.get("inference", 0), 2) if hasattr(m, "speed") else "",
            ])

    # 写每类 AP
    with open(REPORT_DIR / "per_class_ap.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class"] + [f"{n}_AP50" for n in results])
        ap_arrays = {n: m.box.ap50 for n, m in results.items()}
        for i, cls in enumerate(CLASS_NAMES):
            w.writerow([cls] + [round(ap[i], 4) if ap is not None and i < len(ap) else ""
                                for ap in ap_arrays.values()])

    print("\n对比完成，报告已写入:", REPORT_DIR)


if __name__ == "__main__":
    main()
