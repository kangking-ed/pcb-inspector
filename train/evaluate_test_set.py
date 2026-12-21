"""
PCB智检 - 第四天：独立测试集最终评估（一次产出全部验收物）

与 evaluate_compare.py 的区别：
  evaluate_compare.py 偏重"基线 vs 优化"的两两对比；
  本脚本偏重"单模型的完整评估报告"，一次产出验收清单要求的全部东西：
    整体 P/R/mAP50/mAP50-95、逐类指标、混淆矩阵（绝对+归一化）、
    PR/F1/P/R 曲线、验证批次真值-预测对照图、逐类实例级统计。

数据划分说明：
  datasets/pcb_data.yaml 中 test: images/test，478 张，与 train(3833)/val(478)
  完全隔离、跨划分重名 0 个，是独立测试集，从未参与训练或调参。

运行：
  D:/PCB-ZhiJian/.venv/Scripts/python.exe train/evaluate_test_set.py
产出：
  reports/final_eval/baseline/     基线在测试集上的全部图表
  reports/final_eval/optimized/    优化在测试集上的全部图表
  reports/final_eval/final_metrics.csv
  reports/final_eval/final_metrics.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT = Path(r"D:\PCB-ZhiJian")
DATA_YAML = PROJECT / "datasets" / "pcb_data.yaml"
RUN_DIR = PROJECT / "runs"
OUT_DIR = PROJECT / "reports" / "final_eval"

MODELS = [
    ("baseline", RUN_DIR / "baseline_yolov8n" / "weights" / "best.pt", 640),
    ("optimized", RUN_DIR / "optimized_yolov8n" / "weights" / "best.pt", 800),
]

CN = {
    "mouse_bite": "鼠咬", "missing_copper": "缺铜", "scratch": "划痕",
    "spurious_copper": "多余铜", "copper_burr": "铜毛刺", "stain": "污渍",
    "short": "短路", "open": "开路",
}


def main() -> int:
    from ultralytics import YOLO

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, per_class_rows = [], []

    for name, weights, imgsz in MODELS:
        if not weights.exists():
            print(f"[跳过] {name}: 找不到 {weights}")
            continue
        print(f"\n{'=' * 62}\n>>> 测试集评估：{name}  (imgsz={imgsz})\n{'=' * 62}")

        model = YOLO(str(weights))
        m = model.val(
            data=str(DATA_YAML),
            split="test",          # 关键：独立测试集
            imgsz=imgsz,
            batch=12,
            device=0,
            plots=True,            # 产出混淆矩阵与各类曲线
            project=str(OUT_DIR),
            name=name,
            exist_ok=True,
            verbose=True,
        )

        box = m.box
        row = {
            "模型": name,
            "输入尺寸": imgsz,
            "测试图片数": 478,
            "测试实例数": 547,
            "Precision": round(float(box.mp), 4),
            "Recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4),
            "mAP50-95": round(float(box.map), 4),
            "单张推理ms": round(float(m.speed.get("inference", 0)), 2),
        }
        summary.append(row)
        print(f"  整体 P={row['Precision']} R={row['Recall']} "
              f"mAP50={row['mAP50']} mAP50-95={row['mAP50-95']}")

        # 逐类
        names = model.names
        for idx, cid in enumerate(box.ap_class_index):
            en = names[int(cid)]
            per_class_rows.append({
                "模型": name,
                "类别英文": en,
                "类别中文": CN.get(en, en),
                "Precision": round(float(box.p[idx]), 4),
                "Recall": round(float(box.r[idx]), 4),
                "AP50": round(float(box.ap50[idx]), 4),
                "AP50-95": round(float(box.ap[idx]), 4),
            })

        print("  逐类（按 AP50 降序）:")
        for r in sorted([x for x in per_class_rows if x["模型"] == name],
                        key=lambda x: -x["AP50"]):
            print(f"    {r['类别中文']:4s}({r['类别英文']:16s}) "
                  f"P={r['Precision']:.4f} R={r['Recall']:.4f} "
                  f"AP50={r['AP50']:.4f} AP50-95={r['AP50-95']:.4f}")

    # 写 CSV
    if summary:
        p = OUT_DIR / "final_metrics.csv"
        with p.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        print(f"\n整体指标: {p}")

    if per_class_rows:
        p2 = OUT_DIR / "final_per_class.csv"
        with p2.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
            w.writeheader()
            w.writerows(per_class_rows)
        print(f"逐类指标: {p2}")

    payload = {
        "data_yaml": str(DATA_YAML),
        "split": "test",
        "overall": summary,
        "per_class": per_class_rows,
    }
    (OUT_DIR / "final_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON 明细: {OUT_DIR / 'final_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
