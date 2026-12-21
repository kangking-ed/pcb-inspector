# -*- coding: utf-8 -*-
"""
检出效果对比工具 —— 用 NMS 后的真实数字说话

========== 为什么要有这个工具 ==========
之前手工写 ONNX 解码时漏了 NMS，导致同一个缺陷被重复计数
（一张图报 20 多个框，其实是同一个位置），
得出的「平均 7.3 框/张」是错的。真实值是 1.0 框/张。

YOLO 的原始输出是每个 anchor 一组预测，必须过 NMS 才是最终结果。
本工具统一走 PyTorch 推理（内置 NMS），保证数字可信。

用法:
    python tools/compare_models.py                      # 对比 best.pt 与 4cls
    python tools/compare_models.py --imgs 某目录
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(r"D:\PCB-ZhiJian")
DEFAULT_IMGS = Path.home() / "Desktop" / "显微抓图"
DESKTOP = Path.home() / "Desktop"
REPORT = PROJECT / "reports" / "模型对比.csv"


def read_img(p: Path):
    try:
        return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def run_model(pt: Path, imgs: list[Path], conf: float = 0.25):
    """跑模型，返回 {图片名: [(类别名, 置信度), ...]}"""
    from ultralytics import YOLO
    y = YOLO(str(pt))
    names = y.model.names if isinstance(y.model.names, dict) else {}
    out = {}
    for p in imgs:
        r = y.predict(str(p), imgsz=800, conf=conf, verbose=False, device="cpu")[0]
        dets = []
        for b in r.boxes:
            cid = int(b.cls)
            nm = names.get(cid, str(cid))
            dets.append((nm, float(b.conf)))
        out[p.name] = dets
    return out, names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs", type=str, default="")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    root = Path(args.imgs) if args.imgs else DEFAULT_IMGS
    if not root.is_dir():
        print(f"目录不存在: {root}")
        return 1

    imgs = sorted(p for p in root.rglob("*")
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not imgs:
        print(f"{root} 里没有图片")
        return 1

    models = {
        "原8类 best.pt": PROJECT / "runs" / "optimized_yolov8n" / "weights" / "best.pt",
        "4类 4cls": PROJECT / "runs" / "4cls" / "weights" / "best.pt",
    }
    models = {k: v for k, v in models.items() if v.exists()}
    if not models:
        print("找不到任何模型权重")
        return 1

    print("=" * 72)
    print(f"模型对比   图片 {len(imgs)} 张   conf>={args.conf}   (NMS 已生效)")
    print("=" * 72)

    results = {}
    for label, pt in models.items():
        res, names = run_model(pt, imgs, args.conf)
        results[label] = res
        total = sum(len(v) for v in res.values())
        with_box = sum(1 for v in res.values() if v)
        print(f"\n{label}  ({pt.stat().st_size/1024/1024:.2f} MB)")
        print(f"  类别: {list(names.values())}")
        print(f"  总框 {total}   平均 {total/len(imgs):.2f}/张   "
              f"有检出 {with_box}/{len(imgs)} 张")

    # 逐图明细
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    labels = list(models.keys())
    with REPORT.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["图片"] + [f"{l} 框数" for l in labels]
                   + [f"{l} 类别" for l in labels])
        for p in imgs:
            row = [p.name]
            row += [len(results[l].get(p.name, [])) for l in labels]
            row += [";".join(f"{n}({s:.2f})" for n, s in results[l].get(p.name, []))
                    or "-" for l in labels]
            w.writerow(row)
    print(f"\n逐图明细: {REPORT}")

    # 桌面四张（人工判对错）
    print("\n" + "=" * 72)
    print("桌面四张缺陷图（真实类别已知，可直接判对错）")
    print("=" * 72)
    truth = {"划痕": "scratch", "多余铜": "spurious_copper",
             "缺铜": "missing_copper", "污渍": "stain"}
    for cn, expect in truth.items():
        p = DESKTOP / f"{cn}.png"
        if not p.exists():
            continue
        print(f"\n{cn}.png  (应检出 {expect})")
        for l in labels:
            r = run_model(models[l], [p], args.conf)[0]
            dets = r.get(p.name, [])
            hit = any(n == expect for n, _ in dets)
            best = ""
            if dets:
                best = ", ".join(f"{n}({s:.2f})" for n, s in
                                 sorted(dets, key=lambda x: -x[1])[:5])
            print(f"  {l:14s} {len(dets):2d} 框  {'命中' if hit else '未命中'}   {best}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
