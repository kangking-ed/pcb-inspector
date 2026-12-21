"""PCB智检 - 阶段4：导出 ONNX 并验证 / 对比推理

对应第二阶段计划「第五天：模型导出与初步检测程序」：
1. 用 best.pt 导出 ONNX；
2. ONNX Runtime 加载并验证：能否加载、输入尺寸、输出张量、能否完成一次推理；
3. 同一张图比较 PyTorch 与 ONNX 的输出（类别、置信度、框位置、耗时、文件大小）。

注意：优化模型训练分辨率为 800，导出与推理都用 800，与训练保持一致，
否则同一张图在 PyTorch/ONNX 之间的结果会不一致，也不符合模型实际训练条件。

运行：
    D:\\PCB-ZhiJian\\.venv\\Scripts\\python.exe D:\\PCB-ZhiJian\\train\\export_onnx.py

产出：
    models/best.onnx
    reports/onnx_compare.csv         PyTorch vs ONNX 对比表
    reports/onnx_compare.json        机器可读明细
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import os

# 关闭 Ultralytics 的自动依赖安装：本机已装 CPU 版 onnxruntime，
# 若放开自动更新它会去装 onnxruntime-gpu[cuda]，耗时且会改动环境。
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("ULTRALYTICS_AUTOINSTALL", "false")

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# CUDA 动态库路径（必须在 import onnxruntime 之前设置）
# onnxruntime-gpu 依赖 cublasLt64_13.dll 等 CUDA 13 运行库。本机未单独安装 CUDA Toolkit，
# 但 PyTorch 已自带整套（torch/lib）。onnxruntime 的 provider DLL 只按 PATH 查找依赖，
# add_dll_directory 对它无效，故把 torch/lib 前置到 PATH。
# ---------------------------------------------------------------------------
import os as _os


def _prepend_torch_cuda_libs() -> None:
    try:
        import torch
        lib = Path(torch.__file__).resolve().parent / "lib"
    except Exception:
        return
    if not lib.is_dir():
        return
    cur = _os.environ.get("PATH", "")
    if str(lib) not in cur:
        _os.environ["PATH"] = str(lib) + _os.pathsep + cur


_prepend_torch_cuda_libs()

import onnxruntime as ort
import torch
from ultralytics import YOLO

PROJECT = Path(r"D:\PCB-ZhiJian")
BEST = PROJECT / "runs" / "optimized_yolov8n" / "weights" / "best.pt"
DATA_ROOT = PROJECT / "datasets" / "PCB-IND" / "YOLO"
MODEL_DIR = PROJECT / "models"
REPORT_DIR = PROJECT / "reports"
ONNX_PATH = MODEL_DIR / "best.onnx"
IMGSZ = 800          # 与优化模型训练分辨率一致
CONF = 0.25
IOU = 0.45
NMS_WARMUP = 3
NMS_REPEAT = 10
COMPARE_IMAGES = 10


def imread_unicode(path: Path) -> np.ndarray | None:
    """中文/全角括号路径必须用 imdecode，cv2.imread 会静默返回 None。"""
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def letterbox(image: np.ndarray, size: int = IMGSZ) -> np.ndarray:
    """YOLO 标准 letterbox：等比缩放 + 灰边填充，保持宽高比。"""
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_w, new_h = round(width * ratio), round(height * ratio)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def gather_test_images(limit: int) -> list[Path]:
    """优先选有标注框的测试图，保证对比时有真实目标可检出。"""
    image_dir = DATA_ROOT / "images" / "test"
    label_dir = DATA_ROOT / "labels" / "test"
    picked: list[Path] = []
    for label in sorted(label_dir.glob("*.txt")):
        if not label.read_text(encoding="utf-8").strip():
            continue
        for suffix in (".jpg", ".jpeg", ".png"):
            candidate = image_dir / f"{label.stem}{suffix}"
            if candidate.exists():
                picked.append(candidate)
                break
        if len(picked) >= limit:
            break
    if not picked:
        picked = sorted(image_dir.glob("*.jpg"))[:limit]
    return picked


def detect_boxes(boxes, names: dict[int, str]) -> list[dict]:
    output = []
    for box in boxes:
        x1, y1, x2, y2 = (round(float(v), 1) for v in box.xyxy[0].tolist())
        output.append({
            "class": names[int(box.cls)],
            "conf": round(float(box.conf), 4),
            "box": [x1, y1, x2, y2],
        })
    output.sort(key=lambda item: -item["conf"])
    return output


def onnx_infer(session, input_name: str, image: np.ndarray) -> np.ndarray:
    tensor = letterbox(image)
    tensor = cv2.cvtColor(tensor, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
    tensor = np.ascontiguousarray(tensor, dtype=np.float32) / 255.0
    return session.run(None, {input_name: tensor})[0]


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """纯 numpy 实现的 NMS，避免依赖 torchvision.ops.nms（CPU 版会导致 CUDA 冲突）。"""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(xx2 - xx1, 0) * np.maximum(yy2 - yy1, 0)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        order = rest[iou <= iou_thr]
    return keep


def decode_onnx_output(raw: np.ndarray, names: dict[int, str],
                        ratio: float, pad_x: float, pad_y: float,
                        conf: float, iou: float) -> list[dict]:
    """把 ONNX 原始输出 (1, 4+nc, N) 解码回原图坐标的检测框。

    输出布局：前 4 行是 cx,cy,w,h（letterbox 尺度，像素单位），后面 nc 行是各类别分数。
    YOLOv8 导出已内置 sigmoid，无需再激活。
    """
    pred = raw[0]                      # (4+nc, N)
    boxes_xywh = pred[:4].T            # (N, 4)
    class_scores = pred[4:].T          # (N, nc)
    cls_ids = class_scores.argmax(axis=1)
    confs = class_scores[np.arange(len(cls_ids)), cls_ids]

    mask = confs >= conf
    if not mask.any():
        return []
    boxes_xywh, confs, cls_ids = boxes_xywh[mask], confs[mask], cls_ids[mask]

    cx, cy, w, h = boxes_xywh.T
    boxes_xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    keep = nms_numpy(boxes_xyxy, confs, iou)
    output = []
    for idx in keep:
        x1 = (boxes_xyxy[idx, 0] - pad_x) / ratio
        y1 = (boxes_xyxy[idx, 1] - pad_y) / ratio
        x2 = (boxes_xyxy[idx, 2] - pad_x) / ratio
        y2 = (boxes_xyxy[idx, 3] - pad_y) / ratio
        output.append({
            "class": names[int(cls_ids[idx])],
            "conf": round(float(confs[idx]), 4),
            "box": [round(float(v), 1) for v in (x1, y1, x2, y2)],
        })
    output.sort(key=lambda item: -item["conf"])
    return output


def letterbox_params(height: int, width: int, size: int) -> tuple[float, float, float]:
    """返回 letterbox 的缩放比与左右/上下填充量，与 letterbox() 保持一致。"""
    ratio = min(size / height, size / width)
    new_w, new_h = round(width * ratio), round(height * ratio)
    pad_x = (size - new_w) / 2
    pad_y = (size - new_h) / 2
    return ratio, pad_x, pad_y


def main() -> int:
    if not BEST.exists():
        print("找不到优化模型:", BEST)
        return 1

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("步骤 1/3  导出 ONNX")
    print("=" * 64)
    model = YOLO(str(BEST))
    if ONNX_PATH.exists():
        print("ONNX 已存在，跳过重复导出:", ONNX_PATH,
              f"({ONNX_PATH.stat().st_size / 1024 / 1024:.1f} MB)")
    else:
        exported = model.export(format="onnx", imgsz=IMGSZ, half=False, dynamic=False, simplify=True, opset=17)
        exported_path = Path(exported if isinstance(exported, str) else exported[0])
        if exported_path.resolve() != ONNX_PATH.resolve():
            ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
            if ONNX_PATH.exists():
                ONNX_PATH.unlink()
            exported_path.replace(ONNX_PATH)
        print("ONNX 已生成:", ONNX_PATH, f"({ONNX_PATH.stat().st_size / 1024 / 1024:.1f} MB)")

    print("\n" + "=" * 64)
    print("步骤 2/3  ONNX Runtime 加载与结构校验")
    print("=" * 64)
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    session = ort.InferenceSession(str(ONNX_PATH), providers=providers)
    provider = session.get_providers()[0]
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    print("可用执行后端:", provider)
    print("输入:", [(i.name, i.shape, i.type) for i in inputs])
    print("输出:", [(o.name, o.shape, o.type) for o in outputs])
    print("类别数:", len(model.names), "| 类别:", list(model.names.values()))

    print("\n" + "=" * 64)
    print("步骤 3/3  PyTorch vs ONNX 对比")
    print("=" * 64)
    images = gather_test_images(COMPARE_IMAGES)
    if not images:
        print("找不到测试图，跳过对比")
        return 1
    print(f"对比图片数: {len(images)}")

    input_name = inputs[0].name
    rows = []
    details = []
    max_conf_gap = 0.0
    max_box_gap = 0.0
    class_match = 0
    same_count_match = 0

    for image_path in images:
        image = imread_unicode(image_path)
        if image is None:
            print("跳过无法解码的图片:", image_path.name)
            continue

        # PyTorch 推理
        t0 = time.perf_counter()
        prediction = model.predict(image, imgsz=IMGSZ, conf=CONF, iou=IOU, device=0, verbose=False)[0]
        torch_ms = (time.perf_counter() - t0) * 1000
        torch_boxes = detect_boxes(prediction.boxes, model.names)

        # ONNX Runtime 推理（不经过 Ultralytics，避免触发依赖自动安装）
        height, width = image.shape[:2]
        ratio, pad_x, pad_y = letterbox_params(height, width, IMGSZ)
        t0 = time.perf_counter()
        raw = onnx_infer(session, input_name, image)
        onnx_ms = (time.perf_counter() - t0) * 1000
        onnx_boxes = decode_onnx_output(raw, model.names, ratio, pad_x, pad_y, CONF, IOU)

        torch_classes = [b["class"] for b in torch_boxes]
        onnx_classes = [b["class"] for b in onnx_boxes]
        same_classes = torch_classes == onnx_classes
        same_counts = len(torch_boxes) == len(onnx_boxes)
        if same_classes:
            class_match += 1
        if same_counts:
            same_count_match += 1

        conf_gap = 0.0
        box_gap = 0.0
        if same_counts and torch_boxes:
            conf_gap = max(abs(a["conf"] - b["conf"]) for a, b in zip(torch_boxes, onnx_boxes))
            box_gap = max(
                max(abs(a["box"][i] - b["box"][i]) for i in range(4))
                for a, b in zip(torch_boxes, onnx_boxes)
            )
            max_conf_gap = max(max_conf_gap, conf_gap)
            max_box_gap = max(max_box_gap, box_gap)

        rows.append({
            "image": image_path.name,
            "torch_boxes": len(torch_boxes),
            "onnx_boxes": len(onnx_boxes),
            "torch_classes": "|".join(torch_classes) or "(none)",
            "onnx_classes": "|".join(onnx_classes) or "(none)",
            "class_consistent": "是" if same_classes else "否",
            "max_conf_diff": round(conf_gap, 4),
            "max_box_diff": round(box_gap, 2),
            "torch_ms": round(torch_ms, 2),
            "onnx_ms": round(onnx_ms, 2),
        })
        details.append({
            "image": image_path.name,
            "torch": torch_boxes,
            "onnx": onnx_boxes,
        })

    torch_size_mb = BEST.stat().st_size / 1024 / 1024
    onnx_size_mb = ONNX_PATH.stat().st_size / 1024 / 1024
    mean_torch_ms = round(sum(r["torch_ms"] for r in rows) / len(rows), 2) if rows else 0

    # 公平耗时基准：两边都预热后重复取平均。
    # 直接拿逐张循环里的单次耗时对比是不严谨的——第一张图包含模型初始化、显存分配、
    # cuDNN 算法选择等一次性开销（实测冷启动 268 ms vs 稳态 4~5 ms，差 50 倍以上）。
    benchmark_image = imread_unicode(images[0])
    torch_avg_ms = None
    if benchmark_image is not None:
        # PyTorch 预热
        for _ in range(NMS_WARMUP):
            model.predict(benchmark_image, imgsz=IMGSZ, conf=CONF, iou=IOU, device=0, verbose=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(NMS_REPEAT):
            model.predict(benchmark_image, imgsz=IMGSZ, conf=CONF, iou=IOU, device=0, verbose=False)
        torch.cuda.synchronize()          # 必须同步，否则只计到「派发任务」的时间
        torch_avg_ms = round((time.perf_counter() - t0) * 1000 / NMS_REPEAT, 2)

    # ONNX 稳定耗时：预热后重复推理取平均（首张图受初始化影响）
    if benchmark_image is not None:
        for _ in range(NMS_WARMUP):
            onnx_infer(session, input_name, benchmark_image)
        t0 = time.perf_counter()
        for _ in range(NMS_REPEAT):
            onnx_infer(session, input_name, benchmark_image)
        onnx_avg_ms = round((time.perf_counter() - t0) * 1000 / NMS_REPEAT, 2)
    else:
        onnx_avg_ms = round(sum(r["onnx_ms"] for r in rows) / len(rows), 2) if rows else 0

    summary = [
        ("模型文件大小", f"{torch_size_mb:.1f} MB", f"{onnx_size_mb:.1f} MB"),
        ("单张推理耗时（公平基准：均预热后取平均）",
         f"{torch_avg_ms if torch_avg_ms is not None else '—'} ms（PyTorch CUDA）",
         f"{onnx_avg_ms} ms（{provider}）"),
        ("单张推理耗时（冷启动首张，含初始化，仅参考）",
         f"{mean_torch_ms} ms（PyTorch CUDA）", ""),
        ("检测类别一致性", f"{class_match}/{len(rows)} 张完全一致", ""),
        ("检测框数量一致", f"{same_count_match}/{len(rows)} 张", ""),
        ("最大置信度差", f"{max_conf_gap:.4f}", ""),
        ("最大框坐标差", f"{max_box_gap:.2f} px", ""),
        ("运行后端", "PyTorch CUDA", provider),
    ]

    csv_path = REPORT_DIR / "onnx_compare.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["对比项目", "PyTorch", "ONNX"])
        for item in summary:
            writer.writerow(item)
        writer.writerow([])
        writer.writerow(["逐图明细"])
        writer.writerow(["图片", "PyTorch框数", "ONNX框数", "PyTorch类别", "ONNX类别",
                         "类别一致", "最大置信度差", "最大框坐标差px", "PyTorch耗时ms", "ONNX耗时ms"])
        for row in rows:
            writer.writerow([
                row["image"], row["torch_boxes"], row["onnx_boxes"],
                row["torch_classes"], row["onnx_classes"], row["class_consistent"],
                row["max_conf_diff"], row["max_box_diff"], row["torch_ms"], row["onnx_ms"],
            ])

    json_path = REPORT_DIR / "onnx_compare.json"
    json_path.write_text(json.dumps({
        "onnx_path": str(ONNX_PATH),
        "imgsz": IMGSZ,
        "conf": CONF,
        "iou": IOU,
        "provider": provider,
        "torch_size_mb": round(torch_size_mb, 2),
        "onnx_size_mb": round(onnx_size_mb, 2),
        "torch_mean_ms": mean_torch_ms,
        "onnx_mean_ms": onnx_avg_ms,
        "class_consistent_images": class_match,
        "count_consistent_images": same_count_match,
        "total_images": len(rows),
        "max_conf_gap": round(max_conf_gap, 4),
        "max_box_gap_px": round(max_box_gap, 2),
        "details": details,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "-" * 64)
    for item in summary:
        print(f"{item[0]}: {item[1]}" + (f" | {item[2]}" if item[2] else ""))
    print("-" * 64)
    print("对比表:", csv_path)
    print("明细:", json_path)
    print("\nONNX 部署链路已打通。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
