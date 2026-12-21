"""PCB智检 —— PyTorch 单图检测程序

对应第二阶段文档「第四天：模型测试与效果分析」要求：
    读取一张 PCB 图片 → 加载训练好的模型 → 检测 → 绘制缺陷框 →
    显示缺陷类别 → 显示置信度 → 保存检测结果

用法：
    # 检测单张图（默认用优化模型，输出到 detection/output/）
    python detection/predict_image.py --image D:\\path\\to\\pcb.jpg

    # 指定模型、置信度、输出目录
    python detection/predict_image.py --image pcb.jpg --weights runs/baseline_yolov8n/weights/best.pt \\
        --conf 0.25 --out detection/output

    # 批量检测一个目录
    python detection/predict_image.py --image datasets/PCB-IND/YOLO/images/test --limit 20

说明：
  1. 中文类别名通过 Pillow 绘制，cv2.putText 不支持中文（会显示成问号或方框）。
  2. 中文/全角路径必须用 imdecode 读取，cv2.imread 会静默返回 None。
  3. 输出两类结果：带框的可视化图（jpg）+ 结构化检测明细（json/csv），
     后者便于后续做质量统计与报告引用。
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parent.parent

# 类别英文名 -> 中文名（与数据集 data.yaml 的顺序无关，按名字映射更安全）
CN_NAMES = {
    "mouse_bite": "鼠咬",
    "missing_copper": "缺铜",
    "scratch": "划痕",
    "spurious_copper": "多余铜",
    "copper_burr": "铜毛刺",
    "stain": "污渍",
    "short": "短路",
    "open": "开路",
}

# 每个类别一个固定颜色（BGR），保证同一缺陷在任何图里颜色一致。
# 这一套是「画框用」，颜色偏亮：框要压在电路板照片上，
# 而电路板多为深绿/深褐，亮色才有足够反差，深色框会糊进背景里。
# 界面文字用的压暗版本见 predict_onnx.py 的 CLASS_COLORS_TEXT（运行时实际加载后者）。
CLASS_COLORS = {
    "mouse_bite": (60, 76, 231),
    "missing_copper": (219, 152, 52),
    "scratch": (52, 172, 52),
    "spurious_copper": (196, 88, 150),
    "copper_burr": (33, 162, 255),
    "stain": (150, 150, 150),
    "short": (60, 60, 220),
    "open": (200, 120, 0),
}
DEFAULT_COLOR = (0, 200, 200)

# 中文字体：优先微软雅黑，退回黑体
_FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
]


def chinese_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    return ImageFont.load_default()


def imread_unicode(path: Path) -> np.ndarray | None:
    """中文路径安全读取：cv2.imread 在非 ASCII 路径下静默返回 None。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    """中文路径安全写入。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix if path.suffix else ".jpg"
    ok, buffer = cv2.imencode(suffix, image)
    if not ok:
        return False
    buffer.tofile(str(path))
    return True


def cn_name(english: str) -> str:
    return CN_NAMES.get(english, english)


def draw_detections(image: np.ndarray, detections: list[dict], line_width: int = 2) -> np.ndarray:
    """把检测框与类别+置信度画到图上，类别用中文。

    使用 Pillow 绘制文字以获得中文字形，矩形框也一起用 Pillow 画，
    避免 OpenCV 与 Pillow 两套坐标/颜色来回转换。
    """
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    font = chinese_font(18)

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        color_bgr = CLASS_COLORS.get(det["class"], DEFAULT_COLOR)
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])

        draw.rectangle([x1, y1, x2, y2], outline=color_rgb, width=line_width)

        label = f"{det['class_cn']} {det['conf']:.2f}"
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = 3

        # 标签放在框上方；贴顶时改放框内顶部
        label_top = y1 - text_h - pad * 2
        if label_top < 0:
            label_top = y1
        label_left = max(0, min(x1, pil_image.width - text_w - pad * 2))

        draw.rectangle(
            [label_left, label_top, label_left + text_w + pad * 2, label_top + text_h + pad * 2],
            fill=color_rgb,
        )
        draw.text(
            (label_left + pad, label_top + pad - bbox[1]),
            label,
            font=font,
            fill=(255, 255, 255),
        )

    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def collect_images(target: Path, limit: int | None) -> list[Path]:
    """支持单张图或整个目录。"""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(p for p in target.iterdir() if p.suffix.lower() in exts)
        return files[:limit] if limit else files
    return []


def detect_one(model, image: np.ndarray, conf: float, iou: float, imgsz: int, device) -> tuple[list[dict], float]:
    """对单张 BGR 图像推理一次，返回检测明细与耗时（毫秒）。"""
    t0 = time.perf_counter()
    result = model.predict(image, conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    names = model.names
    detections: list[dict] = []
    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            english = names[cls_id]
            x1, y1, x2, y2 = (round(float(v), 1) for v in box.xyxy[0].tolist())
            detections.append({
                "class": english,
                "class_cn": cn_name(english),
                "class_id": cls_id,
                "conf": round(float(box.conf[0]), 4),
                "box": [x1, y1, x2, y2],
                "width": round(x2 - x1, 1),
                "height": round(y2 - y1, 1),
            })
    detections.sort(key=lambda d: -d["conf"])
    return detections, elapsed_ms


def main() -> int:
    parser = argparse.ArgumentParser(description="PCB智检 - PyTorch 单图检测")
    parser.add_argument("--image", required=True, help="图片路径或图片目录")
    parser.add_argument(
        "--weights",
        default=str(PROJECT / "runs" / "optimized_yolov8n" / "weights" / "best.pt"),
        help="模型权重路径，默认用优化模型",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS 的 IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=0, help="推理尺寸，0 表示按模型训练尺寸自动选择")
    parser.add_argument("--device", default="0", help="推理设备，0 为显卡，cpu 为处理器")
    parser.add_argument("--out", default=str(PROJECT / "detection" / "output"), help="结果输出目录")
    parser.add_argument("--limit", type=int, default=None, help="目录模式下最多处理多少张")
    parser.add_argument("--quiet", action="store_true", help="只输出汇总，不逐图打印")
    args = parser.parse_args()

    from ultralytics import YOLO

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"找不到模型权重: {weights_path}")
        return 1

    image_paths = collect_images(Path(args.image), args.limit)
    if not image_paths:
        print(f"没有找到可处理的图片: {args.image}")
        return 1

    # 推理尺寸：优化模型按 800 训练，基线按 640，自动取模型自身的训练尺寸
    imgsz = args.imgsz
    model = YOLO(str(weights_path))
    if imgsz <= 0:
        train_imgsz = getattr(model.model, "args", {}).get("imgsz", 640) if hasattr(model.model, "args") else 640
        imgsz = int(train_imgsz) if train_imgsz else 640
        # checkpoint 里的 imgsz 可能是列表
        if isinstance(train_imgsz, (list, tuple)):
            imgsz = int(train_imgsz[0])

    print("=" * 66)
    print("PCB智检 - PyTorch 单图检测")
    print("=" * 66)
    print(f"模型      : {weights_path}")
    print(f"推理尺寸  : {imgsz}")
    print(f"置信度阈值: {args.conf}   NMS IoU: {args.iou}")
    print(f"设备      : {args.device}")
    print(f"待检测    : {len(image_paths)} 张")
    print("-" * 66)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []
    total_detections = 0
    succeeded = 0

    for index, image_path in enumerate(image_paths, 1):
        image = imread_unicode(image_path)
        if image is None:
            print(f"[{index}/{len(image_paths)}] 跳过（无法解码）: {image_path.name}")
            continue

        detections, elapsed_ms = detect_one(model, image, args.conf, args.iou, imgsz, args.device)
        succeeded += 1
        total_detections += len(detections)

        rendered = draw_detections(image, detections)
        save_path = out_dir / f"{image_path.stem}_detected.jpg"
        imwrite_unicode(save_path, rendered)

        if not args.quiet:
            height, width = image.shape[:2]
            print(f"[{index}/{len(image_paths)}] {image_path.name}  {width}x{height}  "
                  f"检出 {len(detections)} 个  {elapsed_ms:.1f} ms")
            for det in detections:
                print(f"        └─ {det['class_cn']}({det['class']})  "
                      f"置信度 {det['conf']:.3f}  位置 [{det['box'][0]:.0f},{det['box'][1]:.0f},"
                      f"{det['box'][2]:.0f},{det['box'][3]:.0f}]  "
                      f"尺寸 {det['width']:.0f}x{det['height']:.0f}")

        all_records.append({
            "image": image_path.name,
            "image_path": str(image_path),
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "count": len(detections),
            "elapsed_ms": round(elapsed_ms, 2),
            "detections": detections,
        })

    if not all_records:
        print("没有任何图片成功处理。")
        return 1

    # 结构化输出：json 供程序读，csv 供人工核对
    json_path = out_dir / "detections.json"
    json_path.write_text(json.dumps({
        "weights": str(weights_path),
        "imgsz": imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "device": args.device,
        "total_images": succeeded,
        "total_detections": total_detections,
        "records": all_records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "detections.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["图片", "序号", "类别", "类别中文", "置信度", "x1", "y1", "x2", "y2", "宽", "高"])
        for record in all_records:
            if not record["detections"]:
                writer.writerow([record["image"], 0, "(无检出)", "", "", "", "", "", "", "", ""])
                continue
            for order, det in enumerate(record["detections"], 1):
                writer.writerow([
                    record["image"], order, det["class"], det["class_cn"], det["conf"],
                    det["box"][0], det["box"][1], det["box"][2], det["box"][3],
                    det["width"], det["height"],
                ])

    print("-" * 66)
    print(f"处理完成: {succeeded} 张，共检出 {total_detections} 个缺陷目标")
    print(f"可视化结果: {out_dir}")
    print(f"结构化明细: {json_path}")
    print(f"             {csv_path}")

    # 类别分布小结，便于快速判断检测是否合理
    if total_detections:
        counter: dict[str, int] = {}
        for record in all_records:
            for det in record["detections"]:
                counter[det["class_cn"]] = counter.get(det["class_cn"], 0) + 1
        print("\n检出类别分布:")
        for name, count in sorted(counter.items(), key=lambda kv: -kv[1]):
            print(f"  {name}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
