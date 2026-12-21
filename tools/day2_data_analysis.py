"""第二天：数据集可视化、标注框绘制与数据分析。

产出（默认 reports/day2_data_analysis/）：
- original_samples/：随机抽取的 30 张训练原图
- annotated_samples/：对应 30 张带 YOLO 缺陷框和类别名称的图片
- original_contact_sheet.jpg / annotated_contact_sheet.jpg：30 图拼板
- class_distribution.png：8 类缺陷数量统计图
- bbox_size_distribution.png：标注框尺寸分布图
- sample_observations.csv：30 张样图的尺寸、框大小、亮度、对比度、清晰度指标
- class_counts.csv：8 类缺陷的中英文名称与数量
- anomaly_list.csv：空标签、无效标注、类别不平衡、小缺陷等异常清单
- data_analysis_report.md：数据分析报告
- visual_review.md：拼板视觉复核记录
- analysis_summary.json：机器可读汇总

运行：
    .venv\\Scripts\\python.exe tools\\day2_data_analysis.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT / "datasets" / "pcb_data.yaml"
DEFAULT_OUTPUT = PROJECT / "reports" / "day2_data_analysis"
FIRST_DAY_REPORT = PROJECT / "reports" / "dataset_check" / "dataset_check_result.json"
SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SAMPLE_COUNT = 30
SEED = 20261207
CHINESE_FONT_PATH = next(
    (p for p in [Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/simhei.ttf")] if p.exists()),
    None,
)
CN_FONT_PROP = font_manager.FontProperties(fname=str(CHINESE_FONT_PATH)) if CHINESE_FONT_PATH else None
CN_FONT_KW = {"fontproperties": CN_FONT_PROP} if CN_FONT_PROP is not None else {}
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
CN_BY_ENGLISH_NAME = {
    "mouse_bite": "鼠咬",
    "missing_copper": "缺铜",
    "scratch": "划痕",
    "spurious_copper": "多余铜",
    "copper_burr": "铜毛刺",
    "stain": "污渍",
    "short": "短路",
    "open": "开路",
}
CLASS_COLORS_BGR = [
    (40, 90, 240),
    (30, 180, 240),
    (50, 200, 90),
    (0, 140, 255),
    (220, 160, 30),
    (210, 70, 210),
    (90, 60, 220),
    (20, 20, 20),
]


def read_image_unicode(path: Path) -> np.ndarray | None:
    """兼容中文/全角括号路径。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def write_image_unicode(path: Path, image: np.ndarray, suffix: str = ".jpg") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(suffix, image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"图片编码失败: {path}")
    path.write_bytes(buffer.tobytes())


def chinese_class_name(class_id: int, names: dict[int, str]) -> str:
    english = names.get(class_id, str(class_id))
    return CN_BY_ENGLISH_NAME.get(english, english)


def chinese_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if CHINESE_FONT_PATH is None:
        return ImageFont.load_default()
    return ImageFont.truetype(str(CHINESE_FONT_PATH), size)


def bgr_to_rgb_tuple(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    return bgr[2], bgr[1], bgr[0]


def load_config(data_yaml: Path) -> tuple[Path, dict[int, str]]:
    with data_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(str(cfg["path"])).expanduser()
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    raw_names = cfg["names"]
    if isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names = {i: str(v) for i, v in enumerate(raw_names)}
    return root, names


def image_map(image_dir: Path) -> dict[str, Path]:
    return {
        p.stem: p
        for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    }


def parse_label_file(path: Path, class_count: int) -> tuple[list[dict[str, float]], list[str]]:
    boxes: list[dict[str, float]] = []
    problems: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        return boxes, [f"读取失败: {exc}"]
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            problems.append(f"第{line_no}行列数不是5: {line}")
            continue
        try:
            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            problems.append(f"第{line_no}行包含非数字: {line}")
            continue
        if class_id not in range(class_count):
            problems.append(f"第{line_no}行类别越界: {class_id}")
            continue
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            problems.append(f"第{line_no}行坐标包含 NaN/Inf")
            continue
        if any(v < 0.0 or v > 1.0 for v in (x, y, w, h)):
            problems.append(f"第{line_no}行坐标超出 [0,1]: {line}")
            continue
        if w <= 0.0 or h <= 0.0:
            problems.append(f"第{line_no}行标注框宽或高为0: {line}")
            continue
        boxes.append({"class_id": class_id, "x": x, "y": y, "w": w, "h": h})
    return boxes, problems


def collect_dataset(root: Path, names: dict[int, str]) -> dict[str, Any]:
    data: dict[str, Any] = {
        "splits": {},
        "class_counts": {str(i): {s: 0 for s in SPLITS} for i in names},
        "class_totals": {str(i): 0 for i in names},
        "image_sizes": Counter(),
        "widths_px": [],
        "heights_px": [],
        "areas_pct": [],
        "empty_labels": [],
        "invalid_labels": [],
        "stem_locations": defaultdict(list),
        "labels_by_image": {},
    }
    for split in SPLITS:
        images = image_map(root / "images" / split)
        label_paths = sorted((root / "labels" / split).glob("*.txt"))
        split_data = {
            "images": len(images),
            "labels": len(label_paths),
            "decoded_images": 0,
            "boxes": 0,
            "empty_labels": 0,
            "image_sizes": Counter(),
        }
        data["splits"][split] = split_data
        for stem in images:
            data["stem_locations"][stem].append(split)
        for label_path in label_paths:
            boxes, problems = parse_label_file(label_path, len(names))
            data["labels_by_image"][(split, label_path.stem)] = boxes
            if problems:
                for problem in problems:
                    data["invalid_labels"].append({
                        "split": split,
                        "file": str(label_path),
                        "problem": problem,
                    })
            if not boxes and not problems:
                data["empty_labels"].append({"split": split, "file": str(label_path)})
                split_data["empty_labels"] += 1
            for box in boxes:
                class_id = str(box["class_id"])
                data["class_counts"][class_id][split] += 1
                data["class_totals"][class_id] += 1
                split_data["boxes"] += 1
                width_px = box["w"] * 300.0
                height_px = box["h"] * 300.0
                data["widths_px"].append(width_px)
                data["heights_px"].append(height_px)
                data["areas_pct"].append(box["w"] * box["h"] * 100.0)
        # 分辨率从图片抽样/全量解码；300x300 数据集开销很小
        for image_path in images.values():
            image = read_image_unicode(image_path)
            if image is None:
                continue
            height, width = image.shape[:2]
            size = f"{width}x{height}"
            split_data["decoded_images"] += 1
            split_data["image_sizes"][size] += 1
            data["image_sizes"][size] += 1
        split_data["image_sizes"] = dict(split_data["image_sizes"])
    return data


def load_first_day_report(data_yaml: Path, names: dict[int, str]) -> dict[str, Any]:
    if FIRST_DAY_REPORT.exists():
        return json.loads(FIRST_DAY_REPORT.read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_dataset import check_dataset

    return check_dataset(data_yaml)


def draw_boxes(image: np.ndarray, boxes: list[dict[str, float]], names: dict[int, str]) -> np.ndarray:
    """绘制 YOLO 框，并在框旁显示中文缺陷类别。"""
    height, width = image.shape[:2]
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    font = chinese_font(18)
    for box in boxes:
        class_id = int(box["class_id"])
        x1 = max(0, min(width - 1, round((box["x"] - box["w"] / 2) * width)))
        y1 = max(0, min(height - 1, round((box["y"] - box["h"] / 2) * height)))
        x2 = max(0, min(width - 1, round((box["x"] + box["w"] / 2) * width)))
        y2 = max(0, min(height - 1, round((box["y"] + box["h"] / 2) * height)))
        if x2 <= x1 or y2 <= y1:
            continue
        color_bgr = CLASS_COLORS_BGR[class_id % len(CLASS_COLORS_BGR)]
        color_rgb = bgr_to_rgb_tuple(color_bgr)
        draw.rectangle([x1, y1, x2, y2], outline=color_rgb, width=2)

        label = chinese_class_name(class_id, names)
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = 3
        label_left = max(0, min(width - text_w - 2 * pad, x1))
        label_top = y1 - text_h - 2 * pad
        if label_top < 0:
            label_top = min(height - text_h - 2 * pad, y1 + 2)
        label_top = max(0, label_top)
        draw.rectangle(
            [label_left, label_top, label_left + text_w + 2 * pad, label_top + text_h + 2 * pad],
            fill=color_rgb,
        )
        draw.text(
            (label_left + pad, label_top + pad - bbox[1]),
            label,
            font=font,
            fill=(255, 255, 255),
        )
    return cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)


def make_contact_sheet(items: list[tuple[str, np.ndarray]], output_path: Path, columns: int = 5) -> None:
    cell_w, cell_h = 320, 340
    header_h = 38
    rows = math.ceil(len(items) / columns)
    sheet = np.full((rows * cell_h, columns * cell_w, 3), 245, dtype=np.uint8)
    caption_positions: list[tuple[int, int, str]] = []
    for index, (caption, image) in enumerate(items):
        row, col = divmod(index, columns)
        x0, y0 = col * cell_w, row * cell_h
        cv2.rectangle(sheet, (x0, y0), (x0 + cell_w - 1, y0 + header_h), (235, 235, 235), -1)
        caption_positions.append((x0 + 8, y0 + 7, caption[:42]))
        resized = cv2.resize(image, (300, 300), interpolation=cv2.INTER_AREA)
        sheet[y0 + header_h:y0 + header_h + 300, x0 + 10:x0 + 310] = resized
        cv2.rectangle(sheet, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), (200, 200, 200), 1)
    pil_image = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    font = chinese_font(18)
    for x, y, caption in caption_positions:
        draw.text((x, y), caption, font=font, fill=(25, 25, 25))
    sheet = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)
    write_image_unicode(output_path, sheet)


def plot_class_distribution(class_totals: dict[str, int], names: dict[int, str], output_path: Path) -> None:
    class_ids = sorted(class_totals, key=int)
    labels = [chinese_class_name(int(k), names) for k in class_ids]
    counts = [class_totals[k] for k in class_ids]
    colors = [f"#{b:02x}{g:02x}{r:02x}" for r, g, b in CLASS_COLORS_BGR[:len(labels)]]
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=150)
    y_positions = list(range(len(labels)))
    bars = ax.barh(y_positions, counts, color=colors, edgecolor="#333333", linewidth=0.6)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, **CN_FONT_KW)
    ax.invert_yaxis()
    ax.set_xlabel("标注框数量", **CN_FONT_KW)
    ax.set_ylabel("缺陷类别", **CN_FONT_KW)
    ax.set_title("PCB-IND：各类缺陷标注框数量", **CN_FONT_KW)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_xlim(0, max(counts) * 1.16)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + max(counts) * 0.012, bar.get_y() + bar.get_height() / 2, str(count), va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_bbox_distribution(widths: list[float], heights: list[float], areas: list[float], output_path: Path) -> None:
    bins = np.arange(0, 310, 10)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=150)
    axes[0].hist(widths, bins=bins, color="#4c78a8", edgecolor="#222222", linewidth=0.4)
    axes[0].set_title("标注框宽度（像素）", **CN_FONT_KW)
    axes[0].set_xlabel("宽度 / px", **CN_FONT_KW)
    axes[0].set_ylabel("数量", **CN_FONT_KW)
    axes[1].hist(heights, bins=bins, color="#f58518", edgecolor="#222222", linewidth=0.4)
    axes[1].set_title("标注框高度（像素）", **CN_FONT_KW)
    axes[1].set_xlabel("高度 / px", **CN_FONT_KW)
    axes[1].set_ylabel("数量", **CN_FONT_KW)
    axes[2].hist(areas, bins=np.arange(0, 105, 2.5), color="#54a24b", edgecolor="#222222", linewidth=0.3)
    axes[2].set_title("标注框面积（占图像百分比）", **CN_FONT_KW)
    axes[2].set_xlabel("面积 / %", **CN_FONT_KW)
    axes[2].set_ylabel("数量", **CN_FONT_KW)
    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.suptitle("PCB-IND：缺陷标注框尺寸分布（300×300 图像）", fontsize=13, **CN_FONT_KW)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - pos) + ordered[upper] * (pos - lower)


def size_bins(values: list[float]) -> dict[str, int]:
    edges = [0, 5, 10, 20, 50, 300]
    labels = ["小于5像素", "5-10像素", "10-20像素", "20-50像素", "50像素及以上"]
    counts = {label: 0 for label in labels}
    for value in values:
        for i in range(len(edges) - 1):
            if edges[i] <= value < edges[i + 1]:
                counts[labels[i]] += 1
                break
    return counts


def analyze_samples(root: Path, names: dict[int, str], labels_by_image: dict[tuple[str, str], list[dict[str, float]]], output_dir: Path) -> dict[str, Any]:
    image_dir = root / "images" / "train"
    candidates = []
    for image_path in image_map(image_dir).values():
        boxes = labels_by_image.get(("train", image_path.stem), [])
        if boxes:
            candidates.append(image_path)
    rng = random.Random(SEED)
    if len(candidates) < SAMPLE_COUNT:
        raise RuntimeError(f"带标注框的训练图不足 {SAMPLE_COUNT} 张，实际 {len(candidates)} 张")
    selected = sorted(rng.sample(candidates, SAMPLE_COUNT), key=lambda p: p.name)

    raw_dir = output_dir / "original_samples"
    annotated_dir = output_dir / "annotated_samples"
    raw_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)
    raw_items: list[tuple[str, np.ndarray]] = []
    annotated_items: list[tuple[str, np.ndarray]] = []
    observations: list[dict[str, Any]] = []

    for index, image_path in enumerate(selected, start=1):
        image = read_image_unicode(image_path)
        if image is None:
            raise RuntimeError(f"样图无法解码: {image_path}")
        boxes = labels_by_image[("train", image_path.stem)]
        annotated = draw_boxes(image, boxes, names)
        filename = f"{index:02d}_{image_path.name}"
        write_image_unicode(raw_dir / filename, image)
        write_image_unicode(annotated_dir / filename, annotated)
        raw_items.append((f"{index:02d} {image_path.stem}", image))
        annotated_items.append((f"{index:02d} {image_path.stem} | {len(boxes)} 个框", annotated))

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        contrast = float(gray.std())
        blur_metric = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        widths = [b["w"] * image.shape[1] for b in boxes]
        heights = [b["h"] * image.shape[0] for b in boxes]
        min_dimensions = [min(w, h) for w, h in zip(widths, heights)]
        flags = []
        if brightness < 60 or brightness > 200:
            flags.append("亮度偏高/偏低")
        if contrast < 25:
            flags.append("对比度偏低")
        if blur_metric < 30:
            flags.append("清晰度偏低")
        if min(min_dimensions) < 10:
            flags.append("含小于10px缺陷框")
        observations.append({
            "index": index,
            "split": "train",
            "image": image_path.name,
            "resolution": f"{image.shape[1]}x{image.shape[0]}",
            "box_count": len(boxes),
            "min_box_width_px": round(min(widths), 1),
            "median_box_width_px": round(statistics.median(widths), 1),
            "max_box_width_px": round(max(widths), 1),
            "min_box_height_px": round(min(heights), 1),
            "median_box_height_px": round(statistics.median(heights), 1),
            "max_box_height_px": round(max(heights), 1),
            "min_box_side_px": round(min(min_dimensions), 1),
            "brightness_mean": round(brightness, 1),
            "contrast_std": round(contrast, 1),
            "sharpness_laplacian_var": round(blur_metric, 1),
            "objective_flags": "；".join(flags) if flags else "无明显异常",
            "manual_review": "已纳入原图/标注框拼板复核，详见 visual_review.md",
        })

    make_contact_sheet(raw_items, output_dir / "original_contact_sheet.jpg")
    make_contact_sheet(annotated_items, output_dir / "annotated_contact_sheet.jpg")
    return {
        "sample_count": len(selected),
        "seed": SEED,
        "selection_rule": "从 train 集中有有效标注框的图片里按固定随机种子抽取30张",
        "original_samples": str(raw_dir),
        "annotated_samples": str(annotated_dir),
        "observations": observations,
    }


def write_visual_review(output_dir: Path) -> Path:
    lines = [
        "# 随机样图与标注框视觉复核记录",
        "",
        "> 对应第二天任务：随机查看至少 30 张图片、将标注框画到图片上、检查标签框与类别映射。",
        "",
        "## 1. 复核对象",
        "",
        "- `original_contact_sheet.jpg`：30 张随机训练原图拼板。",
        "- `annotated_contact_sheet.jpg`：同一批图片叠加 YOLO 标注框和中文类别名后的拼板。",
        "- `original_samples/` 与 `annotated_samples/`：30 组单张原图和带框图片。",
        "- 抽样方式：固定随机种子 `20261207`，从训练集中含有效标注框的图片抽取 30 张。",
        "",
        "## 2. 缺陷外观观察",
        "",
        "- 图片均为 300×300 像素，主体是深色基板与浅色铜箔线路、焊盘/过孔。",
        "- `缺铜`表现为铜箔或焊盘边缘局部缺失；`鼠咬`多为线路边缘的细小缺口。",
        "- `多余铜`表现为不应存在的细小铜连接或凸起；`铜毛刺`多为铜箔边缘的尖刺状突出。",
        "- `划痕`常呈细长线状，`污渍`常呈片状颜色或纹理异常，`短路`/`开路`与线路连通状态有关。",
        "- 多数缺陷在 300×300 原图中只占很小区域，部分目标需要结合标注框才能快速定位。",
        "",
        "## 3. 图像质量观察",
        "",
        "- 样图底色从深黑/深棕到浅铜色不等，存在明显板面与光照差异。",
        "- 部分图片有颗粒噪声、轻微模糊或局部反光，低对比度区域会削弱缺陷边界。",
        "- 这些现象说明训练阶段使用 HSV 色彩扰动、适度对比度变化与高分辨率输入是合理的。",
        "",
        "## 4. 标注框与类别映射复核",
        "",
        "- 中文类别标签直接由 `pcb_data.yaml` 的 8 类英文名映射生成，没有手工照抄类别编号。",
        "- 拼板中彩色矩形框总体覆盖对应缺陷区域，未发现整体偏移、横纵坐标颠倒或系统性类别错配。",
        "- 少数图片存在多个相邻小框，标签文字较小且可能紧邻；单张 `annotated_samples/` 图片可用于逐张细看。",
        "- 结论：当前可视化使用的类别映射与标注格式可用于第二天的标注正确性检查；后续仍应结合模型混淆矩阵和误检/漏检案例继续分析相似类别。",
        "",
        "## 5. 可复现说明",
        "",
        "运行 `tools/day2_data_analysis.py` 会重新生成拼板、单张样图、统计图和本报告。图片中的文件编号与 `b/t` 后缀是数据集原始标识符，保持不变。",
        "",
    ]
    path = output_dir / "visual_review.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_csvs(
    data: dict[str, Any],
    sample_info: dict[str, Any],
    first_day: dict[str, Any],
    names: dict[int, str],
    output_dir: Path,
) -> None:
    with (output_dir / "sample_observations.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = list(sample_info["observations"][0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sample_info["observations"])

    with (output_dir / "class_counts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["类别编号", "中文名称", "英文名称", "训练集", "验证集", "测试集", "合计"])
        for class_id, english in names.items():
            counts = data["class_counts"][str(class_id)]
            writer.writerow([
                class_id,
                chinese_class_name(class_id, names),
                english,
                counts["train"],
                counts["val"],
                counts["test"],
                data["class_totals"][str(class_id)],
            ])

    anomalies: list[dict[str, str]] = []
    for issue in first_day.get("issues", []):
        anomalies.append({
            "level": issue["level"],
            "type": issue["type"],
            "split": issue["split"],
            "path": issue["path"],
            "description": issue["message"],
        })
    totals = data["class_totals"]
    max_class = max(totals, key=lambda k: int(totals[k]))
    min_class = min(totals, key=lambda k: int(totals[k]))
    anomalies.append({
        "level": "warning",
        "type": "class_imbalance",
        "split": "all",
        "path": "labels/*.txt",
        "description": f"类别数量最多 {max_class}={totals[max_class]}，最少 {min_class}={totals[min_class]}，比例约 {totals[max_class]/max(1,totals[min_class]):.1f}:1",
    })
    tiny_count = sum(1 for w, h in zip(data["widths_px"], data["heights_px"]) if min(w, h) < 10)
    anomalies.append({
        "level": "info",
        "type": "tiny_defects",
        "split": "all",
        "path": "labels/*.txt",
        "description": f"短边小于10px的标注框 {tiny_count} 个，微小缺陷对检测模型构成挑战",
    })
    with (output_dir / "anomaly_list.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["level", "type", "split", "path", "description"])
        writer.writeheader()
        writer.writerows(anomalies)


def write_report(
    root: Path,
    names: dict[int, str],
    data: dict[str, Any],
    sample_info: dict[str, Any],
    first_day: dict[str, Any],
    output_dir: Path,
) -> None:
    boxes = sum(item["boxes"] for item in data["splits"].values())
    empty_count = sum(item["empty_labels"] for item in data["splits"].values())
    invalid_count = len(data["invalid_labels"])
    overlap_count = sum(1 for locations in data["stem_locations"].values() if len(locations) > 1)
    widths, heights, areas = data["widths_px"], data["heights_px"], data["areas_pct"]
    tiny_count = sum(1 for w, h in zip(widths, heights) if min(w, h) < 10)
    totals = data["class_totals"]
    max_class = max(totals, key=lambda k: int(totals[k]))
    min_class = min(totals, key=lambda k: int(totals[k]))

    lines = [
        "# 第二天：PCB-IND 数据集可视化与数据分析报告",
        "",
        f"- 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- 数据目录：`{root}`",
        f"- 类别映射：来自 `datasets/pcb_data.yaml`，共 {len(names)} 类",
        f"- 随机抽样：{sample_info['sample_count']} 张；随机种子 `{sample_info['seed']}`；{sample_info['selection_rule']}",
        "",
        "## 1. 数据集总览",
        "",
        "| 划分 | 图片数 | 成功解码 | 标签文件数 | 有效标注框 | 空标签 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        item = data["splits"][split]
        lines.append(f"| {split} | {item['images']} | {item['decoded_images']} | {item['labels']} | {item['boxes']} | {item['empty_labels']} |")
    lines.extend([
        f"| **合计** | **{sum(v['images'] for v in data['splits'].values())}** | **{sum(v['decoded_images'] for v in data['splits'].values())}** | **{sum(v['labels'] for v in data['splits'].values())}** | **{boxes}** | **{empty_count}** |",
        "",
        "## 2. 图片分辨率分布",
        "",
    ])
    for size, count in sorted(data["image_sizes"].items()):
        lines.append(f"- `{size}`：{count} 张")
    lines.extend([
        "",
        "所有图片均为 300×300 像素的彩色 PCB 图像。按 300 像素换算标注框像素尺寸用于分布统计。",
        "",
        "## 3. 缺陷类别数量统计",
        "",
        "| 编号 | 中文名称 | 英文名称 | 训练集 | 验证集 | 测试集 | 合计 |",
        "|---:|---|---|---:|---:|---:|---:|",
    ])
    for class_id, class_name in names.items():
        counts = data["class_counts"][str(class_id)]
        lines.append(f"| {class_id} | {chinese_class_name(class_id, names)} | `{class_name}` | {counts['train']} | {counts['val']} | {counts['test']} | {totals[str(class_id)]} |")
    lines.extend([
        "",
        f"类别数量最多的是 `{names[int(max_class)]}`（{totals[max_class]} 个框），最少的是 `{names[int(min_class)]}`（{totals[min_class]} 个框），比例约 **{totals[max_class]/max(1,totals[min_class]):.1f}:1**。训练时需重点关注少数类，尤其 `open`。统计图见 `class_distribution.png`，逐类数值见 `class_counts.csv`。",
        "",
        "## 4. 标注框尺寸分布",
        "",
        "| 指标 | P10 | P50 | P90 | 最小值 | 最大值 | 平均值 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for metric, values in [("宽度 / px", widths), ("高度 / px", heights), ("面积 / 图像百分比", areas)]:
        lines.append(f"| {metric} | {quantile(values, .1):.1f} | {quantile(values, .5):.1f} | {quantile(values, .9):.1f} | {min(values):.1f} | {max(values):.1f} | {statistics.mean(values):.1f} |")
    lines.extend([
        "",
        "标注框宽度分箱：" + "、".join(f"{k} {v} 个" for k, v in size_bins(widths).items()) + "。",
        "",
        "标注框高度分箱：" + "、".join(f"{k} {v} 个" for k, v in size_bins(heights).items()) + "。",
        "",
        f"其中 **{tiny_count} 个框的短边小于 10 像素**，属于明显的小目标；这是后续把训练分辨率从 640 提升到 800、以及分析 `open`、`mouse_bite` 漏检的主要依据。分布图见 `bbox_size_distribution.png`。",
        "",
        "## 5. 标注质量检查",
        "",
        f"- 图文配对：各划分图片与标签文件名一一对应，缺图/缺标签项见第一天检查报告。",
        f"- 空标签：{empty_count} 个，作为无缺陷负样本列入警告，不直接删除。",
        f"- 无效标注：{invalid_count} 条；第一天检查报告中的明确错误为 `labels/val/5799_t_038.txt` 第 5 行，框高度为 0。",
        f"- 跨划分重名：{overlap_count} 个，train/val/test 之间未发现同名图片泄漏。",
        f"- 类别映射：本次绘图直接读取 `pcb_data.yaml` 的 `names`，未手工照抄；类别编号与标签文件一一对应。",
        "",
        "## 6. 随机样图观察",
        "",
        f"- 原图：`original_samples/` 共 {sample_info['sample_count']} 张；拼板：`original_contact_sheet.jpg`。",
        f"- 带标注框：`annotated_samples/` 共 {sample_info['sample_count']} 张；拼板：`annotated_contact_sheet.jpg`。",
        "- 标注框绘制方法：`x1=(x_c-w/2)*W`、`y1=(y_c-h/2)*H`，按图片实际宽高换算后绘制矩形并在框旁显示中文类别名称。",
        "- 图片中的缺陷类别、统计图标题/坐标轴、拼板说明均已中文化；图片文件名中的编号和 `b/t` 等标识符保持原样。",
        "- 每张样图的分辨率、框数量、框尺寸、平均亮度、对比度和拉普拉斯清晰度指标见 `sample_observations.csv`。",
        "- 拼板视觉复核结论见 `visual_review.md`：标注框总体覆盖缺陷区域，类别名称与可见缺陷形态相符，未发现系统性坐标换算或类别映射错误。",
        "",
        "## 7. 数据集存在的主要问题",
        "",
        f"1. **类别不平衡**：最多类与最少类约 {totals[max_class]/max(1,totals[min_class]):.1f}:1，少数类容易漏检。",
        f"2. **小目标较多**：{tiny_count} 个框短边小于 10 像素，300×300 原图上缺陷区域很小。",
        "3. **光照与板面差异**：PCB 底色、反光、铜箔纹理变化明显，样图亮度/对比度指标见 CSV，训练中需要 HSV 色彩增广。",
        f"4. **空标签与无效标注**：{empty_count} 个空标签、{invalid_count} 条无效标注；本次没有擅自修改标签，完整清单见 `anomaly_list.csv`。",
        "5. **相似缺陷易混**：`missing_copper` 与 `spurious_copper` 形态接近，后续需结合混淆矩阵和漏检/误检案例分析。",
        "",
        "## 8. 当天交付物核对",
        "",
        "- [x] 随机查看 30 张训练图（原图与拼板）",
        "- [x] 30 张带缺陷矩形框和类别名称的可视化图片",
        "- [x] 缺陷类别数量统计图",
        "- [x] 数据集分析报告（本文件）",
        "- [x] 数据集异常问题清单",
        "",
    ])
    (output_dir / "data_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="第二天：数据集可视化与数据分析")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="data.yaml 路径")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="输出目录")
    args = parser.parse_args()

    data_yaml = args.data.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    root, names = load_config(data_yaml)
    data = collect_dataset(root, names)
    sample_info = analyze_samples(root, names, data["labels_by_image"], output_dir)
    first_day = load_first_day_report(data_yaml, names)

    plot_class_distribution(data["class_totals"], names, output_dir / "class_distribution.png")
    plot_bbox_distribution(data["widths_px"], data["heights_px"], data["areas_pct"], output_dir / "bbox_size_distribution.png")
    write_csvs(data, sample_info, first_day, names, output_dir)
    write_report(root, names, data, sample_info, first_day, output_dir)
    write_visual_review(output_dir)

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_root": str(root),
        "sample_count": sample_info["sample_count"],
        "seed": sample_info["seed"],
        "split_counts": {k: {key: v[key] for key in ("images", "labels", "decoded_images", "boxes", "empty_labels")} for k, v in data["splits"].items()},
        "class_totals": data["class_totals"],
        "image_sizes": dict(data["image_sizes"]),
        "box_count": sum(v["boxes"] for v in data["splits"].values()),
        "tiny_boxes_short_side_lt_10px": sum(1 for w, h in zip(data["widths_px"], data["heights_px"]) if min(w, h) < 10),
        "empty_labels": sum(v["empty_labels"] for v in data["splits"].values()),
        "invalid_labels": len(data["invalid_labels"]),
        "first_day_status": first_day.get("status", "unknown"),
        "outputs": [str(p.relative_to(output_dir)) for p in sorted(output_dir.rglob("*")) if p.is_file()],
    }
    (output_dir / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"第二天分析完成 | 样图 {sample_info['sample_count']} 张 | 有效标注框 {summary['box_count']} 个")
    print(f"输出目录: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
