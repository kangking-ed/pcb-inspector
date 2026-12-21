"""PCB-IND YOLO 数据集完整性检查。

检查内容：
1. train/val/test 图片数量；
2. 每个类别、每个划分的标注框数量；
3. 图片与标签是否一一配对；
4. 空标签文件（无缺陷负样本）；
5. 标签列数、类别编号、YOLO 归一化坐标是否合法；
6. 图片是否可解码、分辨率分布；
7. 不同划分之间是否存在同名图片（数据泄漏风险）。

运行示例：
    .venv\\Scripts\\python.exe tools\\check_dataset.py

默认读取 datasets/pcb_data.yaml，报告写入 reports/dataset_check/。
存在 error 时退出码为 1；仅存在 warning 时退出码为 0。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT / "datasets" / "pcb_data.yaml"
DEFAULT_OUTPUT = PROJECT / "reports" / "dataset_check"
SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_image_unicode(path: Path) -> np.ndarray | None:
    """读取含中文/全角括号的 Windows 路径，避免 cv2.imread 静默失败。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def load_config(data_yaml: Path) -> tuple[Path, dict[int, str]]:
    with data_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件内容不是 YAML 映射: {data_yaml}")

    root = Path(str(cfg.get("path", ""))).expanduser()
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"数据集根目录不存在: {root}")

    raw_names = cfg.get("names")
    if isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    elif isinstance(raw_names, list):
        names = {i: str(v) for i, v in enumerate(raw_names)}
    else:
        raise ValueError("data.yaml 缺少 names，或 names 格式不正确")
    if sorted(names) != list(range(len(names))):
        raise ValueError(f"类别编号必须从 0 连续编号: {sorted(names)}")
    return root, names


def format_counter(counter: Counter) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(counter.items(), key=lambda item: str(item[0]))}


def check_dataset(data_yaml: Path) -> dict[str, Any]:
    root, names = load_config(data_yaml)
    report: dict[str, Any] = {
        "check_time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_yaml": str(data_yaml.resolve()),
        "dataset_root": str(root),
        "class_names": names,
        "splits": {},
        "class_counts": {str(i): {s: 0 for s in SPLITS} for i in names},
        "class_totals": {str(i): 0 for i in names},
        "issues": [],
        "totals": {},
    }

    issues: list[dict[str, str]] = report["issues"]
    stem_locations: dict[str, list[str]] = defaultdict(list)
    totals = Counter()

    def add_issue(level: str, split: str, kind: str, path: Path | str, message: str) -> None:
        issues.append({
            "level": level,
            "split": split,
            "type": kind,
            "path": str(path),
            "message": message,
        })
        totals[f"{level}_count"] += 1

    for split in SPLITS:
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        split_report: dict[str, Any] = {
            "image_dir": str(image_dir),
            "label_dir": str(label_dir),
            "images": 0,
            "labels": 0,
            "decoded_images": 0,
            "boxes": 0,
            "empty_labels": 0,
            "image_sizes": Counter(),
            "class_counts": Counter(),
        }
        report["splits"][split] = split_report

        if not image_dir.is_dir():
            add_issue("error", split, "missing_directory", image_dir, "图片目录不存在")
            continue
        if not label_dir.is_dir():
            add_issue("error", split, "missing_directory", label_dir, "标签目录不存在")
            continue

        images = {p.stem: p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
        labels = {p.stem: p for p in label_dir.glob("*.txt") if p.is_file()}
        split_report["images"] = len(images)
        split_report["labels"] = len(labels)
        totals["images"] += len(images)
        totals["labels"] += len(labels)

        for stem in sorted(set(images) | set(labels)):
            stem_locations[stem].append(split)

        for stem in sorted(set(images) - set(labels)):
            add_issue("error", split, "missing_label", images[stem], "图片缺少同名 .txt 标签文件")
        for stem in sorted(set(labels) - set(images)):
            add_issue("error", split, "missing_image", labels[stem], "标签文件缺少同名图片")

        for stem, image_path in sorted(images.items()):
            image = read_image_unicode(image_path)
            if image is None:
                add_issue("error", split, "unreadable_image", image_path, "图片无法解码")
                continue
            height, width = image.shape[:2]
            split_report["decoded_images"] += 1
            split_report["image_sizes"][f"{width}x{height}"] += 1
            totals["decoded_images"] += 1

        for stem, label_path in sorted(labels.items()):
            try:
                lines = label_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as exc:
                add_issue("error", split, "unreadable_label", label_path, f"标签无法读取: {exc}")
                continue
            rows = [(line_no, line) for line_no, line in enumerate(lines, start=1) if line.strip()]
            if not rows:
                split_report["empty_labels"] += 1
                totals["empty_labels"] += 1
                add_issue("warning", split, "empty_label", label_path, "空标签文件；如为无缺陷负样本则属正常")

            for line_no, line in rows:
                parts = line.split()
                location = f"{label_path}:{line_no}"
                if len(parts) != 5:
                    add_issue("error", split, "invalid_columns", location, f"标签应为 5 列，实际 {len(parts)} 列: {line}")
                    continue
                try:
                    class_id = int(parts[0])
                    values = [float(v) for v in parts[1:]]
                except ValueError:
                    add_issue("error", split, "invalid_number", location, f"类别或坐标不是有效数字: {line}")
                    continue
                if class_id not in names:
                    add_issue("error", split, "invalid_class", location, f"类别编号 {class_id} 越界，合法范围为 0-{len(names)-1}")
                    continue
                if not all(math.isfinite(v) for v in values):
                    add_issue("error", split, "invalid_coordinate", location, f"坐标包含 NaN/Inf: {line}")
                    continue
                if any(v < 0.0 or v > 1.0 for v in values):
                    add_issue("error", split, "invalid_coordinate", location, f"坐标超出 [0,1]: {line}")
                    continue
                if values[2] <= 0.0 or values[3] <= 0.0:
                    add_issue("error", split, "invalid_box", location, f"标注框宽度或高度必须大于 0: {line}")
                    continue

                split_report["boxes"] += 1
                split_report["class_counts"][class_id] += 1
                report["class_counts"][str(class_id)][split] += 1
                report["class_totals"][str(class_id)] += 1
                totals["boxes"] += 1

    for stem, splits in sorted(stem_locations.items()):
        if len(splits) > 1:
            add_issue("error", "multiple", "split_overlap", stem, f"同名图片出现在多个划分: {', '.join(splits)}，存在数据泄漏风险")

    for split, split_report in report["splits"].items():
        split_report["image_sizes"] = format_counter(split_report["image_sizes"])
        split_report["class_counts"] = {
            str(i): int(split_report["class_counts"].get(i, 0)) for i in names
        }

    report["totals"] = dict(totals)
    report["status"] = "PASS" if totals["error_count"] == 0 else "FAIL"
    return report


def write_csv(report: dict[str, Any], output_dir: Path) -> Path:
    path = output_dir / "class_counts.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["类别编号", "类别名称", "训练集", "验证集", "测试集", "合计"])
        for class_id, name in report["class_names"].items():
            counts = report["class_counts"][str(class_id)]
            writer.writerow([class_id, name, counts["train"], counts["val"], counts["test"], report["class_totals"][str(class_id)]])
    return path


def write_markdown(report: dict[str, Any], output_dir: Path) -> Path:
    totals = report["totals"]
    lines = [
        "# PCB-IND 数据集检查报告",
        "",
        f"- 检查时间：{report['check_time']}",
        f"- 数据配置：`{report['data_yaml']}`",
        f"- 数据集目录：`{report['dataset_root']}`",
        f"- 检查结果：**{report['status']}**",
        f"- 错误：{totals.get('error_count', 0)}；警告：{totals.get('warning_count', 0)}",
        "",
        "## 1. 数据划分与图片完整性",
        "",
        "| 划分 | 图片数 | 成功解码 | 标签文件数 | 标注框数 | 空标签数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        item = report["splits"][split]
        lines.append(f"| {split} | {item['images']} | {item['decoded_images']} | {item['labels']} | {item['boxes']} | {item['empty_labels']} |")
    lines.extend([
        f"| **合计** | **{totals.get('images', 0)}** | **{totals.get('decoded_images', 0)}** | **{totals.get('labels', 0)}** | **{totals.get('boxes', 0)}** | **{totals.get('empty_labels', 0)}** |",
        "",
        "## 2. 类别与标注数量",
        "",
        "| 编号 | 类别 | train | val | test | 合计 |",
        "|---:|---|---:|---:|---:|---:|",
    ])
    for class_id, name in report["class_names"].items():
        counts = report["class_counts"][str(class_id)]
        lines.append(f"| {class_id} | {name} | {counts['train']} | {counts['val']} | {counts['test']} | {report['class_totals'][str(class_id)]} |")
    lines.extend(["", "## 3. 图片分辨率分布", ""])
    for split in SPLITS:
        sizes = report["splits"][split]["image_sizes"]
        description = "、".join(f"{size}：{count} 张" for size, count in sizes.items()) or "无"
        lines.append(f"- {split}：{description}")
    lines.extend(["", "## 4. 异常清单", ""])
    if not report["issues"]:
        lines.append("未发现图文缺失、标签格式错误、坐标越界、图片损坏或跨划分重名问题。")
    else:
        for issue in report["issues"]:
            lines.append(f"- [{issue['level']}] {issue['split']} / {issue['type']} / `{issue['path']}`：{issue['message']}")
    lines.extend([
        "",
        "## 5. 结论",
        "",
        "图片与标签按同名文件配对；标签格式为 `类别 x_center y_center width height`，坐标按图片宽高归一化到 [0,1]。",
        "空标签文件可能是无缺陷负样本，本报告将其列为警告，不直接判定为错误。",
        "不同划分出现同名图片会被判定为数据泄漏风险，因为同一张图不能同时用于训练和测试。",
        "",
    ])
    path = output_dir / "dataset_check_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 PCB-IND YOLO 数据集")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="data.yaml 路径")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="报告输出目录")
    parser.add_argument("--fail-on-warning", action="store_true", help="存在警告时也返回非零退出码")
    args = parser.parse_args()

    data_yaml = args.data.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        report = check_dataset(data_yaml)
    except Exception as exc:
        print(f"检查失败: {exc}", file=sys.stderr)
        return 2

    json_path = output_dir / "dataset_check_result.json"
    csv_path = write_csv(report, output_dir)
    md_path = write_markdown(report, output_dir)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    totals = report["totals"]
    print(f"检查结果: {report['status']}")
    print(f"图片: {totals.get('images', 0)} | 标签: {totals.get('labels', 0)} | 标注框: {totals.get('boxes', 0)}")
    print(f"错误: {totals.get('error_count', 0)} | 警告: {totals.get('warning_count', 0)}")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print(f"报告: {md_path}")

    if totals.get("error_count", 0) > 0:
        return 1
    if args.fail_on_warning and totals.get("warning_count", 0) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
