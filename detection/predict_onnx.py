"""PCB智检 —— ONNX 独立检测程序

对应第二阶段文档「第五天：模型导出与初步检测程序」要求：
    加载 ONNX 模型 → 读取图片 → 完成推理 → 输出缺陷类别/置信度/位置 → 保存检测结果
    并明确要求「不能仅仅调用一次模型就认为检测程序完成」，
    后处理必须自己处理置信度、类别分数和 NMS。

本程序不依赖 Ultralytics 做推理，只用 onnxruntime 会话 + 手写后处理，
这样才是真正的「独立检测程序」，也便于后续移植到 C++ / 边缘设备。

后处理流程（YOLOv8 导出模型的输出布局）：
    输出 output0 形状 (1, 4+nc, N)
      ├─ 前 4 行：cx, cy, w, h（letterbox 尺度下的像素值）
      └─ 后 nc 行：各类别分数（导出时已内置 sigmoid，无需再激活）
    步骤：① 取每行最大分数作为该框置信度与类别
          ② 按 conf 阈值过滤
          ③ xywh → xyxy
          ④ 手写 NMS 去重
          ⑤ letterbox 反变换，把框映射回原图坐标

用法：
    python detection/predict_onnx.py --image D:\\path\\to\\pcb.jpg
    python detection/predict_onnx.py --image datasets/PCB-IND/YOLO/images/test --limit 10
    python detection/predict_onnx.py --image pcb.jpg --provider cpu      # 强制用处理器
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# CUDA 动态库路径
#
# onnxruntime-gpu 加载 CUDA 执行器时需要 cublasLt64_13.dll / cudnn64_9.dll 等
# NVIDIA 运行库，而它只认 PATH（不吃 os.add_dll_directory）。
#
# 历史做法是把 torch/lib 前置到 PATH —— 源码态确实能跑，但打包时 torch 被
# 排除在包外（省 2.9GB），于是 exe 里这条路直接断掉，最终表现为「能用但慢 4 倍」。
# 现在统一交给 application.cuda_bootstrap：它同时支持源码态的 nvidia wheel
# 目录和打包态的 _internal/nvidia 目录，不再依赖 torch。
# ---------------------------------------------------------------------------
def _prepend_cuda_libs() -> None:
    try:
        from application.cuda_bootstrap import ensure_cuda_dlls

        ensure_cuda_dlls()
        return
    except Exception:
        pass

    # 兜底：cuda_bootstrap 不可用时退回旧的 torch/lib 方案
    candidates: list[Path] = []
    for base in {sys.prefix, sys.base_prefix}:
        candidates.append(Path(base) / "Lib" / "site-packages" / "torch" / "lib")
        candidates.append(Path(base) / "lib" / "site-packages" / "torch" / "lib")
    for entry in sys.path:
        if entry and "site-packages" in entry:
            candidates.append(Path(entry) / "torch" / "lib")

    lib = next((p for p in candidates if p.is_dir()), None)
    if lib is None:
        return

    cur = os.environ.get("PATH", "")
    if str(lib) not in cur:
        os.environ["PATH"] = str(lib) + os.pathsep + cur



_prepend_cuda_libs()

import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parent.parent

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

# 画框用的一套颜色（BGR），颜色偏亮：框要压在电路板照片上，亮色才有反差。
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

# 同一批类别在浅色界面里当「文字色」用的版本（BGR），同色相压暗。
# 上表亮色直接当表格文字会看不清：铜毛刺 (33,162,255) 白底对比度仅 2.01:1。
# 这里白底对比度全部 >= 5.4:1。与 predict_image.py 保持完全一致。
CLASS_COLORS_TEXT = {
    "mouse_bite": (20, 26, 170),      # 深红   -> RGB(170,26,20)  7.32:1
    "missing_copper": (168, 106, 12),  # 深蓝   -> RGB(12,106,168) 5.76:1
    "scratch": (40, 122, 16),          # 深绿   -> RGB(16,122,40)  5.47:1
    "spurious_copper": (158, 44, 118),  # 深紫   -> RGB(118,44,158) 8.00:1
    "copper_burr": (4, 88, 154),       # 深琥珀 -> RGB(154,88,4)   5.57:1
    "stain": (102, 92, 86),            # 深灰   -> RGB(86,92,102)  6.73:1
    "short": (96, 22, 186),            # 深玫红 -> RGB(186,22,96)  6.23:1
    "open": (120, 70, 8),              # 深靛蓝 -> RGB(8,70,120)   9.73:1
}
DEFAULT_COLOR_TEXT = (150, 90, 0)

_FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
]

# 字体缓存：msyh.ttc 有 18.8 MB，每张图都 truetype() 一次会让 FreeType 反复映射
# 字体表，实测 0.06 MB/张 的内存增长（虽然不大，但批量 478 张就是 30 MB，且拖慢速度）。
# 按字号缓存，整个进程生命周期内每个字号只加载一次。
_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def chinese_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cached = _FONT_CACHE.get(size)
    if cached is not None:
        return cached
    for path in _FONT_CANDIDATES:
        if path.exists():
            try:
                font = ImageFont.truetype(str(path), size)
                _FONT_CACHE[size] = font
                return font
            except OSError:
                continue
    fallback = ImageFont.load_default()
    _FONT_CACHE[size] = fallback
    return fallback



def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix if path.suffix else ".jpg"
    ok, buffer = cv2.imencode(suffix, image)
    if not ok:
        return False
    buffer.tofile(str(path))
    return True


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, float, float]:
    """等比缩放到 size×size 并灰边填充，返回图像与反变换参数。

    反变换：原图坐标 = (letterbox 坐标 - 填充量) / 缩放比
    """
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_w, new_h = round(width * ratio), round(height * ratio)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - new_w) / 2
    pad_y = (size - new_h) / 2
    top, left = int(round(pad_y)), int(round(pad_x))
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas, ratio, left, top


def to_tensor(letterboxed: np.ndarray) -> np.ndarray:
    """BGR HWC uint8 -> RGB CHW float32 [0,1]，并加 batch 维。"""
    rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1)[None]
    return np.ascontiguousarray(chw, dtype=np.float32) / 255.0


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """纯 numpy 的 NMS。

    不使用 torchvision.ops.nms，避免与 CUDA 版/CPU 版 torchvision 冲突，
    也让这个程序保持「只依赖 onnxruntime + numpy + opencv」的最小依赖。
    """
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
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


def postprocess(
    raw: np.ndarray,
    names: dict[int, str],
    ratio: float,
    pad_x: float,
    pad_y: float,
    conf_thr: float,
    iou_thr: float,
) -> list[dict]:
    """把 ONNX 原始输出解码成原图坐标下的检测框列表。"""
    pred = raw[0]                       # (4+nc, N)
    boxes_xywh = pred[:4].T             # (N, 4)
    class_scores = pred[4:].T           # (N, nc)

    cls_ids = class_scores.argmax(axis=1)
    confs = class_scores[np.arange(len(cls_ids)), cls_ids]

    mask = confs >= conf_thr
    if not mask.any():
        return []
    boxes_xywh = boxes_xywh[mask]
    confs = confs[mask]
    cls_ids = cls_ids[mask]

    cx, cy, w, h = boxes_xywh.T
    boxes_xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    keep = nms_numpy(boxes_xyxy, confs, iou_thr)

    detections: list[dict] = []
    for idx in keep:
        # letterbox 反变换：减填充、除缩放，映射回原图像素坐标
        x1 = (boxes_xyxy[idx, 0] - pad_x) / ratio
        y1 = (boxes_xyxy[idx, 1] - pad_y) / ratio
        x2 = (boxes_xyxy[idx, 2] - pad_x) / ratio
        y2 = (boxes_xyxy[idx, 3] - pad_y) / ratio
        class_id = int(cls_ids[idx])
        english = names.get(class_id, f"class_{class_id}")
        detections.append({
            "class": english,
            "class_cn": CN_NAMES.get(english, english),
            "class_id": class_id,
            "conf": round(float(confs[idx]), 4),
            "box": [round(float(v), 1) for v in (x1, y1, x2, y2)],
            "width": round(float(x2 - x1), 1),
            "height": round(float(y2 - y1), 1),
        })

    detections.sort(key=lambda d: -d["conf"])
    return detections


def draw_detections(image: np.ndarray, detections: list[dict], line_width: int = 2) -> np.ndarray:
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
        label_top = y1 - text_h - pad * 2
        if label_top < 0:
            label_top = y1
        label_left = max(0, min(x1, pil_image.width - text_w - pad * 2))

        draw.rectangle(
            [label_left, label_top, label_left + text_w + pad * 2, label_top + text_h + pad * 2],
            fill=color_rgb,
        )
        draw.text((label_left + pad, label_top + pad - bbox[1]), label, font=font, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def collect_images(target: Path, limit: int | None) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(p for p in target.iterdir() if p.suffix.lower() in exts)
        return files[:limit] if limit else files
    return []


def _names_from_onnx_metadata(onnx_path: Path) -> dict[int, str]:
    """从 ONNX 自带的 custom_metadata_map 里读类别名。

    Ultralytics 导出 ONNX 时会把训练时的 names 写进元数据，
    例如 {0: 'mouse_bite', 1: 'missing_copper', ...}（是 Python dict 的字符串形式）。
    这是最可靠的来源——它跟着模型文件走，不会因为换机器、换工作目录而丢失。

    修复记录：
        此前本函数不存在，load_class_names 只看 data.yaml 和旁挂的 .names.json。
        而 data.yaml 在 GUI 调用时并未传入、.names.json 也不存在，
        导致 names 退化成 {0: 'class_0', ...}，界面显示的是占位名而不是真实缺陷名。
    """
    try:
        import ast

        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        meta = sess.get_modelmeta().custom_metadata_map
    except Exception:
        return {}

    raw = meta.get("names")
    if not raw:
        return {}
    # 元数据里是 "{0: 'a', 1: 'b'}" 这种字符串，用 literal_eval 安全解析
    for parse in (ast.literal_eval, json.loads):
        try:
            obj = parse(raw)
        except Exception:
            continue
        if isinstance(obj, dict):
            try:
                return {int(k): str(v) for k, v in obj.items()}
            except (TypeError, ValueError):
                continue
        if isinstance(obj, list):
            return {i: str(v) for i, v in enumerate(obj)}
    return {}


def load_class_names(
    onnx_path: Path,
    data_yaml: Path | None,
    num_classes: int | None = None,
) -> dict[int, str]:
    """类别名的来源优先级：data.yaml > ONNX 元数据 > 同目录 names 文件 > 空。

    ONNX 文件本身只含权重与计算图，类别名要靠外部提供。
    但 Ultralytics 导出时会把 names 写进 custom_metadata_map，
    所以「外部」通常就是模型文件自己，不必依赖旁挂文件。

    优先级把 data.yaml 放在最前，是因为它允许人工覆盖模型自带的类别名
    （例如把英文名换成中文），这比模型里烤死的名字更灵活。

    ========== 为什么需要 num_classes 参数（后加）==========
    项目里现在同时存在两个模型：
        · 整板快筛模型：8 类，imgsz=800
        · 显微镜精检模型：6 类，imgsz=1024
    软件加载时总会把 datasets/pcb_data.yaml 传进来（它写死了 8 个类名）。
    而 data.yaml 的优先级最高，于是 6 类模型会被贴上 8 个类名的前 6 个：

        模型真实顺序:  0:missing_copper 1:copper_burr 2:mouse_bite ...
        data.yaml:     0:mouse_bite     1:missing_copper 2:scratch  ...
        -> 每个检测框的中文标签全部错位

    这个错误很隐蔽：模型能正常推理、框的位置也对，只有类别名是错的，
    看起来像「模型识别不准」，实际是标签映射错了。

    传 num_classes 后，会先校验数量：不一致就丢弃 data.yaml 的 names，
    退回到模型自带的那一份（跟着模型走，永远是对的）。
    这样 8 类模型和 6 类模型都能直接导入，不需要用户手动换配置。

    Args:
        onnx_path: ONNX 模型路径。
        data_yaml: 可选的 data.yaml，用于人工覆盖类别名。
        num_classes: 模型实际类别数（由输出张量推算）。为 None 时不做校验，
                     保持旧行为（兼容命令行调用）。

    Returns:
        {类别索引: 类别名}。全部来源都拿不到时返回 {}。
    """
    if data_yaml and data_yaml.exists():
        try:
            import yaml
            config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
            names = config.get("names")
            parsed: dict[int, str] | None = None
            if isinstance(names, dict):
                parsed = {int(k): str(v) for k, v in names.items()}
            elif isinstance(names, list):
                parsed = {i: str(v) for i, v in enumerate(names)}

            # 数量校验：不一致说明这个 data.yaml 不是给当前模型用的。
            # 宁可用模型自带的（一定对），也不用一份数量不符的覆盖它。
            if parsed is not None:
                if num_classes is None or len(parsed) == num_classes:
                    return parsed
        except Exception:
            pass

    from_meta = _names_from_onnx_metadata(onnx_path)
    if from_meta:
        return from_meta

    names_file = onnx_path.with_suffix(".names.json")
    if names_file.exists():
        try:
            data = json.loads(names_file.read_text(encoding="utf-8"))
            return {int(k): str(v) for k, v in data.items()}
        except Exception:
            pass

    return {}


def _cuda_provider_present() -> bool:
    """CUDA 执行器的 DLL 是否真的在包里。

    为什么不能只看 get_available_providers()：
        onnxruntime-gpu 是「编译时带了 CUDA」就报 CUDAExecutionProvider，
        即使 onnxruntime_providers_cuda.dll 根本不存在。
        CPU 通用版刻意删掉了这个 DLL（省 178MB），于是每次建会话都会
        先尝试加载、失败、往 stderr 打一大段红色错误 ——
        功能是好的（自动回落 CPU），但用户看到满屏红字会以为软件坏了。

        实测：不检查的话，精简版每次启动都会打印
            Error loading "...onnxruntime_providers_cuda.dll" which is missing
            Failed to create CUDAExecutionProvider...
        这段输出被 crashlog 重定向进日志，也刷屏到控制台。
    """
    try:
        import onnxruntime as _ort

        capi = Path(_ort.__file__).parent / "capi"
        return (capi / "onnxruntime_providers_cuda.dll").exists()
    except Exception:
        return False


def build_session(onnx_path: Path, prefer: str) -> tuple[ort.InferenceSession, str, list[str]]:
    """建立推理会话，返回会话、实际使用的后端、全部可选后端。"""
    available = ort.get_available_providers()
    cuda_ready = _cuda_provider_present()

    if prefer == "cpu":
        wanted = ["CPUExecutionProvider"]
    elif prefer == "cuda":
        # 用户明确要 CUDA，但 DLL 不在 —— 仍交给 ort 尝试，
        # 它会自己回落到 CPU（并留下可诊断的日志）
        wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:  # auto
        wanted = []
        if cuda_ready and "CUDAExecutionProvider" in available:
            wanted.append("CUDAExecutionProvider")
        wanted.append("CPUExecutionProvider")

    session = ort.InferenceSession(str(onnx_path), providers=wanted)
    return session, session.get_providers()[0], available


def main() -> int:
    parser = argparse.ArgumentParser(description="PCB智检 - ONNX 独立检测（自写后处理）")
    parser.add_argument("--image", required=True, help="图片路径或图片目录")
    parser.add_argument(
        "--onnx",
        default=str(PROJECT / "models" / "best.onnx"),
        help="ONNX 模型路径",
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT / "datasets" / "pcb_data.yaml"),
        help="用于读取类别名的 data.yaml",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS 的 IoU 阈值")
    parser.add_argument("--provider", choices=["auto", "cuda", "cpu"], default="auto",
                        help="推理后端，auto 优先显卡")
    parser.add_argument("--warmup", type=int, default=3, help="预热次数（首张耗时含初始化，需剔除）")
    parser.add_argument("--repeat", type=int, default=10, help="基准测试重复次数")
    parser.add_argument("--out", default=str(PROJECT / "detection" / "output_onnx"), help="结果输出目录")
    parser.add_argument("--limit", type=int, default=None, help="目录模式下最多处理多少张")
    parser.add_argument("--quiet", action="store_true", help="只输出汇总")
    args = parser.parse_args()

    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        print(f"找不到 ONNX 模型: {onnx_path}")
        return 1

    image_paths = collect_images(Path(args.image), args.limit)
    if not image_paths:
        print(f"没有找到可处理的图片: {args.image}")
        return 1

    print("=" * 70)
    print("PCB智检 - ONNX 独立检测（onnxruntime + 自写后处理）")
    print("=" * 70)

    session, provider, available = build_session(onnx_path, args.provider)
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    input_name = input_meta.name
    # 输入形状 [1, 3, H, W]，H 即推理尺寸
    imgsz = int(input_meta.shape[2]) if isinstance(input_meta.shape[2], int) else 640
    num_classes = int(output_meta.shape[1]) - 4 if isinstance(output_meta.shape[1], int) else 0

    names = load_class_names(onnx_path, Path(args.data) if args.data else None)
    if not names and num_classes:
        names = {i: f"class_{i}" for i in range(num_classes)}

    print(f"模型        : {onnx_path}  ({onnx_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"可用后端    : {', '.join(available)}")
    print(f"实际后端    : {provider}")
    print(f"输入        : {input_meta.name} {input_meta.shape} {input_meta.type}")
    print(f"输出        : {output_meta.name} {output_meta.shape} {output_meta.type}")
    print(f"推理尺寸    : {imgsz}   类别数: {num_classes}")
    print(f"置信度阈值  : {args.conf}   NMS IoU: {args.iou}")
    print(f"待检测      : {len(image_paths)} 张")
    print("-" * 70)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    total_detections = 0
    succeeded = 0
    all_times: list[float] = []

    for index, image_path in enumerate(image_paths, 1):
        image = imread_unicode(image_path)
        if image is None:
            print(f"[{index}/{len(image_paths)}] 跳过（无法解码）: {image_path.name}")
            continue

        letterboxed, ratio, pad_x, pad_y = letterbox(image, imgsz)
        tensor = to_tensor(letterboxed)

        t0 = time.perf_counter()
        raw = session.run(None, {input_name: tensor})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000
        all_times.append(elapsed_ms)

        detections = postprocess(raw, names, ratio, pad_x, pad_y, args.conf, args.iou)
        succeeded += 1
        total_detections += len(detections)

        rendered = draw_detections(image, detections)
        save_path = out_dir / f"{image_path.stem}_onnx.jpg"
        imwrite_unicode(save_path, rendered)

        if not args.quiet:
            height, width = image.shape[:2]
            print(f"[{index}/{len(image_paths)}] {image_path.name}  {width}x{height}  "
                  f"检出 {len(detections)} 个  {elapsed_ms:.2f} ms")
            for det in detections:
                print(f"        └─ {det['class_cn']}({det['class']})  "
                      f"置信度 {det['conf']:.3f}  位置 [{det['box'][0]:.0f},{det['box'][1]:.0f},"
                      f"{det['box'][2]:.0f},{det['box'][3]:.0f}]")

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

    # 基准测试：预热后重复推理取均值，与首张的含初始化耗时区分开
    benchmark_end = all_records[0]
    benchmark_image = imread_unicode(Path(benchmark_end["image_path"]))
    benchmark_ms = 0.0
    if benchmark_image is not None:
        lb, _, _, _ = letterbox(benchmark_image, imgsz)
        tensor = to_tensor(lb)
        for _ in range(max(1, args.warmup)):
            session.run(None, {input_name: tensor})
        t0 = time.perf_counter()
        for _ in range(max(1, args.repeat)):
            session.run(None, {input_name: tensor})
        benchmark_ms = (time.perf_counter() - t0) * 1000 / max(1, args.repeat)

    json_path = out_dir / "detections_onnx.json"
    json_path.write_text(json.dumps({
        "onnx": str(onnx_path),
        "provider": provider,
        "imgsz": imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "total_images": succeeded,
        "total_detections": total_detections,
        "benchmark_ms_warm": round(benchmark_ms, 2),
        "mean_ms_first_pass": round(sum(all_times) / len(all_times), 2),
        "records": all_records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "detections_onnx.csv"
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

    print("-" * 70)
    print(f"处理完成: {succeeded} 张，共检出 {total_detections} 个缺陷目标")
    print(f"预热后单张推理: {benchmark_ms:.2f} ms（{provider}）")
    print(f"可视化结果: {out_dir}")
    print(f"结构化明细: {json_path}")

    if total_detections:
        counter: dict[str, int] = {}
        for record in all_records:
            for det in record["detections"]:
                counter[det["class_cn"]] = counter.get(det["class_cn"], 0) + 1
        print("\n检出类别分布:")
        for name, count in sorted(counter.items(), key=lambda kv: -kv[1]):
            print(f"  {name}: {count}")

    if provider != "CUDAExecutionProvider":
        print("\n注意：当前使用 CPU 推理，耗时不能与 PyTorch 的 GPU 耗时直接比较。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
