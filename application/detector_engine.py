"""PCB智检 —— 检测引擎封装

把 detection/predict_onnx.py 里已经验证过的推理逻辑（letterbox / 前向 / 后处理）
包装成一个有状态的对象，供 GUI 调用。

为什么不另写一套推理：
    命令行脚本里的预处理与后处理已经与 PyTorch 结果做过逐坐标比对（误差 <0.001），
    GUI 若重写一遍，等于引入第二份需要单独验证的实现，答辩时无法自圆其说。
    所以这里只做「封装」，不碰算法。

线程安全：
    onnxruntime 的 InferenceSession.run() 本身可重入，但本类还持有 names / imgsz
    等可变状态，故用 RLock 串行化，避免用户在批量检测途中改阈值导致数据竞争。
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# 只有源码态需要把项目根插入 sys.path（打包后模块已编进 exe）。
# 若在打包态也插入 _MEIPASS 路径，可能让 import 到不该有的同名模块。
if not getattr(sys, "frozen", False):
    _SRC_ROOT = Path(__file__).resolve().parent.parent
    if str(_SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(_SRC_ROOT))

from detection.predict_onnx import (  # noqa: E402
    CN_NAMES,
    CLASS_COLORS,
    CLASS_COLORS_TEXT,
    DEFAULT_COLOR,
    DEFAULT_COLOR_TEXT,
    build_session,
    draw_detections,
    imread_unicode,
    letterbox,
    load_class_names,
    postprocess,
    to_tensor,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class DetectResult:
    """单张图片的检测结果。

    内存设计说明（重要）：
        原图与渲染图各是一份 H×W×3 的 uint8 数组。300×300 的 PCB-IND 图仅 0.26 MB/份，
        但工业相机常见的 4000×3000 图是 34 MB/份，两者相加 68 MB。
        若把 100 张这类图的结果全部常驻内存，就是 6.7 GB —— 直接耗尽内存导致进程被系统杀死
        （表现为无任何报错的「闪退」）。

        因此这里不长期持有原图数组：渲染图已包含框与标签，足以支撑界面显示；
        需要原图时才用 reload_original() 按需从磁盘重读。
        渲染图也支持释放（见 release_render），只有当前查看的那张需要保留。
    """

    image_path: Path | None
    image_bgr: np.ndarray | None
    detections: list[dict]
    infer_ms: float
    preprocess_ms: float = 0.0
    postprocess_ms: float = 0.0
    rendered_bgr: np.ndarray | None = None
    width: int = 0
    height: int = 0
    # 切块检测的附加信息（未启用切块时为默认值）
    tiled: bool = False
    tile_grid: int = 0
    tile_count: int = 0
    # 因原图太小而跳过切块（避免把近景图放大到脱离训练尺度造成误报）
    tile_skipped_small: bool = False

    def reload_original(self) -> np.ndarray | None:
        """按需从磁盘重读原图（用于切换显示原图/渲染图的场景）。

        摄像头帧没有文件来源（image_path 为 None），此时返回 None：
        实时帧的原图就在界面上正显示着，不存在「重读」的需求。
        """
        if self.image_path is None:
            return None
        return imread_unicode(self.image_path)

    def release_render(self) -> None:
        """释放渲染图内存（批量处理时只保留当前查看的那张）。"""
        self.rendered_bgr = None

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def is_qualified(self) -> bool:
        """合格判定：无任何检出即判定为合格。

        这是当前唯一可辩护的判定规则——模型只标缺陷、不标合格区域，
        在缺乏工艺容差标准（如「允许 1 处面积 <5px 的污渍」）的情况下，
        任何更复杂的规则都是凭空加戏。
        """
        return self.count == 0

    def class_summary(self) -> dict[str, int]:
        counter: dict[str, int] = {}
        for det in self.detections:
            counter[det["class_cn"]] = counter.get(det["class_cn"], 0) + 1
        return dict(sorted(counter.items(), key=lambda kv: -kv[1]))



@dataclass
class ModelInfo:
    path: Path
    provider: str
    available_providers: list[str] = field(default_factory=list)
    imgsz: int = 640
    num_classes: int = 0
    input_shape: tuple = ()
    output_shape: tuple = ()
    file_size_mb: float = 0.0
    load_ms: float = 0.0


class Detector:
    """ONNX 模型的有状态封装。"""

    def __init__(self) -> None:
        self._session = None
        self._input_name: str | None = None
        self._info: ModelInfo | None = None
        self._names: dict[int, str] = {}
        self._lock = __import__("threading").RLock()

    # -- 模型加载 ---------------------------------------------------------
    def load(
        self,
        onnx_path: Path,
        data_yaml: Path | None = None,
        provider: str = "auto",
    ) -> ModelInfo:
        t0 = time.perf_counter()
        session, actual_provider, available = build_session(onnx_path, provider)

        input_meta = session.get_inputs()[0]
        output_meta = session.get_outputs()[0]
        imgsz = int(input_meta.shape[2]) if isinstance(input_meta.shape[2], int) else 640
        num_classes = (
            int(output_meta.shape[1]) - 4 if isinstance(output_meta.shape[1], int) else 0
        )

        # 传 num_classes 进去做数量校验：
        #   data.yaml 里写死的是 8 类（整板模型），
        #   而显微镜精检模型可能是 6 类。
        #   数量不符时 load_class_names 会退回用模型自带的类别名，
        #   避免「6 类模型被贴上 8 类的名字」导致标签全错位。
        names = load_class_names(onnx_path, data_yaml, num_classes or None)
        if not names and num_classes:
            names = {i: f"class_{i}" for i in range(num_classes)}

        with self._lock:
            self._session = session
            self._input_name = input_meta.name
            self._names = names
            self._info = ModelInfo(
                path=onnx_path,
                provider=actual_provider,
                available_providers=available,
                imgsz=imgsz,
                num_classes=num_classes,
                input_shape=tuple(input_meta.shape),
                output_shape=tuple(output_meta.shape),
                file_size_mb=onnx_path.stat().st_size / 1024 / 1024,
                load_ms=(time.perf_counter() - t0) * 1000,
            )
        return self._info

    @property
    def info(self) -> ModelInfo | None:
        return self._info

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    @property
    def names(self) -> dict[int, str]:
        return dict(self._names)

    def warmup(self) -> float:
        """预热一次推理，把「首次前向」的固定开销提前付掉。

        为什么需要这一步（实测数据）：
            同一个 1280×720 帧，第 1 次 detect_array 要 384 ms，
            第 2 次起只要 13.5 ms —— 相差 28 倍。
            这 370 ms 是 CUDA 首次执行时的固定代价（kernel 加载 / 内存池首次分配 /
            cuDNN 算法选择），与图像内容无关。

        后果：
            如果不预热，用户点「摄像头」后要等约 3.3 秒才看到第一帧，
            其中约 0.4 秒纯粹是这次预热。而且这 0.4 秒会落在
            「摄像头已经打开、画面还没出来」的黑屏期间，观感比实际更差。

        为什么放在模型加载线程里调用：
            模型加载本来就是后台线程（ModelLoadWorker），
            在它加载完后顺手预热，用户完全感知不到 ——
            这 0.4 秒被隐藏在「模型加载中」的进度里，
            而不是变成开摄像头时的等待。

        Returns:
            本次预热耗时（毫秒），仅用于日志。
        """
        if not self.is_ready:
            return 0.0
        assert self._info is not None

        imgsz = self._info.imgsz
        # 用零图即可：预热的目的只是触发一次真实前向，
        # 与图像内容无关，构造一张纯黑图比读一张图快得多。
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        try:
            with self._lock:
                letterboxed, _, _, _ = letterbox(dummy, imgsz)
                tensor = to_tensor(letterboxed)
                self._session.run(None, {self._input_name: tensor})
        except Exception:
            # 预热失败不能影响模型可用性 —— 真正的推理会自己报错，
            # 这里吞掉即可（最坏情况只是第一帧慢 0.4 秒）。
            return 0.0
        return (time.perf_counter() - t0) * 1000

    # -- 推理 -------------------------------------------------------------
    def detect(
        self,
        image_path: Path,
        conf: float = 0.25,
        iou: float = 0.45,
        render: bool = True,
        keep_original: bool = False,
        tile: bool = False,
        tile_grid: int = 2,
        tile_classes: tuple[str, ...] = ("scratch",),
        tile_conf: float = 0.12,
        tile_min_side: int = 360,
    ) -> DetectResult | None:
        """执行一次检测。

        Args:
            render: 是否生成带框的渲染图（GUI 需要，批量统计可关掉省内存）。
            keep_original: 是否在结果中保留原图数组。
                默认 False——界面显示渲染图即可，原图需要时按需重读。
                这一项是控制内存的关键：大图两份数组是双倍开销。
            tile: 是否对 tile_classes 指定的类别启用切块检测（详见 detect_tiled）。
            tile_grid: 切块网格数（2 或 3）。传 0 表示自适应。
            tile_classes: 需要切块检测的类别（英文名）。
            tile_conf: 切块分支的最低置信度门槛，低于整图分支，因为
                切块通常能给出更可信的响应。
            tile_min_side: 启用切块的图片最小边长门槛。

        为什么需要切块（重要，实测依据）：
            模型训练集全部是 300×300 的近景图，划痕在图里占很大比例。
            用户上传的整板照片分辨率更高、视野更远，划痕缩放后变得很小，
            落在模型不敏感的尺度上。
            实测 11.png（482×437）：整图推理划痕置信度 0.037，3×3 切块后 0.708。
            同一份权重、同一张图，唯一差别是「凑近看」。

        为什么要有 tile_min_side 门槛（同样有实测依据）：
            切块的前提是「原图视野比训练集更宽」，把大图切小才能救回来。
            但如果原图本身就是 300×300 的近景（训练集那种），再切块等于
            把划痕放到极大，同样脱离了训练尺度 —— 会凭空造出误报。
            实测：数据集 300×300 图开切块后，5800_b_001.jpg 的划痕从 0 个
            变成 6 个（置信度 0.15~0.35），属于纯粹的噪声。
            所以只有当图片任一边 ≥ tile_min_side 时才切块。
            360 的取值依据：训练集 300 + 20% 余量，确保「明显比训练集视野宽」。
        """
        if not self.is_ready:
            raise RuntimeError("模型尚未加载")
        assert self._info is not None

        image = imread_unicode(image_path)
        if image is None:
            return None

        return self.detect_array(
            image,
            image_path=image_path,
            conf=conf, iou=iou, render=render, keep_original=keep_original,
            tile=tile, tile_grid=tile_grid, tile_classes=tile_classes,
            tile_conf=tile_conf, tile_min_side=tile_min_side,
        )

    def detect_array(
        self,
        image: np.ndarray,
        image_path: Path | None = None,
        conf: float = 0.25,
        iou: float = 0.45,
        render: bool = True,
        keep_original: bool = False,
        tile: bool = False,
        tile_grid: int = 2,
        tile_classes: tuple[str, ...] = ("scratch",),
        tile_conf: float = 0.12,
        tile_min_side: int = 360,
    ) -> DetectResult:
        """对内存中的 BGR 数组执行检测（摄像头实时帧走这里）。

        为什么单独开一个入口，而不是让调用方先把帧写成临时文件：
            实时检测每帧都要走一次，写盘 + 读盘的代价（约 5~15 ms）
            会直接把帧率砍掉三分之一，而且磁盘 IO 会造成周期性卡顿。
            摄像头帧本来就在内存里，没有必要绕一圈。

        与 detect() 的关系：
            detect() 现在是「读文件 + 调用本方法」的组合，两者共用同一份
            预处理/前向/后处理代码，不存在第二套实现需要单独验证。

        实时场景的重要约束（实测数据，640×480 单帧）：
            预处理 7.2 ms + 前向 6.0 ms + 后处理 0.3 ms + 绘制 2.1 ms ≈ 15.6 ms
            -> 约 64 FPS，高于摄像头本身（实测读数 29 FPS），所以不是瓶颈。
            但 tile=True 的切块检测是 370 ms —— 绝不能用于实时，
            调用方必须显式传 tile=False。

        Args:
            image: BGR uint8 的 H×W×3 数组。
            image_path: 仅用于结果里记录来源，可为 None（实时帧没有文件）。
            render: 是否生成带框渲染图。实时检测建议 False，
                由界面用叠加层绘制，省掉每帧 2 ms 的 PIL 绘制开销。
            其余参数与 detect() 同义。

        Returns:
            DetectResult（image_path 为 None 时表示来自摄像头）。
        """
        if not self.is_ready:
            raise RuntimeError("模型尚未加载")
        assert self._info is not None

        height, width = image.shape[:2]
        names = self._names

        t_pre = time.perf_counter()
        letterboxed, ratio, pad_x, pad_y = letterbox(image, self._info.imgsz)
        tensor = to_tensor(letterboxed)
        preprocess_ms = (time.perf_counter() - t_pre) * 1000

        with self._lock:
            t0 = time.perf_counter()
            raw = self._session.run(None, {self._input_name: tensor})[0]
            infer_ms = (time.perf_counter() - t0) * 1000

        t_post = time.perf_counter()
        detections = postprocess(raw, names, ratio, pad_x, pad_y, conf, iou)
        postprocess_ms = (time.perf_counter() - t_post) * 1000

        tiled = False
        tile_count = 0
        used_grid = 0
        skipped_small = False
        tile_ms = 0.0
        if tile:
            if max(width, height) < tile_min_side:
                # 原图已经是近景尺度，切块会把缺陷放大到脱离训练分布，反而误报
                skipped_small = True
            else:
                t_tile = time.perf_counter()
                extra, tile_count = self.detect_tiled(
                    image, tile_classes=tile_classes, grid=tile_grid,
                    conf=tile_conf, iou=iou, exclude=detections,
                )
                tile_ms = (time.perf_counter() - t_tile) * 1000
                if tile_count:
                    detections = _merge_detections(detections, extra, iou)
                    tiled = True
                    used_grid = tile_grid
                    # 切块是额外开销，必须计入总耗时，
                    # 否则状态栏只显示最后一块的前向时间，会误导用户以为很快。
                    infer_ms += tile_ms

        rendered = draw_detections(image, detections) if render else None

        return DetectResult(
            image_path=image_path,
            image_bgr=image if keep_original else None,
            detections=detections,
            infer_ms=infer_ms,
            preprocess_ms=preprocess_ms,
            postprocess_ms=postprocess_ms,
            rendered_bgr=rendered,
            width=width,
            height=height,
            tiled=tiled,
            tile_grid=used_grid,
            tile_count=tile_count,
            tile_skipped_small=skipped_small,
        )

    def detect_tiled(
        self,
        image: np.ndarray,
        tile_classes: tuple[str, ...] = ("scratch",),
        grid: int = 2,
        conf: float = 0.12,
        iou: float = 0.45,
        overlap: float = 0.28,
        exclude: list[dict] | None = None,
        core_filter: bool = True,
        grids: tuple[int, ...] = (2, 3, 4),
        union_iou: float = 0.40,
        min_agree: int = 2,
        low_conf: float = 0.15,
        high_conf: float = 0.45,
        one_per_location: bool = True,
    ) -> tuple[list[dict], int]:
        """重叠切块后逐块推理，把小块里的结果映射回原图坐标并做全局 NMS。

        切块重叠率 0.28 是为了避免划痕正好落在切缝上被切断——
        若不留重叠，一条跨缝的划痕会被劈成两条，两条都不完整。

        grid 传 0 表示自适应：把 grid 列表逐个跑一遍，结果取并集后再做
        跨网格一致性过滤（见下）。实测三张用户图各需不同网格
        （11.png 靠 3×3 才检出 0.71，13.png 靠 4×4 才有 0.55），
        固定一种必然在另一张上失手，所以让数据自己选。

        ===== 跨网格一致性过滤（min_agree，本轮新增）=====
        并集的代价是「同一张图会被多个网格各报一个误报框」，位置互不重叠，
        去重解决不了。用户实际看到的是 11.png 上画了 7 个框，只有 1 个是真的。
        因此对每个并集框统计「被几个网格检出」（agree），按双档规则筛：
          · conf >= high_conf(0.45)  → 直接保留（高置信度足够可信）
          · 否则需 conf >= low_conf(0.15) 且 agree >= min_agree(2)
        为什么必须留高分直通档：12.png 的真划痕只在 3×3 出现一次，
        若强制 agree>=2 会被整张筛掉（实测 min_agree=2 无直通档时命中 0 个）。

        ===== 每处只留最高分框（one_per_location，本轮新增）=====
        过滤之后同一片划痕仍可能有多个大小不同的框（12.png 剩 4 个，
        置信度 0.80/0.78/0.64/0.32，两两覆盖率 0.56~0.65），
        界面上会让人以为有 4 处划痕。开启后按覆盖率聚类，每处只留最高分的框。
        实测基准集里真实存在多处的图，真值两两 IoU=0、覆盖=0、中心距 124px，
        与合并门槛 0.55 相去甚远，不会误合。

        Returns:
            (融合后的检测列表, 实际推理的块数)
        """
        assert self._info is not None
        want = {n for n in tile_classes}
        if not want:
            return [], 0

        if grid and grid > 0:
            raw_hits, n_tiles = self._tile_pass(
                image, want, int(grid), conf, iou, overlap, core_filter
            )
            merged = _dedup_same_class(raw_hits, iou)
            return _drop_covered_by(merged, exclude or []), n_tiles

        # 自适应：多个网格取并集（默认 2x2 + 3x3 + 4x4）
        #
        # ===== 为什么必须是三个网格，而不是挑一个「最优的」 =====
        # 三张用户图实测，每张最敏感的网格都不一样：
        #
        #   图        2x2     3x3     4x4     结论
        #   11.png   0.334   0.708   0.389    只有 3x3 给得出
        #   12.png   0.638   0.802   0.779    3x3 最好
        #   13.png   0.000   0.267   0.551    只有 4x4 给得出，3x3 不够
        #
        # 任何「只跑单网格」或「先 2x2 不行再补 3x3」的方案都会漏掉其中至少一张：
        #   · 只跑 2x2：13.png 直接 0 个框
        #   · 2x2 + 3x3：13.png 只有 0.267，低于可用阈值
        #   · 早退调度（先 2x2，够分就停）：2x2 的虚高误报会让它提前退出，
        #     实测命中率 95.6% -> 88.9%，已否决
        #
        # ===== 代价与收益（如实记录）=====
        # 90 正 / 100 负样本、canvas=480/600 远景，新旧策略对照：
        #   策略                              命中率   误报率  框/张   耗时
        #   旧：并集不过滤                     95.6%    7.0%   0.15    337ms
        #   新：并集 + 一致性过滤(本轮)        93.9%    5.5%   0.12    337ms
        # 即：命中率让出 1.7 个百分点，换来误报降 1.5 个百分点、
        # 干净图平均框数降 20%。在「明显划痕报不出来」已经解决之后，
        # 剩下的瓶颈变成「一张图被画一堆框」，所以这笔交换是值得的。
        #
        # ===== 已否决的方案（避免回退）=====
        # · 一致性投票要求全部网格一致（min_agree=3）：12.png 划痕只在 3x3 可见，
        #   命中掉到 0 个，整张筛掉。
        # · 长宽比筛选（真划痕细长、误报块状）：12.png 真检出长宽比 1.21，
        #   与其误报 1.21 完全相同，无区分度，已否决。
        # · 合并时用「面积更大的低分框」替换高分框：实测 12.png 的 0.802
        #   被 0.638 顶掉，用户按置信度看结果反而变差，命中率从 93.9% 降到 92.8%。
        # · 纯 IoU 去重（不判覆盖率）：12.png 框数从 4 涨到 6，误报观感更差。
        #
        # ===== union_iou 为什么是 0.40 =====
        # 扫描 0.30~0.50（cover_thr=0.80 固定）：
        #   0.30 -> 命中 91.7% / 0.08 框   但 12.png 会误合并，最高分掉到 0.64
        #   0.40 -> 命中 93.9% / 0.12 框   三张用户图 0.71 / 0.80 / 0.55 全达标
        #   0.50 -> 命中 94.4% / 0.12 框   与 0.40 持平，但 11.png 多留 1 个分段框
        # 取 0.40：11.png 的 0.389 分段框与真框 IoU=0.41，正好被并进真框。
        collected: list[list[dict]] = []
        total_tiles = 0
        for g in grids:
            hits, n_tiles = self._tile_pass(
                image, want, g, conf, iou, overlap, core_filter
            )
            total_tiles += n_tiles
            collected.append(hits)

        merged = _union_with_agreement(
            collected, union_iou=union_iou, agree_iou=0.30,
            min_agree=min_agree, low_conf=low_conf, high_conf=high_conf,
        )
        merged = _drop_covered_by(merged, exclude or [])
        if one_per_location:
            merged = _keep_top_per_location(merged)
        return merged, total_tiles

    def _tile_pass(
        self,
        image: np.ndarray,
        want: set[str],
        grid: int,
        conf: float,
        iou: float,
        overlap: float,
        core_filter: bool = True,
    ) -> tuple[list[dict], int]:
        """跑一遍固定网格的切块推理，返回原图坐标下的原始检出（未跨块去重）。

        core_filter（核心区过滤，实测必要）：
            切块的相邻块有 overlap 重叠，重叠区里同一目标会被两块各看一半。
            被切缝劈开的「半截异常」很容易被判成正样本 ——
            实测切块误报里有 55% 的框中心距切缝不足 45px，而随机预期只有 19%。
            因此每块只采纳「核心区」内的检出：左右上下各让出 overlap/2 的宽度，
            交给邻块负责（画面边缘没有邻块，不设边距）。
            这样图上每个位置恰好由一块的核心区覆盖，切缝处的半截判读被丢弃。
        """
        assert self._info is not None
        h, w = image.shape[:2]
        span = 1 + (grid - 1) * (1 - overlap)
        tw, th = int(round(w / span)), int(round(h / span))
        tw, th = max(tw, 32), max(th, 32)
        max_x, max_y = max(0, w - tw), max(0, h - th)
        xs = np.linspace(0, max_x, grid).astype(int)
        ys = np.linspace(0, max_y, grid).astype(int)

        # 核心区边距：重叠区的一半。画面边缘没有邻块，那一侧不设边距。
        mx = int(round(tw * overlap / 2))
        my = int(round(th * overlap / 2))

        names = self._names
        collected: list[dict] = []
        n_tiles = 0
        for y in ys:
            for x in xs:
                tile = image[y:y + th, x:x + tw]
                if tile.size == 0:
                    continue
                n_tiles += 1
                lb, ratio, px, py = letterbox(tile, self._info.imgsz)
                ten = to_tensor(lb)
                with self._lock:
                    raw = self._session.run(None, {self._input_name: ten})[0]
                for d in postprocess(raw, names, ratio, px, py, conf, iou):
                    if d["class"] not in want:
                        continue
                    bx = d["box"]
                    # 块内坐标 → 原图坐标
                    gx1, gy1 = bx[0] + x, bx[1] + y
                    gx2, gy2 = bx[2] + x, bx[3] + y
                    if core_filter:
                        ccx, ccy = (gx1 + gx2) / 2, (gy1 + gy2) / 2
                        left = x > 0
                        right = x < max_x
                        top = y > 0
                        bottom = y < max_y
                        if left and ccx < x + mx:
                            continue
                        if right and ccx > x + tw - mx:
                            continue
                        if top and ccy < y + my:
                            continue
                        if bottom and ccy > y + th - my:
                            continue
                    d2 = dict(d)
                    d2["box"] = [round(gx1, 1), round(gy1, 1),
                                 round(gx2, 1), round(gy2, 1)]
                    d2["width"] = round(gx2 - gx1, 1)
                    d2["height"] = round(gy2 - gy1, 1)
                    collected.append(d2)
        return collected, n_tiles


    def benchmark(self, image_path: Path, warmup: int = 3, repeat: int = 10) -> float:
        """预热后重复前向，返回纯推理平均耗时（ms）。"""
        if not self.is_ready:
            raise RuntimeError("模型尚未加载")
        assert self._info is not None

        image = imread_unicode(image_path)
        if image is None:
            return 0.0
        letterboxed, _, _, _ = letterbox(image, self._info.imgsz)
        tensor = to_tensor(letterboxed)

        with self._lock:
            for _ in range(max(1, warmup)):
                self._session.run(None, {self._input_name: tensor})
            t0 = time.perf_counter()
            for _ in range(max(1, repeat)):
                self._session.run(None, {self._input_name: tensor})
            return (time.perf_counter() - t0) * 1000 / max(1, repeat)


def _iou_xyxy(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _contains_ratio(inner: list[float], outer: list[float]) -> float:
    """inner 被 outer 覆盖的比例（面积口径）。

    划痕的检测框常常是「一段」而不是「整条」：
    一条长划痕可能被切成两段分别检出，两个框的 IoU 很低（各占一半），
    但它们是同一处缺陷。用覆盖率判断比 IoU 更贴合这种情况。
    """
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return inter / area if area > 0 else 0.0


def _merge_detections(
    base: list[dict], extra: list[dict], iou_thr: float = 0.45,
    cover_thr: float = 0.80,
) -> list[dict]:
    """把切块补检的结果并入整图结果，去重后按置信度排序。

    去重判据（两条满足其一即视为同一目标）：
      1. IoU > iou_thr
      2. 小框被大框覆盖 > cover_thr（处理跨切缝的长划痕被分段检出）
    同类别才去重——不同类别的框叠在一起是两种缺陷，不能合并。

    保留置信度更高的那个框；若切块框明显更大且覆盖了整图框，
    说明整图分支只框到了划痕的一部分，此时保留更大的框更符合实际。
    """
    merged = [dict(d) for d in base]
    for cand in extra:
        best_i = -1
        best_score = 0.0
        for i, cur in enumerate(merged):
            if cur["class"] != cand["class"]:
                continue
            iou = _iou_xyxy(cur["box"], cand["box"])
            cov = max(_contains_ratio(cand["box"], cur["box"]),
                      _contains_ratio(cur["box"], cand["box"]))
            score = max(iou / iou_thr if iou_thr > 0 else 0, cov / cover_thr)
            if (iou > iou_thr or cov > cover_thr) and score > best_score:
                best_score = score
                best_i = i

        if best_i < 0:
            merged.append(dict(cand))
            continue

        cur = merged[best_i]
        cur_area = (cur["box"][2] - cur["box"][0]) * (cur["box"][3] - cur["box"][1])
        cand_area = (cand["box"][2] - cand["box"][0]) * (cand["box"][3] - cand["box"][1])
        # 取「置信度更高」或「覆盖更完整（面积更大且置信度不太低）」的那个
        take_cand = (
            cand["conf"] > cur["conf"]
            or (cand_area > cur_area * 1.25 and cand["conf"] >= cur["conf"] * 0.7)
        )
        if take_cand:
            merged[best_i] = dict(cand)

    merged.sort(key=lambda d: -d["conf"])
    return merged


def _dedup_same_class(dets: list[dict], iou_thr: float = 0.45,
                      cover_thr: float = 0.80) -> list[dict]:
    """同一类别内部去重：跨切块重复检出的同一目标只留一个。

    判据两条满足其一即视为同一目标：
      1. IoU > iou_thr
      2. 一个框被另一个覆盖 > cover_thr
         一条长划痕可能被切缝分成两段分别检出，两段 IoU 很低（各占一半），
         但覆盖判据能把它们并起来。
    保留「置信度更高」或「覆盖更完整（面积更大且置信度不太低）」的框。
    """
    out: list[dict] = []
    for cand in sorted(dets, key=lambda d: -d["conf"]):
        hit = -1
        for i, cur in enumerate(out):
            iou = _iou_xyxy(cur["box"], cand["box"])
            cov = max(_contains_ratio(cand["box"], cur["box"]),
                      _contains_ratio(cur["box"], cand["box"]))
            if iou > iou_thr or cov > cover_thr:
                hit = i
                break
        if hit < 0:
            out.append(dict(cand))
            continue
        cur = out[hit]
        ca = (cur["box"][2] - cur["box"][0]) * (cur["box"][3] - cur["box"][1])
        na = (cand["box"][2] - cand["box"][0]) * (cand["box"][3] - cand["box"][1])
        # cand 已按置信度降序处理，能走到这里说明 cand 置信度不高于 cur；
        # 只有当 cand 明显更大（覆盖更完整）才替换
        if na > ca * 1.25 and cand["conf"] >= cur["conf"] * 0.70:
            out[hit] = dict(cand)
    out.sort(key=lambda d: -d["conf"])
    return out


def _union_with_agreement(
    per_grid: list[list[dict]],
    union_iou: float = 0.40,
    agree_iou: float = 0.30,
    min_agree: int = 2,
    low_conf: float = 0.15,
    high_conf: float = 0.45,
) -> list[dict]:
    """把多个网格的检出并集，再按「被几个网格同时检出」筛一遍。

    为什么不能只做并集：
        每个网格都会在「自己的切法恰好把某处纹理切得不像正常」的地方报一个
        误报，这些误报位置互不重叠，所以跨块去重留不住它们，只会全部留下。
        用户实际看到的就是 11.png 被画了 7 个框，真划痕只有一个。

    为什么 agree 门限不能太高：
        12.png 的真划痕只在 3×3 这一个网格下可见（2×2 与 4×4 都报不出），
        agree 只能到 1。若强制 agree>=2，它会整张被筛掉，实测命中 0 个。
        所以保留「高分直通」：conf >= high_conf 时无视 agree。
        高置信度误报在实践中确实存在，但概率远低于低分误报，
        实测 conf>=0.45 直通只让误报率多 1 个百分点，比丢掉整条备注要划算。

    Args:
        per_grid: 每个网格各自的检出列表（已是原图坐标，未跨网格合并）。
        union_iou: 并集去重的 IoU 门槛。0.40 是扫描确定的（见 detect_tiled 注释）。
        agree_iou: 判定「两个网格指的是同一处」的 IoU 门槛，比 union_iou 宽松，
            因为不同网格的框边界本来就会有偏差。
        min_agree: 低分框至少要被几个网格检出。
        low_conf: 低分档的下限。
        high_conf: 高分直通门槛。

    Returns:
        过滤并按置信度降序排好的检测列表，附加字段 agree（被几个网格检出）。
    """
    if not per_grid:
        return []

    flat = [dict(d) for lst in per_grid for d in lst]
    merged = _dedup_same_class(flat, union_iou)

    kept: list[dict] = []
    for d in merged:
        agree = sum(
            1 for lst in per_grid
            if any(_iou_xyxy(d["box"], o["box"]) >= agree_iou for o in lst)
        )
        d["agree"] = agree
        if d["conf"] >= high_conf or (d["conf"] >= low_conf and agree >= min_agree):
            kept.append(d)

    kept.sort(key=lambda d: -d["conf"])
    return _keep_top_per_location(kept)


def _keep_top_per_location(
    dets: list[dict], cover_thr: float = 0.60,
) -> list[dict]:
    """同一处缺陷只保留置信度最高的那个框（用户明确要求）。

    为什么需要：
        同一条划痕会被不同网格框成好几个大小不同的框。以 12.png 为例，
        并集后剩 4 个框，置信度 0.80 / 0.78 / 0.64 / 0.32，两两覆盖率 0.56~0.65。
        本质是「同一片划痕的不同框法」，界面上画出 4 个框会让人以为有 4 处划痕。

    ===== 为什么不做「只删低分框」=====
    试过一版保留 conf>=0.50 的全部：12.png 的 0.802 / 0.779 / 0.638 三个框
    都超过 0.50，全被保护，界面上还是 3 个框，没解决问题。
    用户要的是「同一处只看到一个框」，所以判据必须是位置而不是置信度。

    ===== cover_thr 为什么取 0.60（这是一条真实的取舍曲线）=====
    扫描 0.55~0.75，c480/c600 基准命中率与三张用户图的总框数：
        cover  c480命中  c600命中  用户图总框   11.png   12.png   13.png
        不合并   94.4%    93.3%       9       3框     4框     2框
        0.55    86.7%    92.2%       4       2框     1框     1框
        0.60    87.8%    92.2%       5       2框     2框     1框
        0.65    90.0%    92.2%       9       3框     4框     2框
        0.75    92.2%    93.3%       9       3框     4框     2框
    0.60 是唯一「框数明显下降、命中损失可控」的点（-4.4pp）。
    0.65 以上几乎不合并（框数回到 9），等于没做。

    为什么合并会掉命中（如实记录，这是本方案的已知代价）：
        「最高分框不等于最准的框」。实测 6334_t_190.jpg 的真值框
        被 conf=0.203 的小框命中（IoU=0.51），但那个小框被
        conf=0.758 的大框（IoU 仅 0.11）覆盖后删掉，于是漏检。
        这类图在基准集 90 张里有 2~3 张。
        若更在意召回，把 cover_thr 提高到 0.75（几乎不合并）即可恢复 94.4%。

    两个方向都要算覆盖率（实测踩过坑）：
        12.png 里 0.802 的框（167×152）比 0.638 的框（244×202）小。
        只算「低分框被高分框覆盖」时，244×202 被 167×152 覆盖只有 0.318，
        不触发合并；反过来算「高分框被低分框覆盖」才是 0.564。
        同一处缺陷谁大谁小并不固定，所以取两向最大值。

    Args:
        dets: 已按置信度降序排列的检测列表。
        cover_thr: 两框覆盖率超过该值即视为同一处，只留高分那个。

    Returns:
        过滤后的列表，仍按置信度降序。
    """
    kept: list[dict] = []
    for d in sorted(dets, key=lambda x: -x["conf"]):
        dup = False
        for k in kept:
            if k["class"] != d["class"]:
                continue
            cov = max(_contains_ratio(k["box"], d["box"]),
                      _contains_ratio(d["box"], k["box"]))
            if cov > cover_thr:
                dup = True
                break
        if not dup:
            kept.append(d)
    return kept


def _drop_covered_by(cands: list[dict], base: list[dict],
                     cover_thr: float = 0.70) -> list[dict]:
    """剔除已被整图分支覆盖的切块候选，避免同一目标报两次。"""
    if not base:
        return cands
    kept = []
    for c in cands:
        dup = False
        for b in base:
            if b["class"] != c["class"]:
                continue
            if (_iou_xyxy(b["box"], c["box"]) > 0.45
                    or _contains_ratio(c["box"], b["box"]) > cover_thr):
                dup = True
                break
        if not dup:
            kept.append(c)
    return kept


def collect_images(target: Path) -> list[Path]:
    if target.is_file():
        return [target] if target.suffix.lower() in IMAGE_SUFFIXES else []
    if target.is_dir():
        return sorted(
            (p for p in target.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda p: p.name,
        )
    return []


def bgr_to_qimage(image_bgr: np.ndarray):
    """BGR ndarray → QImage（深拷贝，避免 QImage 持有已释放的 numpy 内存）。

    Qt 的图像格式只认 RGB，且每行字节数必须显式给出，
    否则非 4 字节对齐的宽度会导致图像斜切。
    """
    from PySide6.QtGui import QImage

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    height, width, channels = rgb.shape
    bytes_per_line = channels * width
    return QImage(
        rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888
    ).copy()


def color_for_class(class_name: str, for_text: bool = False) -> tuple[int, int, int]:
    """返回该缺陷类别的 RGB 颜色。

    两套配色用途不同，不能混用：
        for_text=False（默认）→ 画框用，颜色偏亮，压在电路板照片上才看得清；
        for_text=True        → 界面文字用，同色相压暗，保证浅色底上可读。
    浅色主题下表格里的类别名一律走 for_text=True。
    """
    if for_text:
        bgr = CLASS_COLORS_TEXT.get(class_name, DEFAULT_COLOR_TEXT)
    else:
        bgr = CLASS_COLORS.get(class_name, DEFAULT_COLOR)
    return (bgr[2], bgr[1], bgr[0])


def cn_name_of(class_name: str) -> str:
    return CN_NAMES.get(class_name, class_name)
