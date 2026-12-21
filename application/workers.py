"""PCB智检 —— 后台工作线程

为什么必须用线程：
    单张 800×800 的 ONNX 推理在 CUDA 上约 6 ms，但读图 + letterbox + NMS
    + 绘制中文标签合计约 30~60 ms。478 张批量就是 15~30 秒，
    若放在主线程，窗口在这段时间内完全无响应（Windows 会标「未响应」并变灰）。

设计取舍：
    用 QThread 而非 QThreadPool + QRunnable，是因为需要在批次中途
    「跳过当前」「停止全部」这些带状态的控制，QThread 的 run() 里用标志位最直接。
    信号只传标量与该图的轻量结果，不传整批图像，避免跨线程拷贝大数组。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from .detector_engine import DetectResult, Detector


class BatchWorker(QThread):
    """批量检测工作线程。

    内存策略：
        批量阶段不生成渲染图（render=False），只保留检测框坐标等结构化结果。
        渲染图等到用户真正点开某张图时按需生成（几毫秒，远低于重跑推理）。
        若不这样做，478 张 300×300 约占 124 MB 尚可接受，
        但 4000×3000 的工业相机图会是 16 GB —— 内存耗尽后进程被系统杀死，
        在 pythonw 下连堆栈都没有，用户看到的就是「闪退」。
    """

    progress = Signal(int, int)                 # 已完成, 总数
    one_done = Signal(object)                   # DetectResult
    one_failed = Signal(str, str)               # 图片路径, 错误信息
    finished_all = Signal(int, int, float)      # 成功数, 失败数, 总耗时ms
    cancelled = Signal(int)                     # 已处理数

    def __init__(
        self,
        detector: Detector,
        images: list[Path],
        conf: float,
        iou: float,
        render: bool = False,
        tile: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._detector = detector
        self._images = list(images)
        self._conf = conf
        self._iou = iou
        self._render = render
        self._tile = tile
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        import time

        t_start = time.perf_counter()
        ok = 0
        fail = 0
        total = len(self._images)

        for index, path in enumerate(self._images, 1):
            if self._stop:
                self.cancelled.emit(index - 1)
                return

            try:
                result = self._detector.detect(
                    path,
                    conf=self._conf,
                    iou=self._iou,
                    render=self._render,
                    keep_original=False,
                    tile=self._tile,
                    tile_grid=0,          # 0 = 自适应 2x2 / 3x3
                    tile_classes=("scratch",),
                )
            except Exception as exc:  # 单张失败不应中断整批
                fail += 1
                self.one_failed.emit(str(path), f"{type(exc).__name__}: {exc}")
                self.progress.emit(index, total)
                continue

            if result is None:
                fail += 1
                self.one_failed.emit(str(path), "无法解码图片")
                self.progress.emit(index, total)
                continue

            ok += 1
            self.one_done.emit(result)
            self.progress.emit(index, total)

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        self.finished_all.emit(ok, fail, elapsed_ms)


class ModelLoadWorker(QThread):
    """模型加载线程（大模型加载 + CUDA 初始化可达数百毫秒，避免卡启动）。"""

    loaded = Signal(object)         # ModelInfo
    failed = Signal(str)

    def __init__(self, onnx_path: Path, data_yaml: Path | None, provider: str, parent=None) -> None:
        super().__init__(parent)
        self._onnx_path = onnx_path
        self._data_yaml = data_yaml
        self._provider = provider
        self._detector: Detector | None = None

    def attach(self, detector: Detector) -> None:
        self._detector = detector

    def run(self) -> None:
        if self._detector is None:
            self.failed.emit("内部错误：未绑定检测器")
            return
        try:
            info = self._detector.load(self._onnx_path, self._data_yaml, self._provider)
            # 加载完立刻预热一次（约 0.4 秒，CUDA 首次前向的固定代价）。
            #
            # 为什么不等到用户点「摄像头」再预热：
            #   那样这 0.4 秒会落在「摄像头已打开、画面还没出来」的黑屏期，
            #   用户能直接感知为「点开很慢」。
            #   放在这里，它被隐藏在「模型加载中」的进度里，用户完全感知不到。
            #
            # 不预热也不影响静态检测：静态检测一张图也要付这 0.4 秒，
            # 但那时用户已经在等结果了，感受不明显；实时场景则会被反复放大。
            warm_ms = self._detector.warmup()
            # 预热耗时单独记日志，不并入 info.load_ms ——
            # load_ms 的语义是「加载模型」，混入预热会让「加载耗时」这个指标失真，
            # 而它是判断模型大小/后端是否异常的依据，必须保持口径纯净。
            if warm_ms > 0:
                from .crashlog import log

                log(f"推理预热完成: {warm_ms:.0f} ms")
            self.loaded.emit(info)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class CameraProbeWorker(QThread):
    """启动时顺带枚举摄像头（独立线程，与模型加载并行）。

    ========== 为什么必须独立成线程，不能塞进 ModelLoadWorker ==========
    最初的实现是把 probe_cameras() 放进 ModelLoadWorker 的 run() 里，
    想着「反正都是启动时的一次性开销，串起来省事」。实测结果很糟：

        串行（先枚举 1.6 秒，再加载）:  load 450 ms   warmup 366 ms
        并行/单独（直接加载）:          load 127 ms   warmup 167 ms

    加载慢了 3.5 倍。原因是 OpenCV 枚举要反复构造/析构 VideoCapture（DSHOW 后端
    会创建大量 COM 对象与线程），这期间 CUDA context 的初始化被严重干扰。
    两者放在同一个线程里即使逻辑上「先后执行」，资源竞争依然存在。

    独立线程后两块互不干扰：模型加载回到 127~450 ms 的正常区间，
    枚举的 1.5 秒被完全藏在启动阶段（用户本来就在等模型）。

    ========== 为什么失败要「静默」 ==========
    摄像头不是软件的必需功能。没有摄像头、被占用、驱动异常，
    都不该让启动流程出现红字或弹窗 —— 用户只是暂时用不到实时检测而已。
    真正需要报错是在他主动点「摄像头」的那一刻。
    """

    found = Signal(list)

    def __init__(self, max_index: int = 6, parent=None) -> None:
        super().__init__(parent)
        self._max_index = max_index

    def run(self) -> None:
        try:
            from .camera_worker import probe_cameras

            cams = probe_cameras(max_index=self._max_index)
            if cams:
                self.found.emit(cams)
        except Exception:
            # 枚举失败等同于「没找到摄像头」，由用户点按钮时的流程去报错
            pass
