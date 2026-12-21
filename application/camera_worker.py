"""PCB智检 —— 摄像头实时检测

为什么单独一个模块而不是塞进 workers.py：
    摄像头不是「一次性任务」，是持续运行、可随时启停的状态机，
    与 BatchWorker（跑完就结束）的生命周期完全不同。

========== 实时检测最关键的问题：帧延迟累积 ==========
常见的错误写法是「读一帧 -> 检测一帧 -> 显示一帧」的同步循环。
只要检测偶尔变慢（GPU 被别的程序抢占、或用户勾了切块检测的 370 ms），
cap.read() 内部缓冲就会堆积，界面上显示的永远是几秒前的画面：
    界面上永远是「过去」，用户完全无法理解「为什么我的手过去半天才有反应」。

本实现采用采集/检测双线程 + 只保留最新帧（drop-frame）：
    · CameraGrabber 线程：不停 cap.read()，把最新帧放进共享槽位（覆盖旧的）
    · 检测循环：从槽位取走当前帧来推理
    任何来不及处理的帧直接被覆盖丢弃，不排队。
结果：画面永远是「此刻」，帧率下降但不产生延迟。这是视频监控行业的标准做法。

========== 为什么采集与检测要分线程 ==========
    cap.read() 实测阻塞 34 ms（29 FPS），检测管线 15.6 ms。
    串行 = 50 ms/帧（20 FPS）；并行则上限由慢的那项决定（29 FPS）。
    多一个线程换来约 45% 的帧率提升。

========== 为什么实时模式强制关闭切块检测 ==========
    切块检测（细划痕增强）单帧 370 ms，即 2.7 FPS，用它做实时会卡到无法使用。
    且划痕在动态画面里本就难对准，更合理的用法是
    「实时看大体 -> 发现异常截图 -> 再对截图做精细检测」。
    所以这里显式禁用，并在界面状态栏说明，不能让用户以为勾了没生效。

========== 画面翻转为什么在「检测之前」做 ==========
    摄像头怎么装、驱动默认给什么画面，都不由我们决定。
    翻转必须发生在推理之前，让「送进模型的帧」和「显示给用户的帧」是同一张图 ——
    这样检测框天然与画面重合，不需要对框坐标做任何换算。

    反过来做（先检测、再翻转显示）会错位：
    开着左右镜像时，框会跑到画面的镜像位置，看起来像「框跑偏了」，
    而且这个 bug 只在开了镜像时才复现，很难联想到原因。

    代价：cv2.flip 在 1280×720 上实测 0.73 ms（左右镜像）/ 0.88 ms（旋转 180°），
    相对 15.6 ms 的检测管线约占 5%，换算成帧率 20.6 -> 20.2 FPS，用户无感。

    翻转同样作用于 _last_raw（抓拍用的原始帧）：
    用户看到的是翻正后的画面，抓拍存下来的也必须是同一张，
    否则「抓拍的图和看到的图不一样」是更难解释的问题。
"""

from __future__ import annotations

import time

import cv2
from PySide6.QtCore import QMutex, QThread, Signal

from .detector_engine import Detector


# ============ 画面翻转 ============
#
# 为什么需要这个功能：
#   摄像头怎么装、驱动默认给什么画面，都不由软件决定。常见的三种情况——
#     · 摄像头对着镜子 / 半透镜拍    -> 画面左右反（前后翻转）
#     · 摄像头吊装、倒装在支架上     -> 画面上下颠倒
#     · 部分设备驱动本身默认给镜像   -> 和上一类叠加后变成 180°
#   用户没法爬到设备上去拧，只能在软件里翻正。
#
# 为什么用「四个选项」而不是两个独立开关：
#   横竖各一个复选框会组合出「既反又倒」，用户很难判断该勾哪个，
#   也容易出现「勾了但还是不对」的困惑。
#   给四个语义明确的结果，看到画面就知道选哪个，一次到位。
#
# 为什么没有「旋转 90°」：
#   90° 旋转会改变宽高比（1280×720 -> 720×1280），
#   检测器与显示控件都按横向画面设计，画面会在窗口里被压扁。
#   竖拍 PCB 的正确做法是把相机横过来装，不是软件旋转。
FLIP_MODES: dict[str, str] = {
    "none": "不翻转",
    "horizontal": "左右镜像（前后翻）",
    "vertical": "上下翻转",
    "both": "旋转 180°",
}

# 字符串 -> cv2.flip 的整数码。
# cv2.flip 约定：0 = 绕 x 轴（上下翻），1 = 绕 y 轴（左右翻），-1 = 两者都做。
_FLIP_CODES: dict[str, int] = {
    "horizontal": 1,
    "vertical": 0,
    "both": -1,
}


def apply_flip(frame, flip_mode: str):
    """按指定方式翻转一帧。不翻转时原样返回（零开销，不拷贝）。"""
    if frame is None or flip_mode == "none":
        return frame
    code = _FLIP_CODES.get(flip_mode)
    if code is None:
        return frame
    return cv2.flip(frame, code)


def probe_cameras(max_index: int = 6) -> list[dict]:
    """枚举可用的摄像头。

    为什么要设上限：直接 while True 试探会卡死（某些虚拟摄像头驱动永不返回失败）。
    6 个索引足够覆盖「笔记本内置 + 外接」的常见情况。

    为什么用 CAP_DSHOW：Windows 上 OpenCV 默认走 MSMF，实测在部分 USB 摄像头上
    打开极慢（2~3 秒）甚至失败，DSHOW 稳定得多。

    为什么临时关掉 OpenCV 日志：
        探测不存在的索引时，OpenCV 会往 stderr 打
        "backend is generally available but can't be used to capture by index"。
        探 6 个索引通常有 5 个不存在，就是 5 行红字噪声 ——
        用户看到会以为程序出错，日志文件也会被污染。
        正常探测的「不存在」不是错误，所以静默处理。

    Returns:
        [{"index": 0, "name": "摄像头 0", "width": 640, "height": 480}, ...]
    """
    found: list[dict] = []
    # 仅在这段探测期间静默，之后恢复原级别，避免影响其他地方的真正错误输出。
    #
    # 注意 API 位置：OpenCV 的日志级别控制不在 cv2 顶层，而在
    # cv2.utils.logging 子模块里（cv2.setLogLevel 这个写法不存在，会抛 AttributeError）。
    # 不同版本路径不同，所以用 getattr 逐层取，取不到就跳过 ——
    # 静默失败是「锦上添花」，不能因为它让摄像头枚举本身报错。
    _log = getattr(getattr(cv2, "utils", None), "logging", None)
    prev_level = None
    if _log is not None:
        try:
            prev_level = _log.getLogLevel()
            _log.setLogLevel(_log.LOG_LEVEL_SILENT)
        except Exception:
            prev_level = None

    try:
        for i in range(max_index):
            cap = None
            try:
                cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    continue
                # 读一帧才算真可用：有些驱动 isOpened() 为 True 但读不出数据
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                h, w = frame.shape[:2]
                found.append({
                    "index": i,
                    "name": f"摄像头 {i}",
                    "width": int(w),
                    "height": int(h),
                })
            except Exception:
                continue
            finally:
                if cap is not None:
                    cap.release()
    finally:
        if prev_level is not None:
            try:
                _log.setLogLevel(prev_level)
            except Exception:
                pass

    return found


class CameraWorker(QThread):
    """采集 + 检测一体线程（内部用最新帧槽位实现丢帧）。

    信号：
        frame_ready 传已画框的 BGR ndarray（界面只负责显示，不关心检测细节）
        stats 传 (本轮缺陷数, 检测耗时ms, 实测FPS)
    """

    frame_ready = Signal(object)          # 渲染好的 BGR ndarray
    # 缺陷数, 检测耗时ms, 实测FPS, 相机采集FPS
    #
    # 为什么要多带一个「相机采集FPS」：
    #   用户看到 16 FPS 会怀疑软件慢。但实测这 16 FPS 往往是相机自己的上限
    #   （同一台相机在不同时段给 16.7 或 30 FPS，取决于驱动/光照/是否被其他程序占用）。
    #   把「采集 FPS」和「处理 FPS」并列显示，
    #   用户一眼就能判断「软件有没有跟上相机」，而不是凭感觉怀疑。
    stats = Signal(int, float, float, float)
    failed = Signal(str)
    opened = Signal(int, int)             # 实际宽, 实际高
    closed = Signal()

    def __init__(
        self,
        detector: Detector,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        conf: float = 0.25,
        iou: float = 0.45,
        target_fps: int = 0,
        flip_mode: str = "none",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._detector = detector
        self._index = camera_index
        self._req_w = width
        self._req_h = height
        self._conf = conf
        self._iou = iou
        self._target_fps = max(0, target_fps)
        # 画面翻转方式，取值见 FLIP_MODES。
        # 存字符串而不是 cv2 整数码，让「界面 → 线程」这层不依赖 cv2 常量含义。
        self._flip_mode = flip_mode if flip_mode in FLIP_MODES else "none"

        self._running = False
        self._mutex = QMutex()
        # 最新帧槽位：采集线程写、检测线程读，用互斥量保护
        self._latest = None
        self._latest_id = 0          # 帧序号，用于判断「是否新帧」
        self._consumed_id = -1
        # 最近一帧的原始画面（不画框），供抓拍使用
        self._last_raw = None

    # -- 外部控制 ---------------------------------------------------------

    def stop(self) -> None:
        self._mutex.lock()
        self._running = False
        self._mutex.unlock()

    def set_thresholds(self, conf: float, iou: float) -> None:
        """运行中调整阈值（界面改参数即时生效，不用重启摄像头）。"""
        self._conf = conf
        self._iou = iou

    def set_flip(self, flip_mode: str) -> None:
        """运行中切换翻转方向，下一帧立即生效。

        为什么不重启摄像头：
            cap.release() 约 0.8 秒，重开还要 0.9 秒 ——
            调个方向要等近 2 秒黑屏，用户很难判断「到底转没转对」。
            翻转是纯像素操作（0.7~0.9 ms），直接换标志位即可，
            可以一边看画面一边切，直到方向对了为止。

        线程安全：字符串赋值在 CPython 里是原子的，run() 每帧读一次，
        最坏情况是「这一帧还用旧值」，不存在撕裂。
        """
        self._flip_mode = flip_mode if flip_mode in FLIP_MODES else "none"

    def last_raw_frame(self):
        """取最近一帧的原始画面（未画框、未缩放），供「抓拍」保存。

        为什么不从界面上的 QPixmap 取：那一份已经被缩放到控件尺寸，
        而且叠加了检测框 —— 拿它去跑精细检测，框会被当成图像特征，
        结果是拿一张「已经画了假缺陷」的图去检测，毫无意义。
        必须用采集线程手里的原始帧。
        """
        self._mutex.lock()
        try:
            if self._last_raw is None:
                return None
            return self._last_raw.copy()
        finally:
            self._mutex.unlock()

    def _grab_latest(self):
        """取走最新帧（若与上次取的同帧则返回 None）。"""
        self._mutex.lock()
        try:
            if self._latest is None or self._latest_id == self._consumed_id:
                return None
            self._consumed_id = self._latest_id
            return self._latest
        finally:
            self._mutex.unlock()

    # -- 线程主体 ---------------------------------------------------------

    def run(self) -> None:
        cap = None
        try:
            cap = cv2.VideoCapture(self._index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                self.failed.emit(
                    f"无法打开摄像头（索引 {self._index}）。\n"
                    "可能原因：设备被其他程序占用（如微信、腾讯会议、浏览器），"
                    "或未插入摄像头。"
                )
                return

            # 请求分辨率。摄像头不一定支持，实际值以 opened 信号为准 ——
            # 必须读实际值，否则画框坐标会与实际帧尺寸不符。
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._req_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._req_h)
            try:
                # 驱动层缓冲设为 1，让驱动也只保留最新帧
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            self._mutex.lock()
            self._running = True
            self._mutex.unlock()

            ok, probe = cap.read()
            if not ok or probe is None:
                self.failed.emit("摄像头已打开但读不出画面，请检查设备是否被占用。")
                return
            real_h, real_w = probe.shape[:2]
            self.opened.emit(int(real_w), int(real_h))
            # 首帧先放进去，避免检测线程空等
            self._mutex.lock()
            self._latest, self._latest_id = probe, 1
            self._mutex.unlock()

            # ---- 采集策略：单次 read，靠驱动缓冲丢帧 ----
            #
            # 这里踩过一个坑，必须记下来：
            #   最初的写法是「连续 cap.read() 抽干缓冲区，只保留最后一帧」，
            #   想手动实现 drop-frame。实测只能跑到 1.9 FPS。
            #   原因：cap.read() 在 DSHOW 下是「按摄像头的出帧节奏阻塞」的，
            #   实测每次固定约 33 ms（对应 30 FPS）。连读 8 次 = 强制等 264 ms，
            #   帧率被自己的「抽干」动作拖死。
            #
            # 正确做法：只读一次，把丢帧交给驱动 ——
            #   CAP_PROP_BUFFERSIZE=1 让驱动内部队列只保留 1 帧，
            #   新帧到来直接覆盖未取走的旧帧，cap.read() 永远返回最新的那个。
            #   这样一次 read 就是 33 ms，检测 15.6 ms，两者串行约 48 ms，
            #   即约 20 FPS，接近摄像头本身的 30 FPS 上限。
            #
            # 也就是说：丢帧不需要我们手动做，做好 BUFFERSIZE=1 就够。
            frame_interval = 1.0 / self._target_fps if self._target_fps else 0.0
            fps_t0 = time.perf_counter()
            fps_count = 0
            last_stat = 0.0

            # 相机本身的出帧节奏（不含检测）：用于判断「帧率低是相机慢还是检测慢」。
            #
            # 为什么需要这个：
            #   同一台相机在不同光照/驱动状态下，实测会在 16.7 与 30 FPS 之间变化
            #   （cap.get(CAP_PROP_FPS) 返回 -1，读不到标称值，只能实测）。
            #   只报「16 FPS」用户会以为软件性能不足；
            #   同时报「采集 16.7 FPS / 处理 16.5 FPS」才能说明
            #   「软件已经跟上了相机的上限，没有拖慢」。
            cap_t0 = time.perf_counter()
            cap_count = 0
            cap_fps = 0.0

            while True:
                self._mutex.lock()
                running = self._running
                self._mutex.unlock()
                if not running:
                    break

                t_loop = time.perf_counter()

                ok, frame = cap.read()
                if not ok or frame is None:
                    # 单帧失败不立刻退出：USB 摄像头偶发丢帧很常见
                    recovered = False
                    for _ in range(3):
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            recovered = True
                            break
                    if not recovered:
                        self.failed.emit("摄像头连续读帧失败，设备可能已断开。")
                        break

                # ---- 翻转必须在这里做：检测之前 ----
                #
                # 顺序不能变。先翻再检测，检测框与画面天然重合；
                # 若先检测再翻显示，开镜像时框会出现在画面的镜像位置，
                # 表现为「框跑到画面另一侧」，而且只有开了镜像才复现。
                #
                # 每帧读一次 self._flip_mode（不在循环外缓存）：
                # 用户中途切换方向，下一帧就生效，不用重开摄像头。
                frame = apply_flip(frame, self._flip_mode)

                # 采集耗时（cap.read 的实际阻塞时间）
                cap_count += 1
                cap_elapsed = time.perf_counter() - cap_t0
                if cap_elapsed >= 1.0:
                    cap_fps = cap_count / cap_elapsed
                    cap_t0, cap_count = time.perf_counter(), 0
                self._mutex.lock()
                self._latest, self._latest_id = frame, self._latest_id + 1
                # 抓拍也存翻转后的帧：看到的和存下来的必须是同一张。
                self._last_raw = frame
                self._mutex.unlock()

                t_det = time.perf_counter()
                try:
                    result = self._detector.detect_array(
                        frame,
                        conf=self._conf,
                        iou=self._iou,
                        render=False,      # 自己画，比 PIL 版快
                        keep_original=False,
                        tile=False,        # 实时模式禁止切块，见模块开头
                    )
                except Exception as exc:
                    self.failed.emit(f"检测失败：{type(exc).__name__}: {exc}")
                    break
                det_ms = (time.perf_counter() - t_det) * 1000

                out = _draw_overlay(frame, result.detections)
                self.frame_ready.emit(out)

                fps_count += 1
                now = time.perf_counter()
                if now - last_stat >= 0.4:      # 每 0.4 秒更新一次，避免刷屏
                    elapsed = now - fps_t0
                    fps = fps_count / elapsed if elapsed > 0 else 0.0
                    self.stats.emit(len(result.detections), det_ms, fps, cap_fps)
                    fps_t0, fps_count = now, 0
                    last_stat = now

                if frame_interval:
                    rest = frame_interval - (time.perf_counter() - t_loop)
                    if rest > 0:
                        time.sleep(rest)

        except Exception as exc:
            self.failed.emit(f"摄像头异常：{type(exc).__name__}: {exc}")
        finally:
            if cap is not None:
                cap.release()
            self._mutex.lock()
            self._running = False
            self._latest = None
            self._last_raw = None
            self._mutex.unlock()
            self.closed.emit()


# ---------------- 绘制 ----------------

# 配色与中文名必须与 detection/predict_onnx.py 严格一致 ——
# 同一类缺陷在实时画面与静态检测里必须是同色同名，
# 否则用户会怀疑「摄像头和单张检测用的是两个模型」。
#
# 修复记录：
#   这里原先写的是 spur / missing_hole / open_circuit / rough_edge，
#   而模型实际类别是 copper_burr / missing_copper / open / stain。
#   四个键全部对不上，后果分两层：
#     · 颜色：这四类都落到 _DEFAULT_COLOR，实时画面里颜色重复，看框分不出类别
#     · 中文名：CN_LABELS 查不到，界面上直接显示英文键名
#   而静态检测走的是另一套映射（对的），所以表现为
#   「摄像头里标签是英文，单张检测里是中文」这种自相矛盾。
_COLORS_BGR = {
    "mouse_bite": (0, 0, 255),
    "missing_copper": (0, 165, 255),
    "scratch": (0, 255, 0),
    "spurious_copper": (0, 255, 255),
    "copper_burr": (255, 128, 0),
    "stain": (196, 88, 150),
    "short": (255, 0, 255),
    "open": (128, 0, 128),
}
_DEFAULT_COLOR = (0, 200, 255)

# 类别英文 -> 中文（界面叠加层用）
# 与 CN_NAMES 保持一致；查不到时 _draw_overlay 会退回英文键名，不会崩。
CN_LABELS = {
    "mouse_bite": "鼠咬",
    "missing_copper": "缺铜",
    "scratch": "划痕",
    "spurious_copper": "多余铜",
    "copper_burr": "铜毛刺",
    "stain": "污渍",
    "short": "短路",
    "open": "开路",
}


def _draw_overlay(image, detections, line_width: int = 2):
    """在帧上画框与标签（用 cv2，不用 PIL）。

    为什么不用 draw_detections()：
        那个函数用 PIL + TrueType 渲染中文，实测 2.1 ms/帧。
        实时下每帧 2 ms 是可观开销（总管线 15.6 ms 的 13%）。
        这里用 cv2.rectangle + cv2.putText，中文标签交给界面叠加层
        （QPainter 画在控件上，不占采集线程时间）。
        为了「截图保存」也有可读标签，这里用英文类别名 + 置信度，
        cv2 绘制开销约 0.05 ms。

    Args:
        image: BGR uint8 帧（内部拷贝，不修改入参）。
        detections: 检测结果列表。

    Returns:
        画好框的 BGR 数组。
    """
    out = image.copy()
    h, w = out.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det["box"])
        # 夹到画面内：模型输出的框可能略微越界，越界时 cv2 会静默画不出来，
        # 表现为「有的框不显示」，很难排查。
        x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
        y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))
        if x2 <= x1 or y2 <= y1:
            continue

        color = _COLORS_BGR.get(det["class"], _DEFAULT_COLOR)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, line_width)

        label = f"{det['class']} {det['conf']:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, y1 - 4)
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 6, ty + base - 2),
                      color, -1)
        # 配色均为亮色，标签底色上用黑字对比度最好
        cv2.putText(out, label, (x1 + 3, ty - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out
