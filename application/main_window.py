"""PCB智检 —— 主窗口

界面布局（三栏）：

    ┌──────────────────────────────────────────────────────────────┐
    │  工具栏：导入 ONNX · 打开图片 · 检测 · 导出报表              │
    ├────────────┬──────────────────────────────┬──────────────────┤
    │ 图像列表   │        图像预览区            │  检测结果表格    │
    │ (缩略批)   │  (缩放/平移/框选高亮)        │  (逐框明细)      │
    ├────────────┴──────────────────────────────┴──────────────────┤
    │  状态栏：模型信息 · 后端 · 单张耗时 · 缩放比例               │
    └──────────────────────────────────────────────────────────────┘

参数区（置信度 / IoU / 显示选项）放在右侧表格上方，改动即时生效于「下一张」，
已出结果不重算——重算会让用户搞不清表格里显示的是哪次的结果。
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import style
from .camera_worker import CN_LABELS, FLIP_MODES, CameraWorker, probe_cameras
from .detector_engine import (
    IMAGE_SUFFIXES,
    DetectResult,
    Detector,
    bgr_to_qimage,
    cn_name_of,
    collect_images,
    color_for_class,
)
from .image_viewer import ImageViewer
from .workers import BatchWorker, CameraProbeWorker, ModelLoadWorker
from .crashlog import PROJECT, RESOURCE

# 模型/数据集属于「用户可替换的运行数据」，用 PROJECT（exe 同级目录）：
#   打包后用户把新模型丢到 exe 旁边的 models\ 里就能换模型，不用重新打包。
#   源码态 PROJECT 就是项目根，行为与之前完全一致。
DEFAULT_ONNX = PROJECT / "models" / "best.onnx"
DEFAULT_YAML = PROJECT / "datasets" / "pcb_data.yaml"
# 随包分发的只读资源（图标等）用 RESOURCE（打包后在 _MEIPASS 内）
ASSETS = RESOURCE / "assets"

RESULT_COLUMNS = ["#", "缺陷类别", "置信度", "宽 × 高", "位置 (x1, y1, x2, y2)"]

# 渲染图最大常驻数量。
# 渲染图是 H×W×3 的 uint8，300×300 图约 0.26 MB，4000×3000 图约 34 MB。
# 全部常驻会在高分辨率场景下耗尽内存并被系统直接终止（无报错的「闪退」）。
# 保留最近若干张能让「来回翻看」依然流畅，超出的按需重算。
MAX_CACHED_RENDERS = 3


class _WheelGuard(QObject):
    """吞掉滚轮事件的事件过滤器（见 MainWindow._disable_wheel 的说明）。

    QDoubleSpinBox 默认响应鼠标滚轮，且不需要先获得焦点 ——
    指针「路过」参数条时滑一下滚轮就会静默改值。置信度被推到 0.75 以上后，
    界面会把所有图都判成「合格」，用户完全看不出是参数被动了。
    """

    def eventFilter(self, obj, ev):  # type: ignore[override]
        if ev.type() == QEvent.Type.Wheel:
            ev.ignore()
            return True          # 吞掉，spinbox 收不到就不会改值
        return super().eventFilter(obj, ev)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PCB智检 — 印刷电路板表面缺陷检测")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 680)

        self._detector = Detector()
        self._images: list[Path] = []
        self._results: dict[str, DetectResult] = {}       # 路径 → 结果
        self._recent: list[str] = []                      # 最近查看过的路径，越靠后越新
        self._current: DetectResult | None = None
        self._batch_worker: BatchWorker | None = None
        self._load_worker: ModelLoadWorker | None = None
        # 摄像头实时检测（未启动时为 None）
        self._cam_worker: CameraWorker | None = None
        self._cam_active = False
        self._cam_last_shape: tuple[int, int] | None = None
        # 摄像头帧计数，用于「抽帧截图」时判断是否真的有新画面
        self._cam_frame_count = 0
        # 当前选定的摄像头索引（右键菜单可切换）
        self._cam_index = 0
        # 当前画面翻转方式（键名，见 camera_worker.FLIP_MODES）。
        # 记在窗口上而不是只存在下拉框里：摄像头关掉再开时要保留上次调好的方向，
        # 驱动本身给镜像的设备每次重开都重调会很烦。
        self._cam_flip = "none"
        # 上次枚举到的设备列表缓存。probe_cameras() 实测 1.5 秒（逐个试开 6 个索引），
        # 而多数用户只有 1 个摄像头且从不更换 —— 每次点「摄像头」都重新枚举，
        # 就是让用户白等 1.5 秒黑屏。缓存起来，只在「没有缓存」或「上次打开失败」时才重新枚举。
        self._cam_devices: list[dict] = []
        # 启动时的后台枚举线程（持有引用，QThread 运行中被回收会 abort）
        self._cam_probe_worker: CameraProbeWorker | None = None
        # 摄像头是否正在后台释放（cap.release() 约 0.8 秒，期间设备仍被占用）
        self._cam_releasing = False
        # 轮询「释放是否完成」的定时器（见 _on_cam_release_check 的说明）
        self._cam_release_timer = QTimer(self)
        self._cam_release_timer.setInterval(100)
        self._cam_release_timer.timeout.connect(self._on_cam_release_check)

        self._build_ui()
        self._build_actions()
        self._build_statusbar()

        # 启动后自动尝试加载默认模型（存在才加载，不存在就等用户导入）
        QTimer.singleShot(120, self._auto_load_default_model)

    # ==================================================================
    # 界面搭建
    # ==================================================================
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)

        root.addWidget(self._build_toolbar_panel())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_center_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([230, 760, 400])
        root.addWidget(splitter, 1)

    # -- 顶部工具栏 -------------------------------------------------------
    def _build_toolbar_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("Panel")
        panel.setFixedHeight(64)
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(10)

        # 左：图标 + 标题
        #
        # 为什么要在标题栏放图标：
        #   用户切到别的窗口再回来，第一眼靠图标定位；任务栏里多个窗口时
        #   也是图标先被认出。副标题从「技术栈」改成「能干什么」——
        #   YOLOv8n/ONNX 是给开发者看的，质检员需要知道「能查出哪些缺陷」。
        head = QHBoxLayout()
        head.setSpacing(10)

        self.lbl_logo = QLabel()
        self.lbl_logo.setFixedSize(36, 36)
        self.lbl_logo.setScaledContents(True)
        logo_pix = QPixmap(str(ASSETS / "app_64.png"))
        if not logo_pix.isNull():
            self.lbl_logo.setPixmap(
                logo_pix.scaled(36, 36, Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation)
            )
        head.addWidget(self.lbl_logo)

        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        title = QLabel("PCB 表面缺陷检测")
        title.setObjectName("Title")
        subtitle = QLabel("8 类缺陷 · 单张 / 批量 / 摄像头实时 · 报表导出")
        subtitle.setObjectName("Muted")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        head.addLayout(title_box)

        layout.addLayout(head)

        layout.addSpacing(8)

        # 中：主操作
        self.btn_import_model = QPushButton("导入 ONNX 模型")
        self.btn_import_model.setObjectName("Primary")
        self.btn_import_model.setToolTip("选择 .onnx 模型文件（Ctrl+O）")
        self.btn_import_model.clicked.connect(self._on_import_model)
        layout.addWidget(self.btn_import_model)

        self.btn_open_images = QPushButton("打开图片")
        self.btn_open_images.setToolTip("选择图片或文件夹（Ctrl+Shift+O）")
        self.btn_open_images.clicked.connect(self._on_open_images)
        layout.addWidget(self.btn_open_images)

        self.btn_open_folder = QPushButton("打开文件夹")
        self.btn_open_folder.setToolTip("批量导入一个目录下的所有图片")
        self.btn_open_folder.clicked.connect(self._on_open_folder)
        layout.addWidget(self.btn_open_folder)

        # 摄像头：一个按钮负责「开 / 关」，状态用文字直接体现
        #
        # 为什么不做成「下拉选设备」：
        #   枚举摄像头要逐个试打开，实测每个约 30~100 ms，6 个索引就是 0.5 秒，
        #   放在启动时做会拖慢窗口出现。所以默认直接用索引 0（最常见的默认摄像头），
        #   接多个摄像头时用右键菜单切换，不占主界面空间。
        self.btn_camera = QPushButton("摄像头")
        self.btn_camera.setCheckable(True)
        self.btn_camera.setEnabled(False)     # 模型加载后才可用
        self.btn_camera.setToolTip(
            "实时检测摄像头画面（点击开始 / 再次点击停止）\n"
            "右键可选择其他摄像头\n\n"
            "实时模式使用整图推理（实测 30 FPS），不启用「细划痕增强」——\n"
            "切块检测单帧约 370 ms，用于实时会卡到无法使用（约 2.7 FPS）。\n"
            "发现异常时点「抓拍」把当前画面存成图片，再对图片做精细检测。"
        )
        self.btn_camera.clicked.connect(self._on_toggle_camera)
        self.btn_camera.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.btn_camera.customContextMenuRequested.connect(self._on_camera_menu)
        layout.addWidget(self.btn_camera)

        # 画面翻转：默认隐藏，开摄像头后才出现。
        #
        # 为什么不常驻：多数场景画面是正的，常驻下拉框会让工具栏拥挤，
        # 也让新用户困惑「这个要选吗」。需要时出现即可。
        #
        # 为什么用下拉框而不是一个「翻转」按钮：
        #   按钮只能表达「翻 / 不翻」，而实际有四种需求（正装、镜像、倒装、倒装+镜像）。
        #   点一下翻错了再点一下，用户会怀疑「到底转没转」；
        #   下拉框直接列出四种结果，选一次到位，还能看出当前是哪种状态。
        self.cmb_flip = QComboBox()
        self.cmb_flip.setVisible(False)
        self.cmb_flip.setMinimumWidth(140)
        self.cmb_flip.setToolTip(
            "调整摄像头画面的方向（开着摄像头也能切换，即时生效）\n\n"
            "  · 左右镜像（前后翻）—— 画面左右反了，常见于外接摄像头对着镜子拍，\n"
            "    或设备驱动本身默认给镜像画面\n"
            "  · 上下翻转 —— 画面上下颠倒，常见于摄像头吊装、倒装\n"
            "  · 旋转 180° —— 既反又倒\n\n"
            "翻转在检测之前完成，所以检测框始终与画面重合，不影响定位。\n"
            "调好的方向会被记住，下次开摄像头沿用。"
        )
        for key, label in FLIP_MODES.items():
            # userData 存英文键（送进线程的是它），显示中文标签。
            # 不能拿显示文字去传参 —— 以后改文案就会让功能失效。
            self.cmb_flip.addItem(label, key)
        self.cmb_flip.currentIndexChanged.connect(self._on_flip_changed)
        layout.addWidget(self.cmb_flip)

        layout.addStretch(1)

        # 右：批量与导出
        self.btn_detect_all = QPushButton("检测全部")
        self.btn_detect_all.setObjectName("Primary")
        self.btn_detect_all.setEnabled(False)
        self.btn_detect_all.clicked.connect(self._on_detect_all)
        layout.addWidget(self.btn_detect_all)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("Danger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop_batch)
        layout.addWidget(self.btn_stop)

        self.btn_export = QPushButton("导出报表")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export)
        layout.addWidget(self.btn_export)

        # 抓拍：仅在摄像头运行时可用，放在摄像头按钮右侧形成一组
        self.btn_snapshot = QPushButton("抓拍")
        self.btn_snapshot.setVisible(False)
        self.btn_snapshot.setToolTip(
            "把当前摄像头画面存成图片，并加入左侧图片列表。\n\n"
            "用途：实时画面用整图推理（快，但检不出细划痕）。\n"
            "看到疑似异常时抓拍下来，再对这张图点「检测当前」——\n"
            "那时会启用「细划痕增强」（切块检测），能查出实时模式下看不到的细节。"
        )
        self.btn_snapshot.clicked.connect(self._on_snapshot)
        layout.addWidget(self.btn_snapshot)

        return panel

    # -- 左栏：图像列表 ---------------------------------------------------
    def _build_left_panel(self) -> QWidget:
        panel = QFrame()
        # 左右两栏用浅灰。中间的图像预览区是纯白，
        # 灰白相邻才能把「看图」和「看数据」两块在视觉上分开；
        # 三栏都用白的话，靠 1px 描边区分太弱，一眼扫过去是一整片。
        panel.setObjectName("PanelGray")
        panel.setMinimumWidth(200)
        panel.setMaximumWidth(320)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        label = QLabel("待检图像")
        label.setObjectName("SectionTitle")
        header.addWidget(label)
        header.addStretch(1)
        self.lbl_image_count = QLabel("0 张")
        self.lbl_image_count.setObjectName("Muted")
        header.addWidget(self.lbl_image_count)
        layout.addLayout(header)

        self.image_list = QListWidget()
        self.image_list.setAlternatingRowColors(False)
        self.image_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.image_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.image_list.customContextMenuRequested.connect(self._on_list_context_menu)
        self.image_list.currentRowChanged.connect(self._on_image_selected)
        self.image_list.setIconSize(QSize(0, 0))
        layout.addWidget(self.image_list, 1)

        # 批次小结
        self.frame_batch = QFrame()
        self.frame_batch.setObjectName("Card")
        self.frame_batch.setVisible(False)
        bl = QVBoxLayout(self.frame_batch)
        bl.setContentsMargins(10, 8, 10, 8)
        bl.setSpacing(4)

        self.lbl_batch_title = QLabel("本批统计")
        self.lbl_batch_title.setObjectName("SectionTitle")
        bl.addWidget(self.lbl_batch_title)

        grid = QHBoxLayout()
        grid.setSpacing(10)
        self.lbl_batch_total = self._stat_block("图像", "0")
        self.lbl_batch_ok = self._stat_block("合格", "0")
        self.lbl_batch_ng = self._stat_block("不合格", "0")
        grid.addWidget(self.lbl_batch_total)
        grid.addWidget(self.lbl_batch_ok)
        grid.addWidget(self.lbl_batch_ng)
        bl.addLayout(grid)
        layout.addWidget(self.frame_batch)

        btn_clear = QPushButton("清空列表")
        btn_clear.clicked.connect(self._on_clear_list)
        layout.addWidget(btn_clear)

        return panel

    def _stat_block(self, caption: str, value: str) -> QWidget:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        val = QLabel(value)
        val.setObjectName("BigNumber")
        cap = QLabel(caption)
        cap.setObjectName("Muted")
        v.addWidget(val)
        v.addWidget(cap)
        # 供后面更新数值
        box._value_label = val  # type: ignore[attr-defined]
        return box

    # -- 中栏：预览 + 参数 -------------------------------------------------
    def _build_center_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        self.lbl_current_image = QLabel("未选择图像")
        self.lbl_current_image.setObjectName("SectionTitle")
        header.addWidget(self.lbl_current_image, 1)

        self.chk_show_boxes = QCheckBox("显示检测框")
        self.chk_show_boxes.setChecked(True)
        self.chk_show_boxes.stateChanged.connect(self._on_toggle_boxes)
        header.addWidget(self.chk_show_boxes)

        self.chk_show_labels = QCheckBox("显示标签")
        self.chk_show_labels.setChecked(True)
        self.chk_show_labels.stateChanged.connect(self._on_toggle_labels)
        header.addWidget(self.chk_show_labels)

        btn_fit = QPushButton("适应窗口")
        btn_fit.setFixedWidth(84)
        btn_fit.clicked.connect(lambda: self.viewer.fit_to_window())
        header.addWidget(btn_fit)

        btn_actual = QPushButton("1:1")
        btn_actual.setFixedWidth(52)
        btn_actual.clicked.connect(lambda: self.viewer.reset_zoom())
        header.addWidget(btn_actual)
        layout.addLayout(header)

        self.viewer = ImageViewer()
        self.viewer.zoom_changed.connect(self._on_zoom_changed)
        self.viewer.box_clicked.connect(self._on_box_clicked)
        layout.addWidget(self.viewer, 1)

        # 摄像头实时画面（与 viewer 互斥显示，默认隐藏）
        #
        # 为什么单独用一个 QLabel 而不复用 ImageViewer：
        #   ImageViewer 维护缩放/平移状态与「框点击」命中测试，都是为静态图设计的。
        #   实时帧每 33 ms 换一次，若复用会把用户正在缩放的视图不断重置，
        #   而且 30 FPS 下重算 box 命中测试纯属浪费。实时画面只需要「铺满显示」。
        self.cam_view = QLabel()
        self.cam_view.setObjectName("CamView")
        self.cam_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cam_view.setMinimumSize(320, 240)
        self.cam_view.setSizePolicy(QSizePolicy.Policy.Ignored,
                                    QSizePolicy.Policy.Ignored)
        self.cam_view.setStyleSheet(
            f"background:{style.VIEW_BG}; color:{style.FG_MUTED}; "
            f"border:1px solid {style.BORDER}; border-radius:6px;"
        )
        self.cam_view.setVisible(False)
        layout.addWidget(self.cam_view, 1)

        # 参数条
        param = QFrame()
        param.setObjectName("Card")
        param.setFixedHeight(52)
        pl = QHBoxLayout(param)
        pl.setContentsMargins(12, 8, 12, 8)
        pl.setSpacing(14)

        pl.addWidget(self._param_label("置信度阈值"))
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.01, 0.99)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.25)
        self.spin_conf.setDecimals(2)
        self.spin_conf.setFixedWidth(78)
        self.spin_conf.setToolTip(
            "低于该置信度的检测框被丢弃，默认 0.25\n\n"
            "注意：调到 0.75 以上几乎检不出任何缺陷，会表现为「全部合格」。\n"
            "滚轮不会改动此值，需点击后用上下键或直接输入。"
        )
        self._disable_wheel(self.spin_conf)
        self.spin_conf.valueChanged.connect(self._on_param_changed)
        pl.addWidget(self.spin_conf)

        pl.addWidget(self._param_label("NMS IoU"))
        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.05, 0.95)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setValue(0.45)
        self.spin_iou.setDecimals(2)
        self.spin_iou.setFixedWidth(78)
        self.spin_iou.setToolTip("重叠框合并阈值，越小合并越激进，默认 0.45")
        self._disable_wheel(self.spin_iou)
        self.spin_iou.valueChanged.connect(self._on_param_changed)
        pl.addWidget(self.spin_iou)

        pl.addWidget(self._param_label("推理后端"))
        self.combo_provider = QComboBox()
        self.combo_provider.addItems(["自动 (优先 GPU)", "CUDA (GPU)", "CPU"])
        self.combo_provider.setFixedWidth(140)
        self.combo_provider.setEnabled(False)
        self.combo_provider.setToolTip("切换后端需重新加载模型")
        pl.addWidget(self.combo_provider)

        self.chk_scratch_boost = QCheckBox("细划痕增强")
        self.chk_scratch_boost.setChecked(True)
        self.chk_scratch_boost.setToolTip(
            "对整板大图启用切块检测，专门补检细划痕。\n"
            "\n"
            "为什么需要：模型训练用的都是 300×300 近景图，划痕在图中占比大；\n"
            "整板照片视野更远，同一条划痕缩到很小，整图推理会漏检。\n"
            "勾选后把图切成 2×2 / 3×3 / 4×4 小块分别推理，等价于「凑近看」。\n"
            "\n"
            "实测（整板大图，整图推理 vs 切块）：\n"
            "  11.png  0.037 → 0.708\n"
            "  12.png  0.095 → 0.802\n"
            "  13.png  0.000 → 0.551\n"
            "\n"
            "同一处划痕只显示置信度最高的一个框，避免同一片划痕被画成好几个框。\n"
            "\n"
            "代价：单张耗时约 ×20（约 0.4 秒），只对划痕类生效，其他类别结果不变。\n"
            "说明：这是推理端的补救，模型本身仍偏好大框；根治需重标并重训。"
        )
        self.chk_scratch_boost.toggled.connect(self._on_param_changed)
        pl.addWidget(self.chk_scratch_boost)

        pl.addStretch(1)

        self.btn_detect_one = QPushButton("检测当前")
        self.btn_detect_one.setObjectName("Primary")
        self.btn_detect_one.setEnabled(False)
        self.btn_detect_one.clicked.connect(self._on_detect_current)
        pl.addWidget(self.btn_detect_one)

        self.lbl_param_hint = QLabel("改动参数会影响下一次检测，已出结果不重算")
        self.lbl_param_hint.setObjectName("Muted")
        pl.addWidget(self.lbl_param_hint)

        layout.addWidget(param)
        return panel

    def _param_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("Secondary")
        return label

    @staticmethod
    def _disable_wheel(spin: QDoubleSpinBox) -> None:
        """禁止鼠标滚轮改动数值，必须聚焦后才响应。

        ========== 为什么必须禁 ==========
            QDoubleSpinBox 默认「鼠标悬停即响应滚轮」。质检员把鼠标从左栏移到
            「检测当前」按钮时，只要指针途经参数条，一个滚轮刻度就是
            ±1 个 step（0.05）。连着滑几下，置信度就从 0.25 悄悄升到 0.9。

            实测后果（本项目 cell_*.png 五张）：
                conf=0.25 → 检出 1~3 个
                conf=0.75 → 全部 0 个
                conf=0.99 → 全部 0 个
            而「0 检出」在界面上等价于「合格 — 未检出缺陷」，
            于是整批图都显示正常，用户完全看不出是参数被动了。

            这种「值悄悄变了」的 bug 最难排查：界面没有任何异常提示，
            重开软件又恢复默认——症状表现得像「软件时好时坏」。

        解法：把 focusPolicy 设为 StrongFocus（点击后才拿焦点），
        并装事件过滤器吞掉滚轮事件。数值仍可用上下键/直接输入修改，
        只是不再被「路过」改掉。
        """
        spin.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        spin.installEventFilter(_WheelGuard(spin))

    # -- 右栏：结果表格 ---------------------------------------------------
    def _build_right_panel(self) -> QWidget:
        panel = QFrame()
        # 与左栏一致：浅灰底，和中间白色预览区形成对比
        panel.setObjectName("PanelGray")
        panel.setMinimumWidth(340)
        panel.setMaximumWidth(560)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        label = QLabel("检测结果")
        label.setObjectName("SectionTitle")
        header.addWidget(label)
        header.addStretch(1)
        self.lbl_detect_count = QLabel("—")
        self.lbl_detect_count.setObjectName("Muted")
        header.addWidget(self.lbl_detect_count)
        layout.addLayout(header)

        # 结论卡
        self.frame_verdict = QFrame()
        self.frame_verdict.setObjectName("Card")
        vl = QVBoxLayout(self.frame_verdict)
        vl.setContentsMargins(12, 10, 12, 10)
        vl.setSpacing(4)

        self.lbl_verdict = QLabel("等待检测")
        f = QFont()
        f.setPointSize(12)
        f.setBold(True)
        self.lbl_verdict.setFont(f)
        self.lbl_verdict.setObjectName("Secondary")
        vl.addWidget(self.lbl_verdict)

        self.lbl_verdict_detail = QLabel("导入模型并选择图像后开始")
        self.lbl_verdict_detail.setObjectName("Muted")
        self.lbl_verdict_detail.setWordWrap(True)
        vl.addWidget(self.lbl_verdict_detail)
        layout.addWidget(self.frame_verdict)

        # 类别分布
        self.lbl_class_dist = QLabel("")
        self.lbl_class_dist.setObjectName("Muted")
        self.lbl_class_dist.setWordWrap(True)
        self.lbl_class_dist.setVisible(False)
        layout.addWidget(self.lbl_class_dist)

        self.table = QTableWidget(0, len(RESULT_COLUMNS))
        self.table.setHorizontalHeaderLabels(RESULT_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.itemSelectionChanged.connect(self._on_table_selection)

        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header_view.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header_view.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header_view.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header_view.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 34)
        self.table.setColumnWidth(1, 74)
        self.table.setColumnWidth(2, 64)
        self.table.setColumnWidth(3, 92)
        layout.addWidget(self.table, 1)

        # 耗时明细
        self.lbl_timing = QLabel("")
        self.lbl_timing.setObjectName("Muted")
        self.lbl_timing.setWordWrap(True)
        layout.addWidget(self.lbl_timing)

        return panel

    def _build_statusbar(self) -> None:
        bar = QStatusBar()
        self.setStatusBar(bar)

        self.lbl_model_status = QLabel("模型未加载")
        self.lbl_model_status.setObjectName("Muted")
        bar.addWidget(self.lbl_model_status)

        bar.addPermanentWidget(self._separator())

        self.lbl_provider = QLabel("—")
        self.lbl_provider.setObjectName("Muted")
        bar.addPermanentWidget(self.lbl_provider)

        bar.addPermanentWidget(self._separator())

        self.lbl_zoom = QLabel("—")
        self.lbl_zoom.setObjectName("Muted")
        bar.addPermanentWidget(self.lbl_zoom)

        bar.addPermanentWidget(self._separator())

        self.progress = QProgressBar()
        self.progress.setFixedWidth(180)
        self.progress.setVisible(False)
        bar.addPermanentWidget(self.progress)

    def _separator(self) -> QLabel:
        sep = QLabel("·")
        sep.setObjectName("Muted")
        return sep

    def _build_actions(self) -> None:
        act_import = QAction("导入 ONNX 模型", self)
        act_import.setShortcut(QKeySequence("Ctrl+O"))
        act_import.triggered.connect(self._on_import_model)

        act_open = QAction("打开图片", self)
        act_open.setShortcut(QKeySequence("Ctrl+Shift+O"))
        act_open.triggered.connect(self._on_open_images)

        act_folder = QAction("打开文件夹", self)
        act_folder.setShortcut(QKeySequence("Ctrl+D"))
        act_folder.triggered.connect(self._on_open_folder)

        act_detect = QAction("检测当前", self)
        act_detect.setShortcut(QKeySequence("Ctrl+Return"))
        act_detect.triggered.connect(self._on_detect_current)

        act_all = QAction("检测全部", self)
        act_all.setShortcut(QKeySequence("Ctrl+Shift+Return"))
        act_all.triggered.connect(self._on_detect_all)

        act_export = QAction("导出报表", self)
        act_export.setShortcut(QKeySequence("Ctrl+S"))
        act_export.triggered.connect(self._on_export)

        act_quit = QAction("退出", self)
        act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        act_quit.triggered.connect(self.close)

        for act in (act_import, act_open, act_folder, act_detect, act_all, act_export, act_quit):
            self.addAction(act)

        file_menu = self.menuBar().addMenu("文件")
        file_menu.addAction(act_import)
        file_menu.addSeparator()
        file_menu.addAction(act_open)
        file_menu.addAction(act_folder)
        file_menu.addSeparator()
        file_menu.addAction(act_export)
        file_menu.addSeparator()
        file_menu.addAction(act_quit)

        run_menu = self.menuBar().addMenu("检测")
        run_menu.addAction(act_detect)
        run_menu.addAction(act_all)

        view_menu = self.menuBar().addMenu("视图")
        view_menu.addAction("适应窗口", self.viewer.fit_to_window, QKeySequence("Ctrl+0"))
        view_menu.addAction("实际大小 1:1", self.viewer.reset_zoom, QKeySequence("Ctrl+1"))

    # ==================================================================
    # 模型加载
    # ==================================================================
    def _auto_load_default_model(self) -> None:
        if DEFAULT_ONNX.exists():
            self._load_model(DEFAULT_ONNX)
        else:
            self._set_status("未找到默认模型，请点击「导入 ONNX 模型」")

    def _on_import_model(self) -> None:
        start_dir = str(DEFAULT_ONNX.parent if DEFAULT_ONNX.parent.exists() else PROJECT)
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 ONNX 模型", start_dir, "ONNX 模型 (*.onnx);;所有文件 (*)"
        )
        if not path:
            return
        self._load_model(Path(path))

    def _load_model(self, onnx_path: Path) -> None:
        if self._batch_worker and self._batch_worker.isRunning():
            QMessageBox.warning(self, "正在检测", "请等待当前批量检测结束或先停止。")
            return

        provider = self._provider_key()
        self.btn_import_model.setEnabled(False)
        self.btn_detect_one.setEnabled(False)
        self.btn_detect_all.setEnabled(False)
        self._set_status(f"正在加载模型 {onnx_path.name} …")

        worker = ModelLoadWorker(onnx_path, DEFAULT_YAML if DEFAULT_YAML.exists() else None, provider, self)
        worker.attach(self._detector)
        worker.loaded.connect(self._on_model_loaded)
        worker.failed.connect(self._on_model_failed)
        worker.finished.connect(self._on_model_worker_finished)
        self._load_worker = worker
        worker.start()

        self._start_camera_probe()

    def _on_model_loaded(self, info) -> None:
        provider_short = {
            "CUDAExecutionProvider": "CUDA (GPU)",
            "CPUExecutionProvider": "CPU",
            "TensorrtExecutionProvider": "TensorRT",
        }.get(info.provider, info.provider)

        self.lbl_model_status.setText(
            f"{info.path.name}  ·  {info.num_classes} 类  ·  {info.imgsz}×{info.imgsz}  ·  "
            f"{info.file_size_mb:.1f} MB"
        )
        self.lbl_provider.setText(f"后端 {provider_short}")
        self.combo_provider.setEnabled(True)
        self.btn_import_model.setEnabled(True)
        self._refresh_action_buttons()
        self._set_status(
            f"模型已就绪（加载 {info.load_ms:.0f} ms）"
        )
        # 模型加载是启动阶段最慢的一步（约 3 秒），必须留痕：
        # 用户报「启动到一半就没了」时，靠这条日志才能判断卡在哪一阶段。
        from application.crashlog import log

        log(
            f"模型就绪: {info.path.name}  provider={provider_short}  "
            f"{info.num_classes} 类  imgsz={info.imgsz}  "
            f"{info.file_size_mb:.1f} MB  加载 {info.load_ms:.0f} ms"
        )

    def _refresh_action_buttons(self) -> None:
        """统一维护「哪些操作当前可用」，避免各处漏改导致按钮状态错乱。

        典型问题：模型加载期间导入了图片，加载完成时若只启用「导入」，
        「检测」按钮会一直是灰的，用户会以为程序坏了。
        """
        has_model = self._detector.is_ready
        has_images = bool(self._images)
        busy = bool(self._batch_worker and self._batch_worker.isRunning())

        self.btn_detect_one.setEnabled(has_model and has_images and not busy)
        self.btn_detect_all.setEnabled(has_model and has_images and not busy)
        self.btn_export.setEnabled(bool(self._results))
        self.btn_open_images.setEnabled(not busy)
        # 摄像头：只要模型就绪就能用（不依赖是否导入图片）。
        # 批次进行中暂不允许开摄像头 —— 两者抢 GPU 会让批量和实时都变慢。
        self.btn_camera.setEnabled(has_model and not busy)
        self.btn_open_folder.setEnabled(not busy)
        self.btn_import_model.setEnabled(not busy or not self._load_worker)


    def _on_model_failed(self, message: str) -> None:
        from application.crashlog import log

        log(f"模型加载失败: {message}")
        self._refresh_action_buttons()
        self._set_status("模型加载失败")
        QMessageBox.critical(
            self,
            "模型加载失败",
            f"无法加载该 ONNX 模型：\n\n{message}\n\n"
            "常见原因：\n"
            "· 文件不是有效的 ONNX 模型\n"
            "· 模型输入不是 [1,3,H,W] 四维图像张量\n"
            "· onnxruntime 版本与模型 opset 不兼容",
        )

    def _on_cameras_found(self, cams: list) -> None:
        """接收启动时枚举到的摄像头列表。

        为什么不在这里弹窗提示「找到 N 个摄像头」：
            用户此刻的注意力在「软件能不能用」，摄像头数量与他当下的目标无关。
            静默记进缓存即可，等他要开摄像头时自然用得上。
        """
        if cams:
            self._cam_devices = list(cams)

    def _start_camera_probe(self) -> None:
        """启动时在后台线程枚举摄像头，结果填入缓存。

        意义：probe_cameras() 实测 1.5 秒。若等到用户点「摄像头」才做，
        这 1.5 秒就是他盯着黑屏干等的时间；放在启动阶段做，
        他本来就在等模型加载，感知为零。

        线程对象存进 self 并在 finished 时清空：
        QThread 在运行中被 Python 回收会直接 abort（不只是报错，是整个进程消失），
        这是本软件历史上「闪退」的已知成因之一，必须持有引用。
        """
        worker = CameraProbeWorker(parent=self)
        worker.found.connect(self._on_cameras_found)
        worker.finished.connect(self._on_camera_probe_finished)
        self._cam_probe_worker = worker
        worker.start()

    def _on_camera_probe_finished(self) -> None:
        self._cam_probe_worker = None

    def _on_model_worker_finished(self) -> None:
        self._load_worker = None

    def _provider_key(self) -> str:
        text = self.combo_provider.currentText()
        if text.startswith("CUDA"):
            return "cuda"
        if text.startswith("CPU"):
            return "cpu"
        return "auto"

    # ==================================================================
    # 图像导入
    # ==================================================================
    def _on_open_images(self) -> None:
        filters = "图片 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;所有文件 (*)"
        paths, _ = QFileDialog.getOpenFileNames(self, "选择图片", str(PROJECT), filters)
        if not paths:
            return
        self._add_images([Path(p) for p in paths])

    def _on_open_folder(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "选择图片文件夹", str(PROJECT))
        if not directory:
            return
        found = collect_images(Path(directory))
        if not found:
            QMessageBox.information(
                self, "没有找到图片", f"该目录下没有可识别的图片文件（{directory}）"
            )
            return
        self._add_images(found)

    def _add_images(self, paths: list[Path]) -> None:
        existing = {str(p.resolve()) for p in self._images}
        added = 0
        for path in paths:
            key = str(path.resolve())
            if key in existing:
                continue
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            self._images.append(path)
            existing.add(key)
            item = QListWidgetItem(path.name)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(str(path))
            self.image_list.addItem(item)
            added += 1

        if added:
            self.lbl_image_count.setText(f"{len(self._images)} 张")
            self._refresh_action_buttons()
            if self.image_list.currentRow() < 0:
                self.image_list.setCurrentRow(0)
            self._set_status(f"已导入 {added} 张，共 {len(self._images)} 张")
            self._warn_if_too_many_large_images()

    def _warn_if_too_many_large_images(self) -> None:
        """导入大量高分辨率图时提前预警。

        内存估算依据：渲染图是 H×W×3 字节；批量阶段不生成渲染图，
        但用户逐张点开时每张会生成一份（缓存上限 MAX_CACHED_RENDERS）。
        真正的风险是「文件尺寸大 + 数量多」导致界面卡顿甚至内存吃紧。
        """
        if len(self._images) < 50:
            return
        total_mb = 0.0
        for path in self._images:
            try:
                total_mb += path.stat().st_size / 1024**2
            except OSError:
                continue
        if total_mb > 1500:
            QMessageBox.information(
                self,
                "图片较多",
                f"本次导入了 {len(self._images)} 张图片，合计约 "
                f"{total_mb / 1024:.1f} GB。\n\n"
                "程序已按需加载（不会一次性全部读入内存），但仍建议：\n"
                "· 分批检测，每批 100~200 张\n"
                "· 若图片分辨率超过 2000×2000，可先缩小再检测",
            )

    def _on_clear_list(self) -> None:
        if self._batch_worker and self._batch_worker.isRunning():
            QMessageBox.warning(self, "正在检测", "请先停止当前批量检测。")
            return
        self._images.clear()
        self._results.clear()
        self._current = None
        self.image_list.clear()
        self.viewer.clear()
        self._clear_table()
        self.lbl_image_count.setText("0 张")
        self.lbl_current_image.setText("未选择图像")
        self._refresh_action_buttons()
        self.btn_detect_all.setEnabled(False)
        self.frame_batch.setVisible(False)
        self._reset_verdict()
        self._set_status("已清空")

    def _on_list_context_menu(self, pos) -> None:
        item = self.image_list.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        act_detect = menu.addAction("检测这一张")
        act_remove = menu.addAction("从列表移除")
        menu.addSeparator()
        act_clear = menu.addAction("清空列表")
        chosen = menu.exec(self.image_list.mapToGlobal(pos))

        if chosen == act_detect:
            self.image_list.setCurrentRow(self.image_list.row(item))
            self._on_detect_current()
        elif chosen == act_remove:
            row = self.image_list.row(item)
            path = str(Path(item.data(Qt.ItemDataRole.UserRole)))
            self.image_list.takeItem(row)
            self._images = [p for p in self._images if str(p.resolve()) != str(Path(path).resolve())]
            self._results.pop(path, None)
            self.lbl_image_count.setText(f"{len(self._images)} 张")
            if not self._images:
                self.viewer.clear()
                self._clear_table()
                self._reset_verdict()
            self._refresh_action_buttons()
        elif chosen == act_clear:
            self._on_clear_list()

    # ==================================================================
    # 图像选择与显示
    # ==================================================================
    def _on_image_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._images):
            return
        path = self._images[row]
        key = str(path)
        self.lbl_current_image.setText(f"{path.name}    {path.parent}")

        result = self._results.get(key)
        if result is not None:
            self._show_result(result)
        else:
            self._show_preview_only(path)
            self._reset_verdict()
            self._clear_table()
            self.viewer.set_detections([])

    def _show_preview_only(self, path: Path) -> None:
        from PySide6.QtGui import QImage

        image = QImage(str(path))
        if image.isNull():
            # 中文/全角路径下 QImage 可能失败，退回 cv2 解码
            from detection.predict_onnx import imread_unicode

            arr = imread_unicode(path)
            if arr is not None:
                image = bgr_to_qimage(arr)
        self.viewer.set_image(image if not image.isNull() else None)

    def _show_result(self, result: DetectResult) -> None:
        # 记录查看顺序，供渲染图缓存淘汰使用
        key = str(result.image_path)
        if key in self._recent:
            self._recent.remove(key)
        self._recent.append(key)
        if len(self._recent) > 64:
            del self._recent[: len(self._recent) - 64]

        # 渲染图可能已被释放（批量后只缓存最近几张），此时按需重算一张。
        if result.rendered_bgr is None:
            self._rehydrate_render(result)

        if result.rendered_bgr is not None:
            image = bgr_to_qimage(result.rendered_bgr)
        elif result.image_bgr is not None:
            image = bgr_to_qimage(result.image_bgr)
        else:
            original = result.reload_original()
            image = bgr_to_qimage(original) if original is not None else None
            del original

        self.viewer.set_image(image, keep_view=True)
        self.viewer.set_detections(result.detections)
        self._current = result
        self._fill_table(result)
        self._update_verdict(result)
        self._trim_render_cache(keep=result)

    def _rehydrate_render(self, result: DetectResult) -> None:
        """重新生成被释放的渲染图。

        代价约等于一次绘制（几毫秒），远低于重跑推理。
        这样既能把内存压在低位，又不影响用户来回翻看。
        """
        original = result.reload_original()
        if original is None:
            return
        from detection.predict_onnx import draw_detections

        result.rendered_bgr = draw_detections(original, result.detections)
        del original

    def _trim_render_cache(self, keep: DetectResult | None = None) -> None:
        """只保留最近查看的若干张渲染图，其余释放。

        这是控制内存的核心：不释放的话，478 张 300×300 约 124 MB 尚可接受，
        但 4000×3000 的工业相机图会是 16 GB —— 内存耗尽后进程被系统直接杀掉，
        表现为无任何报错的「闪退」（pythonw 下连堆栈都没有）。

        保留最近查看的 MAX_CACHED_RENDERS 张，而不是按图片顺序，
        因为用户来回翻看时命中的是「最近几眼」的那几张。
        """
        candidates = [
            r for r in self._results.values() if r is not keep and r.rendered_bgr is not None
        ]
        # 配额是「含当前查看那张在内共 MAX_CACHED_RENDERS 张」，
        # keep 若确实持有渲染图就占掉一个名额，否则不占。
        budget = MAX_CACHED_RENDERS
        if keep is not None and keep.rendered_bgr is not None:
            budget -= 1
        if len(candidates) <= budget:
            return
        # 用「最近查看顺序」排序：_recent 记录被查看过的 key，越靠后越新
        def recency(result: DetectResult) -> int:
            key = str(result.image_path)
            try:
                return self._recent.index(key)
            except ValueError:
                return -1

        candidates.sort(key=recency)
        # 保留最新的几张，释放更早的
        for result in candidates[: len(candidates) - budget]:
            result.release_render()


    # ==================================================================
    # 检测
    # ==================================================================
    def _on_detect_current(self) -> None:
        row = self.image_list.currentRow()
        if row < 0 or row >= len(self._images):
            self._set_status("请先选择一张图片")
            return
        if not self._detector.is_ready:
            self._set_status("模型尚未加载")
            return

        path = self._images[row]
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = self._detector.detect(
                path,
                conf=self.spin_conf.value(),
                iou=self.spin_iou.value(),
                render=True,
                tile=self.chk_scratch_boost.isChecked(),
                tile_grid=0,          # 0 = 自适应：2x2 与 3x3 各试一遍取优
                tile_classes=("scratch",),
            )
        except MemoryError:
            QMessageBox.critical(
                self,
                "内存不足",
                f"处理这张图片时内存不足：\n{path.name}\n\n"
                "图片尺寸可能过大。建议：\n"
                "· 先把图片缩小到 2000×2000 以内\n"
                "· 或分批处理，避免一次导入上百张高分辨率图",
            )
            return
        except Exception as exc:
            from application.crashlog import log_exception

            log_exception(f"单张检测失败: {path}")
            QMessageBox.critical(self, "检测失败", f"{type(exc).__name__}: {exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()

        if result is None:
            QMessageBox.warning(self, "无法读取", f"图片无法解码：\n{path}")
            return

        self._results[str(path)] = result
        self._show_result(result)
        self._update_list_item(row, result)
        self._refresh_action_buttons()
        self._refresh_batch_stats()
        extra = ""
        if result.tiled:
            extra = f"（细划痕增强：{result.tile_count} 个切块）"
        self._set_status(
            f"{path.name}：检出 {result.count} 个目标，推理 {result.infer_ms:.2f} ms{extra}"
        )

    def _on_detect_all(self) -> None:
        if not self._detector.is_ready:
            self._set_status("模型尚未加载")
            return
        if not self._images:
            self._set_status("没有待检图像")
            return
        if self._batch_worker and self._batch_worker.isRunning():
            return

        self._clear_table()
        self._reset_verdict()
        self.progress.setRange(0, len(self._images))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.btn_detect_all.setEnabled(False)
        self.btn_detect_one.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_import_model.setEnabled(False)

        worker = BatchWorker(
            self._detector,
            list(self._images),
            self.spin_conf.value(),
            self.spin_iou.value(),
            render=False,     # 批量阶段不生成渲染图，点开时再按需生成
            tile=self.chk_scratch_boost.isChecked(),
            parent=self,
        )
        worker.progress.connect(self._on_batch_progress)
        worker.one_done.connect(self._on_batch_one)
        worker.one_failed.connect(self._on_batch_failed)
        worker.finished_all.connect(self._on_batch_finished)
        worker.cancelled.connect(self._on_batch_cancelled)
        worker.finished.connect(self._on_batch_worker_done)
        self._batch_worker = worker
        worker.start()
        self._set_status(f"开始批量检测 {len(self._images)} 张 …")

    def _on_stop_batch(self) -> None:
        if self._batch_worker and self._batch_worker.isRunning():
            self._batch_worker.stop()
            self.btn_stop.setEnabled(False)
            self._set_status("正在停止 …")

    def _on_batch_progress(self, done: int, total: int) -> None:
        self.progress.setValue(done)
        if done % 5 == 0 or done == total:
            self._set_status(f"检测中 {done}/{total}")

    def _on_batch_one(self, result: DetectResult) -> None:
        self._results[str(result.image_path)] = result
        row = self._row_of(result.image_path)
        if row >= 0:
            self._update_list_item(row, result)
        # 批量过程中持续压缩渲染图缓存，避免「边检边涨」把内存推爆
        if len(self._results) % 10 == 0:
            self._trim_render_cache(keep=self._current)

    def _on_batch_failed(self, path: str, message: str) -> None:
        row = self._row_of(Path(path))
        if row >= 0:
            item = self.image_list.item(row)
            if item:
                item.setForeground(QColor(style.DANGER))
                item.setToolTip(f"{path}\n{message}")

    def _on_batch_finished(self, ok: int, fail: int, elapsed_ms: float) -> None:
        self.progress.setVisible(False)
        self.btn_stop.setEnabled(False)
        self._refresh_batch_stats()
        self._refresh_action_buttons()

        avg = elapsed_ms / max(1, ok + fail)
        msg = f"完成：{ok} 张成功"
        if fail:
            msg += f"，{fail} 张失败"
        msg += f"，总耗时 {elapsed_ms / 1000:.1f} s，平均 {avg:.0f} ms/张"
        self._set_status(msg)

        # 自动跳到第一张不合格的，方便直接看问题
        for row, path in enumerate(self._images):
            result = self._results.get(str(path))
            if result is not None and not result.is_qualified:
                self.image_list.setCurrentRow(row)
                break
        else:
            if self._images:
                self.image_list.setCurrentRow(0)

    def _on_batch_cancelled(self, processed: int) -> None:
        self.progress.setVisible(False)
        self.btn_stop.setEnabled(False)
        self._refresh_batch_stats()
        self._refresh_action_buttons()
        self._set_status(f"已停止，处理了 {processed} 张")

    def _on_batch_worker_done(self) -> None:
        self._batch_worker = None
        self._refresh_action_buttons()

    def _row_of(self, path: Path) -> int:
        try:
            target = str(path.resolve())
        except OSError:
            target = str(path)
        for row, p in enumerate(self._images):
            try:
                if str(p.resolve()) == target:
                    return row
            except OSError:
                if str(p) == target:
                    return row
        return -1

    def _update_list_item(self, row: int, result: DetectResult) -> None:
        item = self.image_list.item(row)
        if item is None:
            return
        if result.is_qualified:
            item.setForeground(QColor(style.OK))
            suffix = "合格"
        else:
            item.setForeground(QColor(style.DANGER))
            suffix = f"{result.count} 处缺陷"
        item.setText(f"{result.image_path.name}    [{suffix}]")

    # ==================================================================
    # 结果表格与结论
    # ==================================================================
    def _clear_table(self) -> None:
        self.table.setRowCount(0)
        self.lbl_detect_count.setText("—")
        self.lbl_timing.setText("")
        self.lbl_class_dist.setVisible(False)

    def _fill_table(self, result: DetectResult) -> None:
        dets = result.detections
        self.table.setRowCount(len(dets))
        self.lbl_detect_count.setText(f"{len(dets)} 个目标")

        for row, det in enumerate(dets):
            idx_item = QTableWidgetItem(str(row + 1))
            idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            idx_item.setForeground(QColor(style.FG_MUTED))
            self.table.setItem(row, 0, idx_item)

            name_item = QTableWidgetItem(det["class_cn"])
            # 表格文字在浅色底上，必须用压暗后的那套颜色（for_text=True），
            # 画框用的亮色在这里对比度不足 2:1，几乎看不见
            r, g, b = color_for_class(det["class"], for_text=True)
            name_item.setForeground(QColor(r, g, b))
            self.table.setItem(row, 1, name_item)

            conf_item = QTableWidgetItem(f"{det['conf']:.3f}")
            conf_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row, 2, conf_item)

            size_item = QTableWidgetItem(f"{det['width']:.0f} × {det['height']:.0f}")
            size_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            size_item.setForeground(QColor(style.FG_SECONDARY))
            self.table.setItem(row, 3, size_item)

            box = det["box"]
            box_item = QTableWidgetItem(
                f"{box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f}"
            )
            box_item.setForeground(QColor(style.FG_SECONDARY))
            self.table.setItem(row, 4, box_item)

        total_ms = result.preprocess_ms + result.infer_ms + result.postprocess_ms
        self.lbl_timing.setText(
            f"预处理 {result.preprocess_ms:.1f} ms  ·  推理 {result.infer_ms:.1f} ms  ·  "
            f"后处理 {result.postprocess_ms:.1f} ms  ·  合计 {total_ms:.1f} ms"
        )

        summary = result.class_summary()
        if summary:
            parts = [f"{name} × {count}" for name, count in summary.items()]
            self.lbl_class_dist.setText("类别分布：" + "，".join(parts))
            self.lbl_class_dist.setVisible(True)
        else:
            self.lbl_class_dist.setVisible(False)

    def _reset_verdict(self) -> None:
        self.lbl_verdict.setText("等待检测")
        self.lbl_verdict.setObjectName("Secondary")
        self.lbl_verdict_detail.setText("导入模型并选择图像后开始")
        self._restyle(self.lbl_verdict)

    def _update_verdict(self, result: DetectResult) -> None:
        if result.is_qualified:
            self.lbl_verdict.setText("合格 — 未检出缺陷")
            self.lbl_verdict.setObjectName("StatusOk")
            self.lbl_verdict_detail.setText(
                f"{result.width} × {result.height} px，置信度阈值 {self.spin_conf.value():.2f} 下无目标"
            )
        else:
            self.lbl_verdict.setText(f"不合格 — 检出 {result.count} 处缺陷")
            self.lbl_verdict.setObjectName("StatusBad")
            summary = result.class_summary()
            parts = [f"{name} {count} 处" for name, count in summary.items()]
            top = result.detections[0]
            self.lbl_verdict_detail.setText(
                "，".join(parts) + f"；最高置信度 {top['conf']:.3f}（{top['class_cn']}）"
            )
        self._restyle(self.lbl_verdict)

    def _restyle(self, widget: QWidget) -> None:
        """objectName 变了要重新套样式表，否则颜色不刷新。"""
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _refresh_batch_stats(self) -> None:
        if not self._results:
            self.frame_batch.setVisible(False)
            return
        total = len(self._results)
        ok = sum(1 for r in self._results.values() if r.is_qualified)
        ng = total - ok
        self.frame_batch.setVisible(True)
        self.lbl_batch_total._value_label.setText(str(total))   # type: ignore[attr-defined]
        self.lbl_batch_ok._value_label.setText(str(ok))         # type: ignore[attr-defined]
        self.lbl_batch_ng._value_label.setText(str(ng))         # type: ignore[attr-defined]
        self.lbl_batch_ok._value_label.setStyleSheet(f"color: {style.OK};")     # type: ignore[attr-defined]
        self.lbl_batch_ng._value_label.setStyleSheet(f"color: {style.DANGER};") # type: ignore[attr-defined]

    # ==================================================================
    # 交互联动
    # ==================================================================
    def _on_table_selection(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            self.viewer.set_highlight(-1)
            return
        self.viewer.set_highlight(rows[0].row())

    def _on_box_clicked(self, index: int) -> None:
        if 0 <= index < self.table.rowCount():
            self.table.selectRow(index)
            self.table.scrollToItem(self.table.item(index, 0))

    def _on_toggle_boxes(self, state: int) -> None:
        self.viewer.set_show_boxes(bool(state))

    def _on_toggle_labels(self, state: int) -> None:
        self.viewer.set_show_labels(bool(state))

    def _on_param_changed(self) -> None:
        self.lbl_param_hint.setText(
            f"当前阈值 conf={self.spin_conf.value():.2f} / iou={self.spin_iou.value():.2f}"
            "（影响下一次检测）"
        )
        # 摄像头运行中改阈值即时生效，不用重启 —— 实时调试参数时这很关键，
        # 否则调一次就要停一次摄像头，根本没法看效果。
        if self._cam_worker is not None and self._cam_active:
            self._cam_worker.set_thresholds(
                self.spin_conf.value(), self.spin_iou.value()
            )

    # ==================================================================
    # 摄像头实时检测
    # ==================================================================
    def _on_toggle_camera(self) -> None:
        if self._cam_active:
            self._stop_camera()
        else:
            self._start_camera()

    def _on_camera_menu(self, pos) -> None:
        """右键选择摄像头设备。

        为什么把「选设备」藏进右键而不是做成下拉框：
            多数用户只有 1 个摄像头，下拉框常驻会白占工具栏空间；
            而枚举设备有约 1.5 秒延迟（逐个试开索引），不适合放进主流程。
            右键菜单是「需要时才付出代价」的合适位置。

        菜单里额外提供「重新扫描」：
            缓存了设备列表之后，用户插上新摄像头时看不到它 ——
            必须给一个明确的刷新入口，否则用户会以为软件不支持外接设备。
        """
        if self._cam_active:
            QMessageBox.information(
                self, "正在使用摄像头",
                "请先停止当前摄像头，再切换设备。"
            )
            return

        cams = self._cam_devices
        if not cams:
            cams = probe_cameras()
            self._cam_devices = cams

        menu = QMenu(self)
        if cams:
            for c in cams:
                act = menu.addAction(
                    f"摄像头 {c['index']}（{c['width']}×{c['height']}）"
                )
                act.setCheckable(True)
                act.setChecked(c["index"] == self._cam_index)
                # 用默认参数固化 index，避免闭包晚绑定导致每个菜单项都指向最后一个
                act.triggered.connect(
                    lambda _checked=False, idx=c["index"]: self._select_camera(idx)
                )
            menu.addSeparator()
        else:
            menu.addAction("未找到摄像头").setEnabled(False)

        act_rescan = menu.addAction("重新扫描设备")
        act_rescan.triggered.connect(self._rescan_cameras)

        menu.exec(self.btn_camera.mapToGlobal(pos))

    def _rescan_cameras(self) -> None:
        """强制重新枚举设备（用于插拔摄像头之后）。

        枚举本身要 1.5 秒且是同步的，所以先把提示写进状态栏 ——
        否则用户点完菜单什么都没发生，会重复点。
        """
        self._set_status("正在扫描摄像头…")
        QApplication.processEvents()   # 让上面那句提示先真正画出来
        cams = probe_cameras()
        self._cam_devices = cams
        if not cams:
            QMessageBox.warning(
                self, "未找到摄像头",
                "没有检测到可用摄像头。\n\n"
                "请检查：\n"
                "  · 摄像头是否已连接并启用\n"
                "  · 是否被微信 / 腾讯会议 / 浏览器等程序占用\n"
                "  · Windows 设置 → 隐私 → 摄像头，是否允许桌面应用访问"
            )
            self._set_status("未找到摄像头")
            return
        self._set_status(
            f"找到 {len(cams)} 个摄像头：" +
            "、".join(f"#{c['index']} {c['width']}×{c['height']}" for c in cams)
        )

    def _select_camera(self, index: int) -> None:
        self._cam_index = index
        self._set_status(f"已选择摄像头 {index}")

    def _on_flip_changed(self, _index: int) -> None:
        """下拉框切翻转方向：记录状态，摄像头在跑就立即生效。

        摄像头没开时只记录，启动时一并传进去 ——
        先选方向再开、或开着调，两种顺序都成立。
        """
        key = self.cmb_flip.currentData()
        if not key:
            return
        self._cam_flip = key
        label = FLIP_MODES.get(key, key)

        if self._cam_worker is not None and self._cam_active:
            self._cam_worker.set_flip(key)
            self._set_status(f"画面已切换为「{label}」")
        else:
            self._set_status(f"翻转方式设为「{label}」，开摄像头后生效")

    def _start_camera(self) -> None:
        if not self._detector.is_ready:
            QMessageBox.information(
                self, "模型未就绪",
                "请先导入 ONNX 模型（或把 best.onnx 放到 models/ 目录）再使用摄像头。"
            )
            self.btn_camera.setChecked(False)
            return

        # 上一个摄像头还在释放中（cap.release() 约 0.8 秒）。
        # 此时设备被占用，强行打开必然失败，且报错信息（"设备被占用"）
        # 会误导用户以为摄像头有问题。明确告知正在释放即可。
        if self._cam_releasing and self._cam_worker is not None:
            self._set_status("摄像头正在释放，请稍候 1 秒再试")
            self.btn_camera.setChecked(False)
            return

        if self._batch_worker is not None and self._batch_worker.isRunning():
            QMessageBox.information(
                self, "批次进行中",
                "正在批量检测，请先等待完成或点「停止」再开启摄像头。\n\n"
                "原因：批量与实时同时跑会争抢 GPU，两边都变慢。"
            )
            self.btn_camera.setChecked(False)
            return

        # 设备枚举必须先做，但没必要每次都做。
        #
        # 实测 probe_cameras() 需要约 1.5 秒（逐个试开索引 0~5，其中 5 个必然失败），
        # 而它是同步执行的 —— 这 1.5 秒里界面完全冻结，用户看到的是「点了没反应」。
        # 加上后台线程打开设备的 0.9 秒 + CUDA 首次推理预热 0.4 秒，
        # 从点击到出现画面合计约 3.3 秒，观感很差。
        #
        # 首次枚举不可避免（必须知道有没有摄像头），但之后应当复用：
        # 用户选中过的设备索引已经记在 self._cam_index 里，
        # 只要它还能打开，就没有重新枚举的理由。
        # 只有两种情况才重新枚举：从未枚举过、或上次打开失败（设备可能被拔掉/新增）。
        if not self._cam_devices:
            cams = probe_cameras()
            self._cam_devices = cams
        else:
            cams = self._cam_devices

        if not cams:
            QMessageBox.warning(
                self, "未找到摄像头",
                "没有检测到可用摄像头。\n\n"
                "请检查：\n"
                "  · 摄像头是否已连接并启用\n"
                "  · 是否被微信 / 腾讯会议 / 浏览器等程序占用\n"
                "  · Windows 设置 → 隐私 → 摄像头，是否允许桌面应用访问"
            )
            self.btn_camera.setChecked(False)
            return

        # 优先用用户在右键菜单里选定的设备；若那个索引已不存在（比如拔掉了），
        # 退回列表里的第一个并提示，而不是直接报错 —— 设备插拔很常见。
        cam = next((c for c in cams if c["index"] == self._cam_index), None)
        if cam is None:
            cam = cams[0]
            if self._cam_index != cam["index"]:
                self._set_status(
                    f"摄像头 {self._cam_index} 不可用，已改用摄像头 {cam['index']}"
                )
            self._cam_index = cam["index"]

        self._cam_frame_count = 0
        worker = CameraWorker(
            self._detector,
            camera_index=cam["index"],
            width=1280, height=720,
            conf=self.spin_conf.value(),
            iou=self.spin_iou.value(),
            # 沿用上次调好的方向：驱动给镜像的设备重开时不必每次重调
            flip_mode=self._cam_flip,
        )
        worker.frame_ready.connect(self._on_cam_frame)
        worker.stats.connect(self._on_cam_stats)
        worker.failed.connect(self._on_cam_failed)
        worker.opened.connect(self._on_cam_opened)
        worker.closed.connect(self._on_cam_closed)
        self._cam_worker = worker
        self._cam_active = True

        # 切到摄像头视图
        self.viewer.setVisible(False)
        self.cam_view.setVisible(True)
        self.cam_view.setText("正在打开摄像头…")
        self.lbl_current_image.setText("摄像头实时预览（整图推理，未启用细划痕增强）")

        self.btn_camera.setText("停止摄像头")
        self.btn_camera.setChecked(True)
        self.btn_snapshot.setVisible(True)
        # 翻转控件与抓拍按钮同时出现：两者都只在摄像头运行时才有意义，
        # 同步显隐，工具栏不会东一块西一块地跳。
        self.cmb_flip.setVisible(True)
        self._cam_releasing = False
        self._cam_release_timer.start()
        worker.start()

    def _stop_camera(self) -> None:
        """停止摄像头。

        ========== 为什么不在主线程 wait() ==========
        实测数据（DSHOW + 1280×720）：
            cap.release()                                   796 ms
            _stop_camera() 同步执行总耗时（含 wait）          729 ms

        也就是说，如果原地 wait(4000)，用户点「停止」后界面会僵住 0.7~0.8 秒，
        期间点击无响应、窗口无法拖动 —— 这在实测中被明确观察到。

        更根本的原因：release() 的 0.8 秒是驱动内部关闭管线的时间，
        它不依赖我们的线程，我们只能等它，但**不必让界面陪着它等**。

        ========== 现在的做法 ==========
            1. 立刻改界面（切回静态视图、按钮恢复、清空画面）—— 0 ms
            2. 通知线程退出，设备由线程自己的 finally 释放 —— 不阻塞
            3. 线程真正结束后（closed 信号）才把引用清空

        ========== 代价（必须如实写明）==========
        设备在 release() 完成前（约 0.8 秒）仍被占用。
        如果用户在这 0.8 秒内立刻再点「摄像头」，会打不开并报「设备被占用」。
        这是有意的取舍：让 99% 的操作（点停止就走）立即响应，
        代价是极端操作（0.8 秒内连续点两次）偶尔要重试一次。
        用 _cam_releasing 标志在界面上给出提示，而不是静默失败。
        """
        self._cam_active = False

        # ---- 1. 先改界面（用户立刻看到反馈）----
        self.btn_camera.setText("摄像头")
        self.btn_camera.setChecked(False)
        self.btn_snapshot.setVisible(False)
        self.cmb_flip.setVisible(False)
        self.cam_view.setVisible(False)
        self.viewer.setVisible(True)
        self.cam_view.clear()
        self.lbl_current_image.setText("未选择图像")

        # ---- 2. 通知线程退出，不等它 ----
        worker = self._cam_worker
        if worker is not None:
            worker.stop()
            # 不在主线程 wait()。线程会在自己的 run() 结尾执行 cap.release()
            # 然后 emit closed，由 _on_cam_closed 做收尾。
            self._cam_releasing = True
            self.lbl_model_status.setText("正在释放摄像头…")
        else:
            self._cam_releasing = False

    def _on_cam_release_check(self) -> None:
        """定时检查释放是否完成，完成后清引用。

        为什么用定时器而不是 wait()：
            见 _stop_camera 的说明 —— 需要「等」，但不能让界面陪着等。
            QTimer 每 100 ms 查一次，代价可忽略，且始终保持事件循环畅通。
        """
        worker = self._cam_worker
        if worker is None:
            self._cam_release_timer.stop()
            self._cam_releasing = False
            return
        if worker.isRunning():
            return
        # 线程已退出，设备已在 finally 里 release 完毕
        self._cam_worker = None
        self._cam_releasing = False
        self._cam_release_timer.stop()
        self.lbl_model_status.setText("摄像头已停止")

    def _on_cam_opened(self, width: int, height: int) -> None:
        self._cam_last_shape = (height, width)
        self.lbl_model_status.setText(f"摄像头 {width}×{height}")

    def _on_cam_frame(self, frame) -> None:
        """显示一帧。

        转 QImage 时必须保证数据生命周期：
            bgr_to_qimage 返回的 QImage 若直接引用 numpy 的 buffer，
            numpy 数组被回收后 QImage 会显示花屏或崩溃。
            这里用 copy() 断开引用 —— 一帧 1280×720 约 2.7 MB，
            复制一次约 0.5 ms，换来的是不会随机崩溃，值得。
        """
        self._cam_frame_count += 1
        qimg = bgr_to_qimage(frame)
        if qimg is None:
            return
        pix = QPixmap.fromImage(qimg)
        # 等比缩放到控件尺寸，保持画面不变形
        target = self.cam_view.size()
        if target.width() > 4 and target.height() > 4:
            pix = pix.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        self.cam_view.setPixmap(pix)

    def _on_cam_stats(self, count: int, det_ms: float, fps: float,
                      cap_fps: float = 0.0) -> None:
        """更新状态栏。

        为什么要同时显示检测耗时和采集帧率：
            帧率低有两种完全不同的原因，用户无法区分，但处置方式相反：
              · 检测慢（det_ms 大）-> 软件侧问题，可换后端/降分辨率
              · 相机慢（det_ms 小、处理FPS≈采集FPS）-> 相机/光照/驱动问题，软件无解
            只显示 FPS 会让用户以为「软件卡」；把三个数并列，
            用户能立刻看出「检测只用 15 ms，相机只给 16 帧，软件没拖后腿」。

        为什么低帧率时保留一位小数：
            同一台相机实测会给出 16.7 或 30 FPS（驱动/光照状态不同）。
            取整会把 16.7 显示成 17，看起来像「软件只跑到 17」；
            16.7 能让人想到「这是 1/60 秒一帧」。
        """
        def fmt(v: float) -> str:
            return f"{v:.0f}" if v >= 25 else f"{v:.1f}"

        fps_text = fmt(fps)
        self.lbl_zoom.setText(f"{fps_text} FPS · {det_ms:.0f} ms")

        # 相机上限只在实测到之后才显示（前 1 秒 cap_fps 为 0，无法判断）。
        # 判断口径：处理帧率达到相机采集的 90% 以上，才算「软件没拖后腿」。
        if cap_fps > 0:
            if fps >= cap_fps * 0.9:
                pace = "已跟上相机"
            else:
                pace = "慢于相机"
            camera_note = f" · 相机 {fmt(cap_fps)} FPS（{pace}）"
        else:
            camera_note = ""

        if count:
            self.lbl_model_status.setText(
                f"摄像头实时 · 本轮 {count} 处缺陷{camera_note}"
            )
        else:
            self.lbl_model_status.setText(f"摄像头实时 · 无缺陷{camera_note}")

    def _on_cam_failed(self, message: str) -> None:
        self._cam_active = False
        self._cam_releasing = False
        if self._cam_release_timer is not None:
            self._cam_release_timer.stop()
        self.btn_camera.setText("摄像头")
        self.btn_camera.setChecked(False)
        self.btn_snapshot.setVisible(False)
        self.cmb_flip.setVisible(False)
        self.cam_view.setVisible(False)
        self.viewer.setVisible(True)
        self.lbl_current_image.setText("未选择图像")
        # 打开失败时把设备缓存作废：可能是拔掉了、或换了接口。
        # 下次点「摄像头」会重新枚举，而不是反复拿一个失效的索引去试。
        self._cam_devices = []
        self._cam_worker = None
        QMessageBox.warning(self, "摄像头", message)

    def _on_cam_closed(self) -> None:
        # 线程自然退出（设备掉线或主动停止）后复位按钮状态
        if not self._cam_active:
            self.btn_camera.setText("摄像头")
            self.btn_camera.setChecked(False)

    def _on_snapshot(self) -> None:
        """抓拍当前画面并加入图片列表，供后续精细检测。

        两个关键设计：

        1. 必须取**原始帧**（未画框、未缩放），不能取界面上的 QPixmap。
           界面那份已经缩放到控件尺寸并叠加了检测框 —— 拿它去跑精细检测，
           框本身会被当成图像边缘特征参与推理，等于用一张「已经画了假缺陷」
           的图去检测，结果不可信。

        2. 存成文件再走原有导入流程，而不是直接把数组传给检测器。
           因为结果链路（reload_original、结果表格、导出报表）都以文件路径为键。
           写一个约 0.3 MB 的文件，比改造整条结果链路便宜且可靠得多。
        """
        if not (self._cam_worker is not None and self._cam_active):
            return

        frame = self._cam_worker.last_raw_frame()
        if frame is None:
            self._set_status("当前没有可用画面，请等画面出现后再抓拍")
            return

        out_dir = Path.home() / "Desktop" / "摄像头抓拍"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self._set_status(f"无法创建目录：{exc}")
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        target = out_dir / f"cam_{stamp}.png"

        # 用 imencode + tofile 而不是 cv2.imwrite：后者在含全角括号的路径
        # （如 C:\Users\Admin（无密码）\）下会静默失败返回 False，
        # 这个坑之前排查「1.png 打不开」时已经踩过一次。
        ok, enc = cv2.imencode(".png", frame)
        if not ok:
            self._set_status("抓拍编码失败")
            return
        try:
            enc.tofile(str(target))
        except Exception as exc:
            self._set_status(f"抓拍保存失败：{exc}")
            return
        if not target.exists():
            self._set_status("抓拍保存失败：文件未生成")
            return

        # 走统一的导入路径，而不是自己往列表里塞条目。
        # 踩过的坑：最初手写 self.list_images.addItem(...)，但控件实际叫
        # image_list —— 属性名写错时 PySide 只在信号槽里抛异常，
        # 异常不会传播到调用方，表现为「抓拍看起来成功了但列表没加进去」。
        # 复用 _add_images 顺便拿到去重、计数、按钮刷新、内存预警这些既有逻辑。
        self._add_images([target])

        # 选中刚抓拍的那张，让用户可以直接点「检测当前」
        for row in range(self.image_list.count()):
            it = self.image_list.item(row)
            if it is not None and it.data(Qt.ItemDataRole.UserRole) == str(target):
                self.image_list.setCurrentRow(row)
                break

        self._set_status(
            f"已抓拍 {target.name} → 已加入列表，可点「检测当前」做细划痕增强检测"
        )


    def _on_zoom_changed(self, percent: float) -> None:
        self.lbl_zoom.setText(f"缩放 {percent:.0f}%")

    # ==================================================================
    # 导出
    # ==================================================================
    def _on_export(self) -> None:
        if not self._results:
            self._set_status("还没有可导出的检测结果")
            return

        default_name = f"PCB检测报告_{datetime.now():%Y%m%d_%H%M%S}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出检测报表", str(PROJECT / default_name), "CSV 表格 (*.csv);;JSON 明细 (*.json)"
        )
        if not path:
            return

        target = Path(path)
        try:
            if target.suffix.lower() == ".json":
                self._export_json(target)
            else:
                if target.suffix.lower() != ".csv":
                    target = target.with_suffix(".csv")
                self._export_csv(target)
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", f"无法写入文件：\n{exc}")
            return

        self._set_status(f"已导出 {target.name}")
        QMessageBox.information(self, "导出完成", f"报表已保存到：\n{target}")

    def _export_csv(self, target: Path) -> None:
        # utf-8-sig 让 Excel 正确识别中文，否则双击打开是乱码
        with target.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "图片", "判定", "缺陷数", "序号", "缺陷类别", "类别(英文)",
                "置信度", "x1", "y1", "x2", "y2", "宽", "高", "推理ms",
            ])
            for image_path in self._images:
                result = self._results.get(str(image_path))
                if result is None:
                    continue
                verdict = "合格" if result.is_qualified else "不合格"
                if not result.detections:
                    writer.writerow([
                        result.image_path.name, verdict, 0, "", "", "",
                        "", "", "", "", "", "", "", f"{result.infer_ms:.2f}",
                    ])
                    continue
                for order, det in enumerate(result.detections, 1):
                    box = det["box"]
                    writer.writerow([
                        result.image_path.name, verdict, result.count, order,
                        det["class_cn"], det["class"], f"{det['conf']:.4f}",
                        box[0], box[1], box[2], box[3], det["width"], det["height"],
                        f"{result.infer_ms:.2f}",
                    ])

    def _export_json(self, target: Path) -> None:
        records = []
        for image_path in self._images:
            result = self._results.get(str(image_path))
            if result is None:
                continue
            records.append({
                "image": result.image_path.name,
                "path": str(result.image_path),
                "width": result.width,
                "height": result.height,
                "verdict": "合格" if result.is_qualified else "不合格",
                "count": result.count,
                "infer_ms": round(result.infer_ms, 2),
                "preprocess_ms": round(result.preprocess_ms, 2),
                "postprocess_ms": round(result.postprocess_ms, 2),
                "detections": result.detections,
            })

        info = self._detector.info
        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "model": str(info.path) if info else "",
            "provider": info.provider if info else "",
            "imgsz": info.imgsz if info else 0,
            "conf": self.spin_conf.value(),
            "iou": self.spin_iou.value(),
            "total_images": len(records),
            "total_detections": sum(r["count"] for r in records),
            "records": records,
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # ==================================================================
    # 杂项
    # ==================================================================
    def _set_status(self, text: str) -> None:
        self.statusBar().showMessage(text, 6000)

    def closeEvent(self, event) -> None:  # noqa: N802
        # 关键：批量线程还在跑时，如果直接让窗口销毁，QThread 对象会在运行时被析构，
        # Qt 会 abort 整个进程（"QThread: Destroyed while thread is still running"）。
        # 这是真实的闪退成因之一，必须坚决等线程真正结束。
        if self._batch_worker is not None and self._batch_worker.isRunning():
            reply = QMessageBox.question(
                self, "正在检测", "批量检测尚未完成，确定退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

            self._batch_worker.stop()
            # 先给 5 秒优雅退出；不成就强制终止并 disconnect，
            # 保证绝不会带着运行中的线程进入析构。
            if not self._batch_worker.wait(5000):
                from application.crashlog import log

                log("批量线程未在 5 秒内退出，强制终止")
                self._batch_worker.terminate()
                self._batch_worker.wait(2000)

        if self._load_worker is not None and self._load_worker.isRunning():
            # 模型加载线程持有 CUDA 会话，同样不能让它活过窗口
            self._load_worker.wait(3000)

        # 摄像头线程：必须在窗口销毁前停掉并等它走完 finally 里的 cap.release()。
        # 否则会出现两个真实问题：
        #   1. QThread 运行中被析构 -> Qt abort，进程直接消失（无堆栈的「闪退」）
        #   2. 摄像头设备句柄没释放 -> 下次启动软件时摄像头打不开，
        #      用户只能重启电脑才能恢复（这是 USB 摄像头驱动的常见行为）
        if self._cam_worker is not None:
            # 释放轮询定时器必须先停，否则它在窗口析构后仍可能被触发
            if self._cam_release_timer is not None:
                self._cam_release_timer.stop()
            self._cam_worker.stop()
            if not self._cam_worker.wait(4000):
                from application.crashlog import log

                log("摄像头线程未在 4 秒内退出，强制终止")
                # 这里必须 terminate：宁可在退出时冒一次 VideoCapture 状态风险，
                # 也不能让运行中的线程活过窗口析构 —— 后者必然崩溃。
                self._cam_worker.terminate()
                self._cam_worker.wait(2000)
            self._cam_worker = None

        # 启动时的设备枚举线程：它是短任务（1.5 秒），但要覆盖「刚启动就退出」
        # 这种真实操作（用户误点、或启动后立刻关窗口）。
        # 同样不能让它活过窗口析构 —— 原因与上面完全相同。
        if self._cam_probe_worker is not None and self._cam_probe_worker.isRunning():
            self._cam_probe_worker.wait(3000)

        event.accept()

