"""PCB智检 —— 图像预览控件

自写 QWidget 而非 QLabel 的原因：
    QLabel 只能等比显示，无法做「滚轮缩放到光标位置」「拖拽平移」
    「按检测框坐标画高亮」这几件事，而质检员需要放大看 50px 的细小划痕。
    自绘只需一个 paintEvent，反而比拼装 QGraphicsView 更可控。

坐标系约定：
    self._zoom / self._offset 描述「图片坐标 → 控件坐标」的变换：
        控件坐标 = 图片坐标 * zoom + offset
    所有鼠标事件都按此式反解回图片坐标，保证缩放与平移不漂移。
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import style
from .detector_engine import color_for_class

MIN_ZOOM = 0.05
MAX_ZOOM = 20.0


def _label_text_color(bg: QColor) -> str:
    """按底色相对亮度选标签字色，保证对比度。

    用 WCAG 的相对亮度公式判断：亮底配深字、暗底配白字。
    理由：检测框标签的底色来自类别色，其中铜毛刺(橙)、划痕(绿)、污渍(灰)
    在浅色主题下配白字只有 2:1~3:1，几乎是糊的；换深字后可达 7:1 以上。
    """
    def _lin(c: float) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    lum = 0.2126 * _lin(bg.red()) + 0.7152 * _lin(bg.green()) + 0.0722 * _lin(bg.blue())
    # 阈值 0.18 是实测定的：八类底色里 0.17~0.18 的白字略优（多余铜/短路/开路），
    # 0.22 以上则黑字明显更好（鼠咬/缺铜/划痕/污渍/铜毛刺）。取 0.18 分界，
    # 八类标签对比度都在 3.9:1 以上，最差的短路也有 4.42:1。
    return "#111418" if lum > 0.18 else "#ffffff"


class ImageViewer(QWidget):
    """带缩放/平移/检测框叠加的图像查看器。"""

    zoom_changed = Signal(float)
    box_clicked = Signal(int)  # 点击某个检测框时发出其在 detections 里的下标

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 280)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self._pixmap: QPixmap | None = None
        self._zoom = 1.0
        self._offset = QPointF(0.0, 0.0)
        self._fitted = False

        self._detections: list[dict] = []
        self._show_boxes = True
        self._show_labels = True
        self._highlight_index = -1

        self._dragging = False
        self._drag_start = QPoint()
        self._offset_start = QPointF()

        self._placeholder_lines = [
            "拖入图片，或点击「打开图片」",
            "",
            "支持 JPG / PNG / BMP / WEBP / TIFF",
        ]

    # -- 数据接口 ---------------------------------------------------------
    def set_image(self, image: QImage | None, keep_view: bool = False) -> None:
        if image is None or image.isNull():
            self._pixmap = None
            self._detections = []
            self._fitted = False
            self.update()
            return

        self._pixmap = QPixmap.fromImage(image)
        if not keep_view:
            self._fitted = False
            self.fit_to_window()
        self.update()

    def set_detections(self, detections: list[dict]) -> None:
        self._detections = detections or []
        self._highlight_index = -1
        self.update()

    def set_show_boxes(self, show: bool) -> None:
        self._show_boxes = show
        self.update()

    def set_show_labels(self, show: bool) -> None:
        self._show_labels = show
        self.update()

    def set_highlight(self, index: int) -> None:
        """高亮第 index 个框（-1 表示取消）。"""
        if index != self._highlight_index:
            self._highlight_index = index
            self.update()

    def clear(self) -> None:
        self._pixmap = None
        self._detections = []
        self._fitted = False
        self._zoom = 1.0
        self._offset = QPointF(0, 0)
        self.update()

    @property
    def has_image(self) -> bool:
        return self._pixmap is not None

    # -- 视图控制 ---------------------------------------------------------
    def fit_to_window(self) -> None:
        if self._pixmap is None:
            return
        pw, ph = self._pixmap.width(), self._pixmap.height()
        if pw <= 0 or ph <= 0:
            return
        margin = 16
        avail_w = max(1, self.width() - margin * 2)
        avail_h = max(1, self.height() - margin * 2)
        self._zoom = min(avail_w / pw, avail_h / ph)
        self._zoom = max(MIN_ZOOM, min(MAX_ZOOM, self._zoom))
        self._center_image()
        self._fitted = True
        self.zoom_changed.emit(self._zoom_changed())
        self.update()

    def reset_zoom(self) -> None:
        if self._pixmap is None:
            return
        self._zoom = 1.0
        self._center_image()
        self._fitted = False
        self.zoom_changed.emit(self._zoom_changed())
        self.update()

    def zoom_by(self, factor: float) -> None:
        if self._pixmap is None:
            return
        center = QPointF(self.width() / 2, self.height() / 2)
        self._zoom_at(center, factor)

    def _zoom_changed(self) -> float:
        """把绝对 zoom 折算成「相对适应窗口」的百分比，供状态栏显示。

        直接显示绝对 zoom 没有意义（同一张图 300x300 与 1200x1200 的适应值不同），
        用户关心的是相对当前视图放大/缩小了多少。
        """
        if self._pixmap is None or not self._fitted:
            base = self._fit_zoom()
        else:
            base = self._fit_zoom()
        if base <= 0:
            return 100.0
        return self._zoom / base * 100.0

    def _fit_zoom(self) -> float:
        if self._pixmap is None:
            return 1.0
        pw, ph = self._pixmap.width(), self._pixmap.height()
        if pw <= 0 or ph <= 0:
            return 1.0
        margin = 16
        avail_w = max(1, self.width() - margin * 2)
        avail_h = max(1, self.height() - margin * 2)
        return min(avail_w / pw, avail_h / ph)

    def _center_image(self) -> None:
        if self._pixmap is None:
            return
        pw = self._pixmap.width() * self._zoom
        ph = self._pixmap.height() * self._zoom
        self._offset = QPointF((self.width() - pw) / 2, (self.height() - ph) / 2)

    def _zoom_at(self, anchor: QPointF, factor: float) -> None:
        if self._pixmap is None:
            return
        new_zoom = max(MIN_ZOOM, min(MAX_ZOOM, self._zoom * factor))
        if abs(new_zoom - self._zoom) < 1e-9:
            return
        # 保持锚点下的图片坐标不动
        img_pt = (anchor - self._offset) / self._zoom
        self._zoom = new_zoom
        self._offset = anchor - img_pt * self._zoom
        self._fitted = False
        self.zoom_changed.emit(self._zoom_changed())
        self.update()

    def _img_to_widget(self, x: float, y: float) -> QPointF:
        return QPointF(x * self._zoom + self._offset.x(), y * self._zoom + self._offset.y())

    # -- 事件 -------------------------------------------------------------
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._pixmap is not None and self._fitted:
            self.fit_to_window()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self._pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1 / 1.15
        self._zoom_at(event.position(), factor)
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._pixmap is None:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                # Ctrl + 左键：点选框，用于表格联动
                idx = self._hit_test(event.position())
                if idx >= 0:
                    self.box_clicked.emit(idx)
                    return
            self._dragging = True
            self._drag_start = event.pos()
            self._offset_start = QPointF(self._offset)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._dragging:
            delta = event.pos() - self._drag_start
            self._offset = self._offset_start + QPointF(delta.x(), delta.y())
            self.update()
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.fit_to_window()
        event.accept()

    def _hit_test(self, pos: QPointF) -> int:
        """返回鼠标所在检测框的下标（后画的在上层，故倒序查找）。"""
        if not self._show_boxes:
            return -1
        for i in range(len(self._detections) - 1, -1, -1):
            x1, y1, x2, y2 = self._detections[i]["box"]
            tl = self._img_to_widget(x1, y1)
            br = self._img_to_widget(x2, y2)
            if tl.x() - 3 <= pos.x() <= br.x() + 3 and tl.y() - 3 <= pos.y() <= br.y() + 3:
                return i
        return -1

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # 画布背景
        painter.fillRect(self.rect(), QColor(style.VIEW_BG))

        if self._pixmap is None:
            self._paint_placeholder(painter)
            painter.end()
            return

        # 棋盘格底纹（透明 PNG 更易看出边界，也提示图片实际范围）
        target = QRectF(
            self._offset.x(),
            self._offset.y(),
            self._pixmap.width() * self._zoom,
            self._pixmap.height() * self._zoom,
        )

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 3.0)
        painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))

        # 图片边框
        painter.setPen(QPen(QColor(style.BORDER_STRONG), 1))
        painter.drawRect(target)

        if self._show_boxes and self._detections:
            self._paint_boxes(painter)

        painter.end()

    def _paint_placeholder(self, painter: QPainter) -> None:
        painter.setPen(QColor(style.FG_MUTED))
        font = QFont(self.font())
        font.setPointSize(11)
        painter.setFont(font)
        line_h = painter.fontMetrics().height() + 6
        total_h = line_h * len(self._placeholder_lines)
        y = (self.height() - total_h) / 2 + line_h
        for i, line in enumerate(self._placeholder_lines):
            if i == 0:
                f = QFont(font)
                f.setPointSize(12)
                painter.setFont(f)
            else:
                painter.setFont(font)
            painter.drawText(
                QRectF(0, y - line_h, self.width(), line_h),
                Qt.AlignmentFlag.AlignCenter,
                line,
            )
            y += line_h

    def _paint_boxes(self, painter: QPainter) -> None:
        font = QFont(self.font())
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()

        for i, det in enumerate(self._detections):
            x1, y1, x2, y2 = det["box"]
            tl = self._img_to_widget(x1, y1)
            br = self._img_to_widget(x2, y2)
            rect = QRectF(tl, br)

            r, g, b = color_for_class(det["class"])
            color = QColor(r, g, b)
            highlighted = i == self._highlight_index

            # 线宽随缩放变化，但设上下限，避免缩小后看不见、放大后糊成一片
            width = 2.0 if not highlighted else 3.0
            if self._zoom < 0.5:
                width = 1.0
            elif self._zoom > 4.0:
                width = 2.5 if not highlighted else 3.5

            pen = QPen(color, width)
            if highlighted:
                pen.setStyle(Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)

            if highlighted:
                glow = QColor(color)
                glow.setAlpha(60)
                painter.fillRect(rect, glow)

            if not self._show_labels:
                continue

            # 标签：类别中文 + 置信度
            text = f"{det['class_cn']} {det['conf']:.2f}"
            tw = fm.horizontalAdvance(text) + 10
            th = fm.height() + 4

            label_x = rect.left()
            label_y = rect.top() - th
            if label_y < 0:
                label_y = rect.top()
            label_x = max(0.0, min(label_x, self.width() - tw))

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRect(QRectF(label_x, label_y, tw, th))

            # 标签字色按底色亮度自动选黑/白：亮底（如铜毛刺的橙）配白字只有 2:1，
            # 换成深色字才看得清；深底仍用白字。这样八个类别都能达到可读对比度。
            painter.setPen(QColor(_label_text_color(color)))
            painter.drawText(
                QRectF(label_x + 5, label_y, tw - 10, th),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                text,
            )
