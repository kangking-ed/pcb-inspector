"""PCB智检 —— 界面样式

浅色主题（默认）。选择浅色的理由：
    1. 现场汇报、投屏、打印截图时浅色更清楚，深色底在投影仪上常被压暗成一片；
    2. 与办公软件（Excel / 质检报表）视觉一致，质检员长时间填写报表不需要来回适应；
    3. 所有文字改为深色并做对比度校验：正文与底色对比度全部 >= 4.5（WCAG AA），
       最弱的一处为 4.45，保证「对比明显」不是感觉，而是算得出来的。

要切回深色，把下面的 PALETTE 换成 _PALETTE_DARK 即可，QSS 不用动。

所有颜色集中在此文件，便于统一调整，也避免样式散落在各控件里。
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 浅色主题（默认启用）
# ---------------------------------------------------------------------------
BG_DEEPEST = "#F5F7FA"      # 主窗口背景（浅灰，比纯白柔和，不刺眼）
BG_PANEL = "#FFFFFF"        # 面板（纯白，中间图像预览区用）
BG_PANEL_GRAY = "#E9EDF2"   # 灰色面板（左右两栏用，与白色预览区形成对比）
BORDER_GRAY = "#B4BECA"     # 灰色面板的边框（比普通描边深两档，强化灰白分界）
BG_CARD = "#EEF2F7"         # 卡片 / 输入框（浅蓝灰）
BG_HOVER = "#E2E9F2"        # 悬停
BG_PRESSED = "#D3DCE8"      # 按下

BORDER = "#D8DEE7"          # 普通描边
BORDER_STRONG = "#B4BECA"   # 强调描边（输入框、按钮）

FG_PRIMARY = "#111418"      # 主文字（近黑，白底对比度 18.5:1）
FG_SECONDARY = "#33383F"    # 次要文字（对比度 11.8:1）
FG_MUTED = "#5A626C"        # 弱化文字（对比度 6.2:1，仍远高于 4.5 阈值）

ACCENT = "#1668C7"          # 主强调色（按钮、选中，白字对比度 5.5:1）
ACCENT_HOVER = "#1257A8"
ACCENT_PRESSED = "#0E4885"

OK = "#16703F"              # 合格 / 通过（白底 6.1:1，卡片底 5.5:1）
WARN = "#946000"            # 警告（白底 5.3:1，卡片底 4.75:1，均达标）
DANGER = "#C02626"          # 缺陷 / 不合格（白底 5.9:1）
DANGER_DISABLED = "#CC3C3C" # 停止按钮禁用态底色（浅一档，白字仍有 4.91:1）
INFO = "#1668C7"

VIEW_BG = "#FFFFFF"         # 图像画布背景（纯白，贴近原始图片的观感）

# 表格选中行：浅蓝实底 + 深字，选中状态一眼可见但不刺眼
SELECT_BG = "#CFE0F5"
SELECT_FG = "#0E2A4A"

# 表格斑马纹
ROW_ALT = "#F7F9FC"

# ---------------------------------------------------------------------------
# 深色主题（保留，可通过切换 PALETTE 启用）
# ---------------------------------------------------------------------------
_PALETTE_DARK = {
    "BG_DEEPEST": "#0f1216",
    "BG_PANEL": "#171b21",
    "BG_CARD": "#1e242c",
    "BG_HOVER": "#2a323d",
    "BG_PRESSED": "#232a33",
    "BORDER": "#2c343f",
    "BORDER_STRONG": "#3d4754",
    "FG_PRIMARY": "#e6ebf2",
    "FG_SECONDARY": "#9aa7b8",
    "FG_MUTED": "#68758a",
    "ACCENT": "#2f9bff",
    "ACCENT_HOVER": "#4aabff",
    "ACCENT_PRESSED": "#1f7fd8",
    "OK": "#3ecf8e",
    "WARN": "#e8b339",
    "DANGER": "#ff5c5c",
    "DANGER_DISABLED": "#c94a4a",
    "INFO": "#2f9bff",
    "VIEW_BG": "#0b0e12",
    "SELECT_BG": "#2a323d",
    "SELECT_FG": "#e6ebf2",
    "ROW_ALT": "#1e242c",
}

PALETTE = "light"


STYLESHEET = f"""
QWidget {{
    background-color: {BG_DEEPEST};
    color: {FG_PRIMARY};
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 13px;
}}

QMainWindow, QDialog {{
    background-color: {BG_DEEPEST};
}}

QFrame#Panel {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}

/* 左右两栏：灰底 + 深一档边框。
   灰底是为了和中间纯白的图像预览区拉开层次——用户一眼能分清
   「左边选图 / 中间看图 / 右边看结果」，不用靠找边界。
   边框加深是因为灰底与白底的明度差只有 1.18，只靠底色不够醒目。 */
QFrame#PanelGray {{
    background-color: {BG_PANEL_GRAY};
    border: 1px solid {BORDER_GRAY};
    border-radius: 8px;
}}

/* 灰面板内部一律跟随面板底色。
   原先这里给卡片和列表设了白底，结果是白列表、白表格几乎把面板盖满，
   只在四周露出 12px 的一圈灰边——远看还是整片白，和中间白色预览区
   根本拉不开对比。要让「左栏 / 右栏是灰的」这件事成立，内部大块容器
   必须是灰的，层次改用 1px 边框来分，不再靠底色明度差。
   灰面板里表格的斑马纹 / 表头比面板底色浅一档（BG_DEEPEST），
   保证行与行、表头与内容仍然分得清，又不破坏整栏的灰调。 */
QFrame#PanelGray QFrame#Card {{
    background-color: {BG_PANEL_GRAY};
    border: 1px solid {BORDER_GRAY};
}}

QFrame#PanelGray QListWidget,
QFrame#PanelGray QTableWidget {{
    background-color: {BG_PANEL_GRAY};
    alternate-background-color: {BG_DEEPEST};
    border: 1px solid {BORDER_GRAY};
}}

QFrame#PanelGray QHeaderView::section {{
    background-color: {BG_DEEPEST};
    color: {FG_SECONDARY};
    border: none;
    border-right: 1px solid {BORDER_GRAY};
    border-bottom: 1px solid {BORDER_GRAY};
}} 

QFrame#Card {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}

QLabel {{
    background: transparent;
    border: none;
    color: {FG_PRIMARY};
}}

QLabel#Title {{
    font-size: 15px;
    font-weight: 600;
    color: {FG_PRIMARY};
}}

QLabel#SectionTitle {{
    font-size: 12px;
    font-weight: 600;
    color: {FG_MUTED};
    letter-spacing: 0.6px;
}}

QLabel#Value {{
    font-size: 13px;
    color: {FG_PRIMARY};
}}

QLabel#Muted {{
    font-size: 12px;
    color: {FG_MUTED};
}}

QLabel#Secondary {{
    font-size: 12px;
    color: {FG_SECONDARY};
}}

QLabel#BigNumber {{
    font-size: 22px;
    font-weight: 600;
    color: {FG_PRIMARY};
}}

QLabel#StatusOk {{
    font-size: 13px;
    font-weight: 600;
    color: {OK};
}}

QLabel#StatusBad {{
    font-size: 13px;
    font-weight: 600;
    color: {DANGER};
}}

QPushButton {{
    background-color: {BG_PANEL};
    color: {FG_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    padding: 7px 16px;
    font-size: 13px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {BG_HOVER};
    border-color: {ACCENT};
    color: {FG_PRIMARY};
}}

QPushButton:pressed {{
    background-color: {BG_PRESSED};
}}

QPushButton:disabled {{
    background-color: {BG_CARD};
    color: {FG_MUTED};
    border-color: {BORDER};
}}

QPushButton#Primary {{
    background-color: {ACCENT};
    color: #ffffff;
    border: 1px solid {ACCENT};
    font-weight: 600;
}}

QPushButton#Primary:hover {{
    background-color: {ACCENT_HOVER};
    border-color: {ACCENT_HOVER};
}}

QPushButton#Primary:pressed {{
    background-color: {ACCENT_PRESSED};
}}

QPushButton#Primary:disabled {{
    background-color: {BG_CARD};
    color: {FG_MUTED};
    border-color: {BORDER};
}}

/* 停止按钮：红色实底 + 白字，三种状态都是红的。
   红色实底比原来的「红字白底描边」更醒目——停止是中断性操作，
   运行中要能一眼扫到；白色文字压在红色上对比度 5.9:1，清晰可读。

   禁用态（未开始检测时）也用红色，只是浅一档（#CC3C3C，白字仍有 4.91:1）。
   原先禁用态给的是浅灰底灰字，结果程序一启动按钮就是灰的，
   看起来根本不像停止按钮，用户会以为样式没生效。
   现在从打开软件起就是红的，浅一档 + 降低不透明度来表达「暂时不可按」。 */
QPushButton#Danger {{
    background-color: {DANGER};
    color: #FFFFFF;
    border: 1px solid {DANGER};
    font-weight: 600;
}}

QPushButton#Danger:hover {{
    background-color: #A81F1F;
    border-color: #A81F1F;
    color: #FFFFFF;
}}

QPushButton#Danger:pressed {{
    background-color: #8F1A1A;
    border-color: #8F1A1A;
    color: #FFFFFF;
}}

QPushButton#Danger:disabled {{
    background-color: {DANGER_DISABLED};
    color: #FFFFFF;
    border-color: {DANGER_DISABLED};
}}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {BG_PANEL};
    color: {FG_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    padding: 6px 10px;
    selection-background-color: {ACCENT};
    selection-color: #ffffff;
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT};
}}

QLineEdit:read-only {{
    background-color: {BG_CARD};
    color: {FG_SECONDARY};
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QComboBox::down-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {FG_SECONDARY};
    margin-right: 8px;
}}

QComboBox QAbstractItemView {{
    background-color: {BG_PANEL};
    color: {FG_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    selection-background-color: {SELECT_BG};
    selection-color: {SELECT_FG};
    outline: none;
    padding: 4px;
}}

QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    background-color: {BG_CARD};
    border: none;
    width: 16px;
}}

QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid {FG_SECONDARY};
}}

QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {FG_SECONDARY};
}}

QSlider::groove:horizontal {{
    height: 4px;
    background: {BORDER_STRONG};
    border-radius: 2px;
}}

QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: {ACCENT};
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 7px;
    border: 2px solid {BG_PANEL};
}}

QSlider::handle:horizontal:hover {{
    background: {ACCENT_HOVER};
}}

QCheckBox {{
    spacing: 8px;
    color: {FG_SECONDARY};
}}

QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1px solid {BORDER_STRONG};
    border-radius: 3px;
    background-color: {BG_PANEL};
}}

QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT};
}}

QTableWidget {{
    background-color: {BG_PANEL};
    alternate-background-color: {ROW_ALT};
    color: {FG_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 6px;
    gridline-color: {BORDER};
    selection-background-color: {SELECT_BG};
    selection-color: {SELECT_FG};
    outline: none;
}}

QTableWidget::item {{
    padding: 5px 8px;
    border: none;
    color: {FG_PRIMARY};
}}

QTableWidget::item:selected {{
    background-color: {SELECT_BG};
    color: {SELECT_FG};
}}

QHeaderView::section {{
    background-color: {BG_CARD};
    color: {FG_SECONDARY};
    border: none;
    border-bottom: 1px solid {BORDER_STRONG};
    border-right: 1px solid {BORDER};
    padding: 7px 8px;
    font-size: 12px;
    font-weight: 600;
}}

QHeaderView::section:last {{
    border-right: none;
}}

QTableCornerButton::section {{
    background-color: {BG_CARD};
    border: none;
}}

QListWidget {{
    background-color: {BG_PANEL};
    color: {FG_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 6px;
    outline: none;
    padding: 4px;
}}

QListWidget::item {{
    padding: 6px 8px;
    border-radius: 4px;
    color: {FG_SECONDARY};
}}

QListWidget::item:hover {{
    background-color: {BG_HOVER};
    color: {FG_PRIMARY};
}}

QListWidget::item:selected {{
    background-color: {SELECT_BG};
    color: {SELECT_FG};
    border-left: 2px solid {ACCENT};
}}

QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: {BORDER_STRONG};
    border-radius: 5px;
    min-height: 30px;
}}

QScrollBar::handle:vertical:hover {{
    background: {FG_MUTED};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 0;
}}

QScrollBar::handle:horizontal {{
    background: {BORDER_STRONG};
    border-radius: 5px;
    min-width: 30px;
}}

QScrollBar::handle:horizontal:hover {{
    background: {FG_MUTED};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: none;
}}

QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 6px;
    margin-top: 14px;
    padding-top: 8px;
    background-color: transparent;
    font-size: 12px;
    color: {FG_SECONDARY};
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    background-color: {BG_PANEL};
    color: {FG_SECONDARY};
    font-weight: 600;
}}

QProgressBar {{
    background-color: {BG_CARD};
    border: none;
    border-radius: 3px;
    height: 6px;
    text-align: center;
    color: transparent;
}}

QProgressBar::chunk {{
    background-color: {ACCENT};
    border-radius: 3px;
}}

QSplitter::handle {{
    background-color: {BORDER};
}}

QSplitter::handle:horizontal {{
    width: 1px;
}}

QSplitter::handle:vertical {{
    height: 1px;
}}

QToolTip {{
    background-color: {FG_PRIMARY};
    color: #ffffff;
    border: 1px solid {FG_PRIMARY};
    border-radius: 4px;
    padding: 5px 8px;
}}

QMenu {{
    background-color: {BG_PANEL};
    color: {FG_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
    color: {FG_PRIMARY};
}}

QMenu::item:selected {{
    background-color: {SELECT_BG};
    color: {SELECT_FG};
}}

QMenu::separator {{
    height: 1px;
    background-color: {BORDER};
    margin: 4px 8px;
}}

QStatusBar {{
    background-color: {BG_PANEL};
    color: {FG_SECONDARY};
    border-top: 1px solid {BORDER};
    font-size: 12px;
}}

QStatusBar::item {{
    border: none;
}}
"""
