"""PCB智检 —— 程序入口

运行（源码态）：
    D:\\PCB-ZhiJian\\.venv\\Scripts\\pythonw.exe application\\main.py     # 无控制台窗口
    D:\\PCB-ZhiJian\\.venv\\Scripts\\python.exe  application\\main.py     # 调试看报错

运行（打包态）：
    双击 PCB智检.exe

崩溃排查：
    运行日志在 exe 同级的 logs\\app_YYYYMMDD.log。
    pythonw / 打包 exe 都没有控制台，任何异常都靠这里的日志落地。
"""

from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap_path() -> None:
    """让源码态能用 `from application.xxx import`。

    打包态（sys.frozen）不需要也不能做这一步：
    PyInstaller 已经把模块编进 exe，__file__ 指向 _MEIPASS 临时目录，
    再插进 sys.path 只会造成导入歧义。
    """
    if getattr(sys, "frozen", False):
        return
    project = Path(__file__).resolve().parent.parent
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))


_bootstrap_path()


def _apply_window_icon(app) -> None:
    """给整个应用设置窗口图标（任务栏 + 标题栏 + Alt-Tab）。

    为什么要单独做且要兜底：
        打包后图标资源在 _MEIPASS 里，用 resources 目录定位；
        源码态在项目 assets 下。任一路径取不到时不能让启动失败 ——
        图标缺失只是不好看，闪退是不可接受的功能缺陷。
    """
    from PySide6.QtGui import QIcon

    from application.crashlog import RESOURCE, log

    for name in ("app.ico", "assets/app.ico"):
        p = RESOURCE / name
        if p.exists():
            icon = QIcon(str(p))
            if not icon.isNull():
                app.setWindowIcon(icon)
                log(f"窗口图标已加载: {p}")
                return
    log("[警告] 未找到图标文件，使用默认图标")


def _selftest() -> int:
    """命令行自检：绕过界面直接走检测内核，用于区分「打包坏了」和「界面传参错了」。

    用法：PCB智检.exe --selftest [图片路径 ...]
    不给图片时自动用 datasets/PCB-IND/YOLO/images/test 下前 8 张。
    结果同时写到日志，双击启动失败的用户也能据此排查。
    """
    import json
    import sys
    from pathlib import Path as _P

    from application.crashlog import PROJECT, log
    from application.detector_engine import Detector

    onnx = PROJECT / "models" / "best.onnx"
    print(f"[selftest] PROJECT = {PROJECT}")
    print(f"[selftest] ONNX    = {onnx}  exists={onnx.exists()}")
    log(f"[selftest] PROJECT={PROJECT} ONNX={onnx} exists={onnx.exists()}")

    det = Detector()
    info = det.load(onnx)
    print(f"[selftest] provider={info.provider} imgsz={info.imgsz} 类数={info.num_classes}")
    log(f"[selftest] provider={info.provider} imgsz={info.imgsz} classes={info.num_classes}")
    det.warmup()

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        imgs = [_P(a) for a in args]
    else:
        # 按顺序找可用的示例图目录。
        # 为什么要多个候选：
        #   完整数据集里是 datasets/PCB-IND/YOLO/images/test；
        #   但发给别人的精简版只带 datasets/示例图片（省 50MB）。
        #   原来只认第一个路径，精简版自检会「找到 0 张图 -> 检出 0 个」，
        #   被误判成「推理坏了」。实测就是这个坑。
        roots = [
            PROJECT / "datasets" / "PCB-IND" / "YOLO" / "images" / "test",
            PROJECT / "datasets" / "示例图片",
        ]
        imgs = []
        for root in roots:
            if root.is_dir():
                imgs = sorted(root.glob("*.jpg")) + sorted(root.glob("*.png"))
                if imgs:
                    break
        imgs = imgs[:8]
        if not imgs:
            print("[selftest] 找不到示例图片，无法验证推理")
            print(f"[selftest] 已尝试: {[str(r) for r in roots]}")
            return 2

    print(f"\n{'图片':<24}{'检出':<6}{'置信度/类别'}")
    print("-" * 70)
    total = 0
    for p in imgs:
        r = det.detect(p, tile=False)
        total += r.count
        detail = ", ".join(f"{d['class_cn']}:{d['conf']:.3f}" for d in r.detections[:5])
        print(f"{p.name:<24}{r.count:<6}{detail}")
        log(f"[selftest] {p.name} -> {r.count} 个  {detail}")
    print(f"\n合计检出 {total} 个")
    print(json.dumps({"total": total, "images": len(imgs)}, ensure_ascii=False))
    log(f"[selftest] 合计 {total} 个 / {len(imgs)} 张")
    return 0


def main() -> int:
    # 日志必须先于一切建立：无控制台时，
    # 早期失败（如依赖缺失）若无日志就完全没有线索。
    from application.crashlog import install_excepthook, log, setup_logging

    log_path = setup_logging()
    install_excepthook()

    if "--selftest" in sys.argv:
        from application.crashlog import log as _log

        try:
            return _selftest()
        except Exception as exc:
            import traceback

            _log("[selftest] 失败:\n" + traceback.format_exc())
            print(f"[selftest] 失败: {type(exc).__name__}: {exc}")
            return 1

    log("正在导入 Qt …")
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    # 高分屏缩放：Qt6 默认已启用，这里显式设置圆角像素图以让图标/圆角不锯齿
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)
    app.setApplicationName("PCB智检")
    app.setApplicationDisplayName("PCB智检 — 印刷电路板表面缺陷检测")
    app.setOrganizationName("PCB-ZhiJian")

    _apply_window_icon(app)

    font = QFont("Microsoft YaHei UI", 9)
    app.setFont(font)

    from application.style import STYLESHEET

    app.setStyleSheet(STYLESHEET)
    log("Qt 初始化完成")

    from application.main_window import MainWindow

    window = MainWindow()
    window.show()
    log(f"窗口已显示，日志: {log_path}")

    code = app.exec()
    log(f"事件循环退出，退出码 {code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
