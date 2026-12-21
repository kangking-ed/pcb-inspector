"""PCB智检 —— 崩溃与运行日志

为什么需要这个模块：
    pythonw.exe（双击启动时用的就是它）的 sys.stdout / sys.stderr 都是 None。
    一旦发生未捕获异常，Python 想把堆栈写出去，结果 write 到 None 上再次报错，
    整个进程静默消失 —— 用户看到的就是「闪退」，没有任何提示、没有日志。
    这是最难排查的失败模式。

本模块做三件事：
    1. 把 stdout / stderr 重定向到 logs/app.log，使任何输出都有落点
    2. 安装 sys.excepthook，把未捕获异常写进日志并弹窗告知
    3. 安装 faulthandler，即使发生 C 层崩溃（段错误、Qt abort）也能留下堆栈

日志按日期分文件，自动清理 7 天前的旧文件，避免无限增长。
"""

from __future__ import annotations

import faulthandler
import io
import os
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path


def _user_dir() -> Path:
    """运行数据目录（日志、报表、模型都落在这里）。

    为什么不能直接用 __file__：
        PyInstaller 打包后 __file__ 指向的是 %TEMP%\\_MEIxxxx 临时解包目录，
        进程退出就被删。日志写在那里等于没写 —— 用户报「闪退」时
        我们连日志都找不到，这个模块存在的意义就丢了。

        所以：打包态（sys.frozen）用 exe 所在目录，源码态用项目根目录。
        exe 所在目录是用户能看见、能发给我们检查的位置。
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _resource_dir() -> Path:
    """只读资源目录（图标等随包分发的文件）。

    打包后资源在 _MEIPASS 里（PyInstaller 的 --add-data 落到顶层），
    源码态就是项目根目录。
    """
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


PROJECT = _user_dir()
RESOURCE = _resource_dir()
LOG_DIR = PROJECT / "logs"
KEEP_DAYS = 7

_log_file = None


def _cleanup_old_logs() -> None:
    """删除超过 KEEP_DAYS 的日志，防止长期使用后日志目录膨胀。"""
    if not LOG_DIR.exists():
        return
    cutoff = datetime.now() - timedelta(days=KEEP_DAYS)
    for path in LOG_DIR.glob("app_*.log"):
        try:
            if datetime.fromtimestamp(path.stat().st_mtime) < cutoff:
                path.unlink()
        except OSError:
            pass


def setup_logging() -> Path | None:
    """建立日志文件并接管 stdout / stderr。返回日志路径。"""
    global _log_file

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        _cleanup_old_logs()
        log_path = LOG_DIR / f"app_{datetime.now():%Y%m%d}.log"
        _log_file = log_path.open("a", encoding="utf-8", buffering=1)
    except OSError:
        return None

    header = (
        f"\n{'=' * 70}\n"
        f"启动 {datetime.now():%Y-%m-%d %H:%M:%S}  "
        f"PID={os.getpid()}  Python={sys.version.split()[0]}\n"
        f"{'=' * 70}\n"
    )
    _log_file.write(header)

    # pythonw 下 sys.stdout / sys.stderr 为 None，直接替换会导致后续 print 崩溃。
    # 用一个同时写入日志的包装器接管，保证任何输出都有落点。
    class _Tee(io.TextIOBase):
        def __init__(self, target):
            self._target = target

        def write(self, text):  # type: ignore[override]
            try:
                self._target.write(text)
                self._target.flush()
            except Exception:
                pass
            return len(text)

        def flush(self):  # type: ignore[override]
            try:
                self._target.flush()
            except Exception:
                pass

        def isatty(self):  # type: ignore[override]
            return False

    tee = _Tee(_log_file)
    sys.stdout = tee
    sys.stderr = tee

    # faulthandler 能捕获 C 层崩溃（段错误、Qt 内部 abort），
    # 这类崩溃 Python 的异常钩子完全看不到。
    try:
        faulthandler.enable(file=_log_file, all_threads=True)
    except Exception:
        pass

    return log_path


def install_excepthook() -> None:
    """安装全局异常钩子。

    PySide6 6.x 中，槽函数里未捕获的异常默认会走 sys.excepthook 后终止进程。
    这里既写日志，也弹窗告知用户，避免「点了按钮，程序没了」。
    """

    def handler(exc_type, exc_value, exc_tb):
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            if _log_file is not None:
                _log_file.write(f"\n[{stamp}] 未捕获异常:\n{text}\n")
                _log_file.flush()
        except Exception:
            pass

        # 控制台也打印一份（用 python.exe 调试时能看到）
        try:
            sys.__stderr__.write(text)
        except Exception:
            pass

        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            if QApplication.instance() is not None:
                QMessageBox.critical(
                    None,
                    "程序遇到错误",
                    f"{exc_type.__name__}: {exc_value}\n\n"
                    f"详细信息已写入日志：\n{LOG_DIR}\n\n"
                    "程序会尽量继续运行，但建议保存结果后重启。",
                )
        except Exception:
            pass

    sys.excepthook = handler


def log(message: str) -> None:
    """写一条带时间戳的运行记录。"""
    stamp = datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] {message}"
    try:
        if _log_file is not None:
            _log_file.write(line + "\n")
            _log_file.flush()
        elif sys.__stderr__ is not None:
            sys.__stderr__.write(line + "\n")
    except Exception:
        pass


def log_exception(context: str = "") -> None:
    """记录当前异常的完整堆栈（用于在各处 except 分支里调用）。"""
    text = traceback.format_exc()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        if _log_file is not None:
            prefix = f"[{stamp}] {context}\n" if context else f"[{stamp}] "
            _log_file.write(f"\n{prefix}{text}\n")
            _log_file.flush()
    except Exception:
        pass
