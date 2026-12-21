"""onnxruntime CUDA 运行库引导 —— 必须在 import onnxruntime 之前调用。

========== 为什么需要这个模块 ==========
    onnxruntime-gpu 的 CUDA 执行器是独立 DLL（onnxruntime_providers_cuda.dll），
    它自己不打包 cuBLAS / cuDNN，要靠系统上一套 NVIDIA 运行库：
        cublasLt64_13.dll   (nvidia-cublas 13.x)
        cudnn64_9.dll 等    (nvidia-cudnn-cu13 9.x)

    这些库装在 site-packages/nvidia/ 下面，pip 不会把它们加进 PATH。
    结果就是最坑的情况：`ort.get_available_providers()` 明明返回
    CUDAExecutionProvider（那只表示「编译时带了」），真正建会话时却静默
    退回 CPU —— 不报错、不崩溃，只是慢 4 倍。

========== 为什么是改 PATH 而不是 os.add_dll_directory ==========
    实测 os.add_dll_directory 无效。onnxruntime 加载 provider DLL 时用的是
    LoadLibraryEx + LOAD_WITH_ALTERED_SEARCH_PATH，这个模式的搜索顺序里
    不含 add_dll_directory 注册的目录，只吃 DLL 同目录和 PATH。
    所以只能往 PATH 最前面插。

========== 打包态与源码态的目录差异 ==========
    源码态：<venv>/Lib/site-packages/nvidia/cu13/bin/x86_64/
            <venv>/Lib/site-packages/nvidia/cudnn/bin/
    打包态：PyInstaller 把它们收到 _internal/nvidia/<同名子路径>/
    两个位置都试一遍，缺哪个就跳过哪个（不能因为找不到就崩）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# 相对 nvidia/ 根的候选 DLL 目录。
# 注意 cuBLAS 13.x 的 wheel 把 DLL 放在 bin/x86_64 这个三级子目录，
# 不是老版本 cu12 的 bin/；只写 bin/ 会漏掉。
_SUBDIRS = (
    "cu13/bin/x86_64",
    "cudnn/bin",
    "cublas/bin",          # 兼容老版 wheel 布局
)

_READY = False
_ADDED: list[str] = []


def _nvidia_roots() -> list[Path]:
    """列出所有可能的 nvidia 包根目录（源码态 + 打包态）。"""
    roots: list[Path] = []

    # 打包态：_internal/nvidia
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass) / "nvidia")

    # 源码态：按 sys.path 找 site-packages/nvidia
    for p in sys.path:
        if not p:
            continue
        cand = Path(p) / "nvidia"
        if cand.is_dir():
            roots.append(cand)

    # 去重保序
    seen: set[Path] = set()
    out: list[Path] = []
    for r in roots:
        r = r.resolve()
        if r not in seen and r.is_dir():
            seen.add(r)
            out.append(r)
    return out


def ensure_cuda_dlls(verbose: bool = False) -> list[str]:
    """把找到的 CUDA 运行库目录插到 PATH 最前面，返回实际加入的目录。

    必须在 import onnxruntime 之前调用；重复调用是安全的（幂等）。
    """
    global _READY
    if _READY:
        return list(_ADDED)

    dirs: list[str] = []
    for root in _nvidia_roots():
        for sub in _SUBDIRS:
            d = root / sub
            if d.is_dir() and any(d.glob("*.dll")):
                dirs.append(str(d))

    if dirs:
        # 放在最前面：避免系统里同名的旧版本 DLL 抢先被加载
        old = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(dirs + ([old] if old else []))
        _ADDED[:] = dirs

    _READY = True

    if verbose:
        if dirs:
            print("[cuda] 已加入 DLL 搜索路径:")
            for d in dirs:
                print(f"        {d}")
        else:
            print("[cuda] 未找到 nvidia 运行库目录，GPU 将不可用")
    return list(_ADDED)


def provider_report() -> str:
    """返回一行诊断信息，写进日志用。

    区分「声明支持」和「真能建会话」——只打印 available 会骗人，
    所以额外做一次最小会话探测，给出 usable 的真实结果。
    """
    try:
        import onnxruntime as ort
    except Exception as e:  # pragma: no cover
        return f"onnxruntime 导入失败: {e}"

    declared = ort.get_available_providers()
    usable_cuda = False
    err = ""
    if "CUDAExecutionProvider" in declared:
        try:
            import numpy as np

            # 一个 1x3x32x32 的空模型就能触发 provider DLL 加载
            from onnx import TensorProto, helper
        except Exception:
            # onnx 不可用时退化为「用真模型测」由调用方做
            pass
        else:
            try:
                import tempfile

                x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 32, 32])
                y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 32, 32])
                node = helper.make_node("Identity", ["x"], ["y"])
                g = helper.make_graph([node], "probe", [x], [y])
                m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 12)])
                with tempfile.TemporaryDirectory() as td:
                    fp = Path(td) / "probe.onnx"
                    import onnx

                    onnx.save(m, str(fp))
                    sess = ort.InferenceSession(
                        str(fp),
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                    usable_cuda = "CUDAExecutionProvider" in sess.get_providers()
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:120]}"

    parts = [f"声明={declared}", f"CUDA可用={usable_cuda}"]
    if err:
        parts.append(f"探测错误={err}")
    return "onnxruntime " + ort.__version__ + " " + " ".join(parts)


if __name__ == "__main__":
    ensure_cuda_dlls(verbose=True)
    print(provider_report())
