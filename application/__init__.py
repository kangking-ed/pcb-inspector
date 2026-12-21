"""PCB智检 桌面检测软件

模块划分：
    main.py             程序入口（QApplication 初始化 + 全局异常兜底）
    style.py            全量 QSS 样式与调色板
    detector_engine.py  检测器封装（复用 detection/predict_onnx.py 的算法）
    image_viewer.py     图像预览控件（缩放/平移/检测框叠加）
    workers.py          后台线程（批量检测、模型加载）
    main_window.py      主窗口（布局、交互、导出）

设计约束：
    1. 推理算法不在这里重写，一律调用 detection/predict_onnx.py。
       那里已与 PyTorch 结果做过逐坐标比对，重写等于引入第二份待验证实现。
    2. 界面不直接持有 onnxruntime 会话，全部经由 Detector 代理，
       便于以后换 TensorRT 或换模型而不动 UI 代码。
"""

__version__ = "1.0.0"
__all__ = ["main_window", "detector_engine", "image_viewer", "workers", "style"]
