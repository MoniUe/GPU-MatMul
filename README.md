# GPU-MatMul v2.3

Windows 显卡矩阵压测与实时监控工具，支持 CUDA、OpenCL、桌面 OSD 和 CSV 记录。

## 使用

1. 安装带 Tk 的 Python 及对应的显卡驱动，运行 `python -m pip install -r requirements.txt`。
2. 将 LibreHardwareMonitor 的库文件放在程序目录下的 `LibreHardwareMonitor` 子目录中以读取 CPU 传感器。CUDA 模式使用本机 Ollama 附带的 NVIDIA 库。
3. 双击 `GPU-MatMul-2.3.cmd`。若启动器选择了其他 Python 环境，请在已安装依赖的环境里运行 `python gpu_bench_gui.py`。

详细操作见 [使用说明](使用说明.txt)。OpenCL 模式需手动停止。测试时请留意温度、供电和散热。
