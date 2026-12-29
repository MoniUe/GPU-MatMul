# GPU-MatMul v2.3

Windows 显卡矩阵压测与监控工具。可在 CUDA 与 OpenCL 之间切换，记录功耗、温度和利用率，并通过桌面 OSD 查看实时数据。

| 模式 | 适用场景 | 停止方式 |
| --- | --- | --- |
| CUDA · cuBLAS FP32 | NVIDIA 显卡，固定批次矩阵乘法 | 定时或手动，温度达到 82℃ 或温度监控中断时停止 |
| OpenCL 矩阵乘法 | 对比不同矩阵规模的吞吐量 | 手动 |
| OpenCL FMA | 测试浮点运算负载 | 手动 |

## 快速启动

安装含 Tk 的 Python 和显卡厂商的 OpenCL 驱动。打开项目目录，在 PowerShell 中运行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\GPU-MatMul-2.3.cmd
```

启动器优先使用项目内的虚拟环境，其次使用已激活的环境或系统 Python。依赖缺失时会尝试本机已有的 DeepSeek Python 环境。启动后请核对显卡名称，再选择负载。详见 [使用说明](使用说明.txt)。

## 监控与可选组件

- NVIDIA 监控通过 nvidia-smi 读取前两张卡，曲线与 OSD 的 GPU0、GPU1 对应监控页标注的型号。OpenCL 设备列表顺序可能不同。
- CUDA 模式需要本机 Ollama 提供兼容的 NVIDIA 库。无法使用时可选择 OpenCL。
- CPU 温度和功耗监控需要将可信来源的 LibreHardwareMonitor 库及依赖放入项目下的 LibreHardwareMonitor 目录，点击启用后按提示授权。普通显卡测试无需管理员权限。
- 请先确认供电和散热。OpenCL 模式需要手动停止，勿无人值守。停止负载后再断开外置显卡。

## 测试

在装好依赖的环境中运行 `python -m unittest test_monitor`，使用模拟数据检查监控解析、温度保护和设置读取，不会启动压测。
