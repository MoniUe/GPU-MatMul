# -*- coding: utf-8 -*-
"""GPU 矩阵乘法压测 + FMA 烤机 + CPU/GPU 实时监控 OSD（类微星小飞机的监控功能）

v2.3 · 2026-12-26：新增 cuBLAS 固定批次、功耗监控、计时和温度保护。
v2 · 2026-12-15：加 CPU 监控（利用率/温度/功耗/频率/内存/每线程占用，需管理员助手读温度功耗）；
修 OSD 悬浮窗（鼠标穿透原先设在了 Tk 子窗口句柄上不生效、拖动、置顶、位置记忆、对齐）；
换了图标；顺手修了压测页几处小问题。
v2.1 · 2026-12-22：矩阵规模增加 10240 / 12288 / 14336 / 16384，自动加压上限同步到 16384。

功能：
  · 双 NVIDIA 显卡 + Intel 核显实时监控：利用率、功耗、温度、核心/显存频率、显存、PCIe 链路
  · CPU 实时监控：总/每线程利用率、封装温度、功耗、P/E 核频率、内存
  · 实时曲线图 + 峰值/均值统计 + CSV 记录
  · 桌面 OSD 悬浮窗：置顶、无边框、鼠标穿透、可拖动、记住位置
  · 矩阵乘法压测：任选显卡（含核显）、任意规模、自动加压直到跑满

用法：双击同目录的「GPU-MatMul-2.3.cmd」；
命令行自检：python gpu_bench_gui.py --selftest
"""

import math
import shutil
import csv
import ctypes
import ctypes.wintypes as wt
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np
import pyopencl as cl

APP_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(os.environ.get("TEMP", APP_DIR), "gpu_matmul_23")
CPU_JSON = os.path.join(RUN_DIR, "cpu_sensors.json")
CPU_STOP = os.path.join(RUN_DIR, "cpu_helper.stop")
CPU_HELPER = os.path.join(APP_DIR, "cpu_sensors.ps1")
ICON_ICO = os.path.join(APP_DIR, "icon.ico")
PREFS_PATH = os.path.join(APP_DIR, "prefs.json")
os.makedirs(RUN_DIR, exist_ok=True)

# 矩阵规模档位。新增的大矩阵按 64 对齐（OpenCL 内核要求 N 为 64 的倍数）。
# 16384 时 A/B/C 三块 float32 缓冲共约 3.0 GiB。实测 5070 单轮约 1.19 s；
# 4060 能放下但单轮约 3.49 s，有触发约 2 s TDR 掉驱动的风险，所以 4060 自动加压只到 12288。
# 不再往上加：20480 在 5070 上估算单轮约 2.3 s，可能触发 TDR。
MATRIX_SIZES = ["1024", "2048", "4096", "6144", "8192", "10240", "12288", "14336", "16384"]
MAX_AUTO_N = 16384
MAX_AUTO_N_4060 = 12288

KERNEL = r"""
__kernel void sgemm_v2(__global const float *A,
                       __global const float *B,
                       __global float *C,
                       const int N) {
    const int BM = 64, BN = 64, BK = 16;
    __local float As[64][16];
    __local float Bs[16][64];
    const int tx = get_local_id(0);
    const int ty = get_local_id(1);
    const int row0 = get_group_id(0) * BM;
    const int col0 = get_group_id(1) * BN;
    const int tid = ty * 16 + tx;
    float acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    const int tiles = N / BK;
    for (int t = 0; t < tiles; ++t) {
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 4, c = idx & 15;
            As[r][c] = A[(row0 + r) * N + t * BK + c];
        }
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 6, c = idx & 63;
            Bs[r][c] = B[(t * BK + r) * N + col0 + c];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a0 = As[ty * 4 + 0][k];
            float a1 = As[ty * 4 + 1][k];
            float a2 = As[ty * 4 + 2][k];
            float a3 = As[ty * 4 + 3][k];
            float b0 = Bs[k][tx * 4 + 0];
            float b1 = Bs[k][tx * 4 + 1];
            float b2 = Bs[k][tx * 4 + 2];
            float b3 = Bs[k][tx * 4 + 3];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            C[(row0 + ty * 4 + i) * N + col0 + tx * 4 + j] = acc[i][j];
}
"""

FMA_KERNEL = r"""
__kernel void fma_burn(__global float *out, const int iters, const float seed) {
    int gid = get_global_id(0);
    float a0 = seed + (float)(gid & 1023) * 1.0e-3f;
    float a1 = a0 + 1.0f, a2 = a0 + 2.0f, a3 = a0 + 3.0f;
    float a4 = a0 + 4.0f, a5 = a0 + 5.0f, a6 = a0 + 6.0f, a7 = a0 + 7.0f;
    float a8 = a0 + 8.0f, a9 = a0 + 9.0f, a10 = a0 + 10.0f, a11 = a0 + 11.0f;
    float a12 = a0 + 12.0f, a13 = a0 + 13.0f, a14 = a0 + 14.0f, a15 = a0 + 15.0f;
    const float m = 1.000001f;
    const float c = 1.0e-7f;
    for (int i = 0; i < iters; ++i) {
        a0 = fma(a0, m, c); a1 = fma(a1, m, c); a2 = fma(a2, m, c); a3 = fma(a3, m, c);
        a4 = fma(a4, m, c); a5 = fma(a5, m, c); a6 = fma(a6, m, c); a7 = fma(a7, m, c);
        a8 = fma(a8, m, c); a9 = fma(a9, m, c); a10 = fma(a10, m, c); a11 = fma(a11, m, c);
        a12 = fma(a12, m, c); a13 = fma(a13, m, c); a14 = fma(a14, m, c); a15 = fma(a15, m, c);
    }
    out[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
"""

FMA_CHAINS = 16

NVIDIA_SMI = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
if not os.path.isfile(NVIDIA_SMI):
    NVIDIA_SMI = shutil.which("nvidia-smi.exe") or NVIDIA_SMI
TAIL = "power.draw,power.limit,utilization.gpu,temperature.gpu,clocks.sm,clocks.mem,memory.used,pcie.link.gen.current,pcie.link.width.current,enforced.power.limit,power.max_limit,pci.bus_id,name"

_POWER_LAST = {}


def _sane_power(gi, value, pmax, plimit):
    """RTX 4060 的 power.draw 偶尔会抽风报 588~590W（明明 0% 利用率、42℃、正常 12W），
    超过卡的最大功耗上限 1.2 倍的读数直接不要，沿用上一个正常值，免得图表/峰值被尖刺污染。"""
    ceiling = None
    for cand in (pmax, plimit):
        if cand and cand > 0:
            ceiling = cand * 1.2
            break
    if value is not None and ceiling is not None and value > ceiling:
        value = _POWER_LAST.get(gi)
    if value is not None:
        _POWER_LAST[gi] = value
    return value


# ---------------------------------------------------------------- prefs
def load_prefs():
    try:
        with open(PREFS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_prefs(prefs):
    try:
        with open(PREFS_PATH, "w", encoding="utf-8") as f:
            json.dump(prefs, f, ensure_ascii=False)
    except Exception:
        pass


# ---------------------------------------------------------------- OpenCL
def list_devices():
    seen, devs = set(), []
    for plat in cl.get_platforms():
        for dev in plat.get_devices():
            key = (plat.name, dev.name)
            if key in seen:
                continue
            seen.add(key)
            is_nv = "NVIDIA" in plat.name.upper()
            nv_idx = None
            if is_nv:
                nv_idx = len([d for d in devs if d[3] is not None])
            devs.append((dev.name, plat, dev, nv_idx))
    return devs


class Bench:
    """mode='sgemm'：原来的分块 FP32 矩阵乘；mode='fma'：纯 FFMA 烤机内核（只动 FP32 管线，冲功耗墙用）。"""

    def __init__(self, dev_entry, n=4096, mode="sgemm"):
        self.name, self.plat, self.dev, self.nv_idx = dev_entry
        self.mode = mode
        self.ctx = cl.Context([self.dev])
        self.queue = cl.CommandQueue(
            self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.prg = cl.Program(self.ctx, KERNEL + "\n" + FMA_KERNEL).build()
        self.kernel = cl.Kernel(self.prg, "sgemm_v2")
        self.fma_kernel = cl.Kernel(self.prg, "fma_burn")
        self.n = 0
        self.iters = 0
        self.gsize = 0
        self.out_dev = None
        if mode == "fma":
            self._setup_fma()
        else:
            self.alloc(n)

    def _setup_fma(self):
        # 只留 FP32 ALU 的负载：16 条独立的 FFMA 链，寄存器里循环，不碰显存带宽
        cu = max(1, int(self.dev.max_compute_units))
        self.gsize = cu * 1024
        self.out_dev = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY,
                                 np.dtype(np.float32).itemsize * self.gsize)
        self.iters = 1000
        for _ in range(4):
            t0 = time.time()
            self.fma_kernel(self.queue, (self.gsize,), (256,), self.out_dev,
                            np.int32(self.iters), np.float32(1.0)).wait()
            dt = time.time() - t0
            if dt <= 0:
                break
            if dt < 0.15:
                self.iters = int(min(4000000, self.iters * 0.3 / dt))
            elif dt > 0.6:
                self.iters = int(max(100, self.iters * 0.3 / dt))
            else:
                break

    def alloc(self, n):
        if self.mode != "sgemm":
            return
        n = max(64, int(n) // 64 * 64)
        if self.n == n:
            return
        mf = cl.mem_flags
        a = np.random.rand(n, n).astype(np.float32)
        b = np.random.rand(n, n).astype(np.float32)
        a_dev = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
        b_dev = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b)
        c_dev = cl.Buffer(self.ctx, mf.WRITE_ONLY, a.nbytes)
        # swap: 先建好新缓冲再赋值，避免跑测线程拿到半套新缓冲
        self.a_dev, self.b_dev, self.c_dev = a_dev, b_dev, c_dev
        self.n = n

    def run_once(self):
        if self.mode == "fma":
            ev = self.fma_kernel(self.queue, (self.gsize,), (256,), self.out_dev,
                                 np.int32(self.iters), np.float32(1.0))
            ev.wait()
            sec = (ev.profile.end - ev.profile.start) * 1e-9
            return 2.0 * FMA_CHAINS * self.iters * self.gsize, sec
        n = self.n
        g = (n // 64) * 16
        ev = self.kernel(self.queue, (g, g), (16, 16),
                         self.a_dev, self.b_dev, self.c_dev, np.int32(n))
        ev.wait()
        sec = (ev.profile.end - ev.profile.start) * 1e-9
        return 2.0 * n ** 3, sec

    def verify(self, n=256):
        if self.mode != "sgemm":
            return 0.0, 1.0
        mf = cl.mem_flags
        a = np.random.rand(n, n).astype(np.float32)
        b = np.random.rand(n, n).astype(np.float32)
        ad = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
        bd = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b)
        cd = cl.Buffer(self.ctx, mf.WRITE_ONLY, a.nbytes)
        g = (n // 64) * 16
        self.kernel(self.queue, (g, g), (16, 16), ad, bd, cd, np.int32(n)).wait()
        got = np.empty((n, n), np.float32)
        cl.enqueue_copy(self.queue, got, cd).wait()
        ref = a @ b
        return float(np.max(np.abs(got - ref))), float(np.max(np.abs(ref)))


# CUDA objects, including the active device, belong to the worker thread.
def cuda_libraries():
    base = os.path.join(os.path.expanduser("~"), "AppData", "Local", "Programs",
                        "Ollama", "lib", "ollama")
    candidates = [(os.path.join(base, "cuda_v" + v), v) for v in ("12", "13")]
    if os.environ.get("CUDA_PATH"):
        candidates.extend((os.path.join(os.environ["CUDA_PATH"], "bin"), v)
                          for v in ("12", "13"))
    for folder, version in candidates:
        files = [os.path.join(folder, prefix + version + ".dll")
                 for prefix in ("cudart64_", "cublasLt64_", "cublas64_")]
        if all(os.path.isfile(path) for path in files):
            return files
    return None


class CudaLoad(threading.Thread):
    """Fixed-size batched FP32 SGEMM; no host transfers inside the timed loop."""
    mode = "cuda"
    n = 4096
    batch = 6
    cutoff = 82

    def __init__(self, entry, stop_event, on_stat, monitor, duration):
        super().__init__(daemon=True)
        self.name, _, dev, self.nv_idx = entry
        if self.nv_idx is None:
            raise ValueError("cuBLAS 需要 NVIDIA 显卡，请选择 OpenCL 模式")
        self.bus = int(dev.pci_bus_id_nv)
        self.stop, self.on_stat, self.monitor = stop_event, on_stat, monitor
        self.duration = duration
        self.summary = ""
        self.peak_w = 0.
        self.peak_temp = 0.
        self.error = None

    @staticmethod
    def check(status, op):
        if status:
            raise RuntimeError(f"{op} 返回 {status}，请检查驱动、显存或改用 OpenCL")

    def telemetry(self):
        for row in self.monitor.snapshot():
            if row.get("bus") == self.bus:
                if time.monotonic() - row["at"] > 4 or row["temp"] is None:
                    break
                self.peak_temp = max(self.peak_temp, row["temp"])
                if row["temp"] >= self.cutoff:
                    raise RuntimeError(f"温度达到 {row['temp']:.0f}℃，已自动停止")
                self.peak_w = max(self.peak_w, row.get("power") or 0.)
                return row
        raise RuntimeError("显卡温度监控中断，已停止。请检查连接后重试")

    def run(self):
        handle = ctypes.c_void_p()
        buffers = []
        ready = False
        try:
            files = cuda_libraries()
            if not files:
                raise RuntimeError("没有找到本机 cuBLAS 库，可选 OpenCL 矩阵乘法")
            # Wait for the monitor's first sample if Start was clicked at launch.
            deadline = time.monotonic() + 4
            while not self.monitor.snapshot() and time.monotonic() < deadline:
                if self.stop.wait(.1):
                    return
            self.telemetry()
            rt, lt, blas = [ctypes.WinDLL(path) for path in files]
            check = self.check
            dev = ctypes.c_int()
            addr = f"0000:{self.bus:02x}:00.0".encode("ascii")
            check(rt.cudaDeviceGetByPCIBusId(ctypes.byref(dev), addr), "PCI 设备映射")
            check(rt.cudaSetDevice(dev.value), "选择设备")
            check(blas.cublasCreate_v2(ctypes.byref(handle)), "创建 cuBLAS")
            ready = True
            n = self.n
            rng = np.random.default_rng(5070)
            for i in range(3):
                if self.stop.is_set():
                    return
                ptr = ctypes.c_void_p()
                check(rt.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(n*n*4)), "显存分配")
                buffers.append(ptr)
                if i < 2:
                    host = rng.random((n, n), dtype=np.float32)
                    host -= np.float32(.5)
                    check(rt.cudaMemcpy(ptr, ctypes.c_void_p(host.ctypes.data),
                                        ctypes.c_size_t(host.nbytes), 1), "上传矩阵")
                    del host
            a,b,c = buffers
            one, zero = ctypes.c_float(1), ctypes.c_float(0)
            sgemm = blas.cublasSgemm_v2
            args = (handle, 0, 0, n, n, n, ctypes.byref(one), a, n, b, n,
                    ctypes.byref(zero), c, n)
            check(sgemm(*args), "预热")
            check(rt.cudaDeviceSynchronize(), "预热同步")
            # Small output sample also detects an unexpected all-zero result.
            sample = np.empty(64, dtype=np.float32)
            check(rt.cudaMemcpy(ctypes.c_void_p(sample.ctypes.data), c,
                                ctypes.c_size_t(sample.nbytes), 2), "回读")
            if not np.isfinite(sample).all() or not np.any(sample):
                raise RuntimeError("矩阵结果异常，已停止")
            start = last = time.perf_counter()
            count = prev = 0
            work = 2.0 * n**3 / 1e9
            while not self.stop.is_set():
                for _ in range(self.batch):
                    check(sgemm(*args), "SGEMM")
                check(rt.cudaDeviceSynchronize(), "批次同步")
                count += self.batch
                now = time.perf_counter()
                if now - last >= .20:
                    row = self.telemetry()
                    elapsed = now - start
                    self.on_stat(dict(rounds=count, n=n, gflops=(count-prev)*work/(now-last),
                                      avg_gflops=count*work/elapsed, elapsed=elapsed,
                                      row=row, peak_w=self.peak_w))
                    last, prev = now, count
                    if self.duration and elapsed >= self.duration:
                        self.summary = "计时完成"
                        break
        except Exception as exc:
            self.error = str(exc)
            self.on_stat({"error": self.error})
        finally:
            if ready:
                blas.cublasDestroy_v2(handle)
            for ptr in reversed(buffers):
                rt.cudaFree(ptr)
            if not self.summary:
                self.summary = "已停止"
            self.summary += f"    峰值 {self.peak_w:.1f} W    最高 {self.peak_temp:.1f}℃"




class Runner(threading.Thread):
    def __init__(self, bench_obj, stop_event, on_stat):
        super().__init__(daemon=True)
        self.b, self.stop, self.on_stat = bench_obj, stop_event, on_stat
        self.total_flops = 0.0
        self.total_sec = 0.0
        self.grow_to = None  # 主线程设置的"下一轮选后放大到 N"

    def run(self):
        rounds = 0
        while not self.stop.is_set():
            try:
                flops, sec = self.b.run_once()
            except Exception as e:
                self.on_stat({"error": str(e)})
                return
            rounds += 1
            self.total_flops += flops
            self.total_sec += sec
            self.on_stat({"rounds": rounds, "gflops": flops / sec / 1e9,
                          "avg_gflops": self.total_flops / max(self.total_sec, 1e-9) / 1e9,
                          "n": self.b.n})
            # 自动加压在每轮内核跑完后再 realloc，避免与正在执行的 kernel 抢缓冲
            if self.grow_to and self.grow_to != self.b.n:
                try:
                    self.b.alloc(self.grow_to)
                except Exception:
                    pass
                self.grow_to = None


# ---------------------------------------------------------------- GPU 监控
def read_smi():
    """一次读取所有 N 卡指标，返回 [{...}, {...}]。"""
    try:
        out = subprocess.run(
            [NVIDIA_SMI, "--query-gpu=" + TAIL, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4,
            creationflags=0x08000000)
        rows = []
        if out.returncode:
            return []
        for fields in csv.reader(out.stdout.splitlines(), skipinitialspace=True):
            p = [x.strip() for x in fields]
            if len(p) < 10:
                continue
            def num(x):
                try:
                    value = float(x)
                    return value if math.isfinite(value) else None
                except ValueError:
                    return None
            pmax = num(p[10]) if len(p) > 10 else None
            plim = num(p[9]) if len(p) > 9 else None
            try:
                bus = int(p[11].split(":")[-2], 16)
            except (ValueError, IndexError):
                bus = None
            rows.append({
                "name": p[12] if len(p) > 12 else "",
                "at": time.monotonic(),
                "bus": bus,
                "power": _sane_power(len(rows), num(p[0]), pmax, plim or num(p[1])),
                "limit": num(p[1]) if num(p[1]) is not None else plim,
                "max_limit": pmax, "util": num(p[2]),
                "temp": num(p[3]), "sm": num(p[4]), "mem": num(p[5]),
                "vram": num(p[6]), "gen": p[7], "width": p[8],
                "plimit": plim,
            })
        return rows
    except Exception:
        return []


class Monitor(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.latest = []
        self.hist_util = [deque(maxlen=180) for _ in range(4)]
        self.hist_temp = [deque(maxlen=180) for _ in range(4)]
        self.hist_power = [deque(maxlen=180) for _ in range(4)]
        self.peak = [{"util": 0.0, "temp": 0.0, "power": 0.0} for _ in range(4)]
        self.lock = threading.Lock()
        self.alive = True

    def run(self):
        while self.alive:
            rows = read_smi()
            with self.lock:
                self.latest = rows
                for i, r in enumerate(rows[:4]):
                    if r["util"] is not None:
                        self.hist_util[i].append(r["util"])
                        p = self.peak[i]
                        p["util"] = max(p["util"], r["util"])
                    if r["temp"] is not None:
                        self.hist_temp[i].append(r["temp"])
                        self.peak[i]["temp"] = max(self.peak[i]["temp"], r["temp"])
                    if r["power"] is not None:
                        self.hist_power[i].append(r["power"])
                        self.peak[i]["power"] = max(self.peak[i]["power"], r["power"])
            time.sleep(0.7)

    def snapshot(self):
        with self.lock:
            return list(self.latest)


# ---------------------------------------------------------------- CPU 监控
def cpu_name_from_registry():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        return "CPU"


def read_cpu_helper():
    """读管理员助手写的 JSON；超过 4 秒没更新就当没有。"""
    try:
        if not os.path.exists(CPU_JSON):
            return None
        if time.time() - os.path.getmtime(CPU_JSON) > 4:
            return None
        with open(CPU_JSON, "r", encoding="utf-8") as f:
            hp = json.load(f)
        if hp.get("ok") and hp.get("ts") and time.time() - float(hp["ts"]) <= 4:
            return hp
    except Exception:
        pass
    return None


class CpuMonitor(threading.Thread):
    """psutil 给利用率/频率/内存（免管理员），LHM 助手 JSON 给温度/功耗/核频率/风扇。"""

    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.alive = True
        self.hist_util = deque(maxlen=180)
        self.hist_temp = deque(maxlen=180)
        self.hist_power = deque(maxlen=180)
        self.peak = {"util": 0.0, "temp": 0.0, "power": 0.0}
        self.latest = {"per": [], "helper_ok": False}
        self.name = cpu_name_from_registry()
        self.psutil = None
        self.n_threads = 22
        try:
            import psutil
            self.psutil = psutil
            self.n_threads = psutil.cpu_count(logical=True) or 22
            psutil.cpu_percent(interval=None)
            psutil.cpu_percent(interval=None, percpu=True)
        except Exception:
            pass

    def run(self):
        while self.alive:
            snap = {"per": [], "helper_ok": False}
            if self.psutil is not None:
                try:
                    snap["util"] = self.psutil.cpu_percent(interval=None)
                    snap["per"] = list(self.psutil.cpu_percent(interval=None, percpu=True))
                    try:
                        f = self.psutil.cpu_freq()
                        if f is not None:
                            snap["freq_cur"] = f.current
                            snap["freq_max"] = f.max
                    except Exception:
                        pass
                    vm = self.psutil.virtual_memory()
                    snap["mem_pct"] = vm.percent
                    snap["mem_used"] = vm.used / 1e9
                    snap["mem_total"] = vm.total / 1e9
                except Exception:
                    pass
            hp = read_cpu_helper()
            if hp:
                snap["helper_ok"] = True
                snap["temp"] = hp.get("temp_pkg") if hp.get("temp_pkg") is not None else hp.get("temp_max")
                snap["temp_max"] = hp.get("temp_max")
                pm = hp.get("power") or {}
                snap["power"] = pm.get("CPU Package")
                snap["power_cores"] = pm.get("CPU Cores")
                snap["p_mhz"] = hp.get("p_mhz")
                snap["e_mhz"] = hp.get("e_mhz")
                snap["lp_mhz"] = hp.get("lp_mhz")
                snap["clk_max"] = hp.get("clk_max")
                snap["fans"] = hp.get("fans") or []
                if hp.get("name"):
                    self.name = hp["name"]
            with self.lock:
                self.latest = snap
                if snap.get("util") is not None:
                    self.hist_util.append(snap["util"])
                    self.peak["util"] = max(self.peak["util"], snap["util"])
                if snap.get("temp") is not None:
                    self.hist_temp.append(snap["temp"])
                    self.peak["temp"] = max(self.peak["temp"], snap["temp"])
                if snap.get("power") is not None:
                    self.hist_power.append(snap["power"])
                    self.peak["power"] = max(self.peak["power"], snap["power"])
            time.sleep(0.7)

    def snapshot(self):
        with self.lock:
            return dict(self.latest)


def launch_cpu_helper():
    """以管理员身份启动 cpu_sensors.ps1（会弹一次 UAC）。返回是否成功发起。"""
    try:
        os.remove(CPU_STOP)
    except OSError:
        pass
    args = ["-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
            "-File", CPU_HELPER, "-OutFile", CPU_JSON,
            "-AppPid", str(os.getpid()), "-IntervalMs", "1000"]
    try:
        shell32 = ctypes.windll.shell32
        shell32.ShellExecuteW.restype = ctypes.c_void_p
        rc = shell32.ShellExecuteW(None, "runas", "powershell.exe",
                                   subprocess.list2cmdline(args), None, 0)
        return bool(rc) and int(rc) > 32
    except Exception:
        return False


# ---------------------------------------------------------------- 桌面 OSD
class Osd:
    """桌面悬浮窗：置顶、无边框、鼠标穿透、可拖动、记住位置。

    2026-12-15 修复：
      · 之前把 WS_EX_TRANSPARENT 设在 winfo_id() 返回的 TkChild 上 —— 那不是顶层窗口句柄，
        鼠标穿透实际没生效，点 OSD 会把下面的窗口挡住。现在先 GetAncestor(GA_ROOT) 拿
        TkTopLevel 的 HWND，改完 exstyle 后用 SWP_FRAMECHANGED 刷新。
      · 文字改为纯 ASCII 等宽排版（原先中英混排 + 表头在数据后面，列对不上）；
        窗口尺寸按字符数固定，数字变化时不再一伸一缩。
      · 拖动用屏幕坐标 e.x_root/e.y_root 计算偏移并限制在屏幕内；位置存 prefs.json。
      · 每次刷新顺带 SetWindowPos(HWND_TOPMOST) 重新压到最上层（全屏游戏容易把 -topmost 顶掉）。
      · 显示时加 WS_EX_NOACTIVATE，不会抢焦点。
    """

    GWL_EXSTYLE = -20
    WS_EX_TRANSPARENT = 0x20
    WS_EX_LAYERED = 0x80000
    WS_EX_TOOLWINDOW = 0x80
    WS_EX_NOACTIVATE = 0x08000000
    SWP_NOSIZE = 0x0001
    SWP_NOMOVE = 0x0002
    SWP_NOZORDER = 0x0004
    SWP_NOACTIVATE = 0x0010
    SWP_FRAMECHANGED = 0x0020
    GA_ROOT = 2
    HWND_TOPMOST = wt.HWND(-1)

    def __init__(self, root, monitor, cpumon, prefs):
        import tkinter as tk
        from tkinter import font as tkfont
        self.tk = tk
        self.monitor = monitor
        self.cpumon = cpumon
        self.prefs = prefs
        self.user32 = ctypes.windll.user32
        self.user32.GetWindowLongW.argtypes = [wt.HWND, ctypes.c_int]
        self.user32.GetWindowLongW.restype = ctypes.c_long
        self.user32.SetWindowLongW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_long]
        self.user32.SetWindowLongW.restype = ctypes.c_long
        self.user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int,
                                             ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        self.user32.SetWindowPos.restype = wt.BOOL
        self.user32.GetAncestor.argtypes = [wt.HWND, ctypes.c_uint]
        self.user32.GetAncestor.restype = wt.HWND

        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", 0.86)
        self.win.configure(bg="#0b0c0e")
        self.font = tkfont.Font(family="Consolas", size=11, weight="bold")
        self.text = tk.Label(self.win, text="", justify="left", anchor="nw",
                             bg="#0b0c0e", fg="#7ee787", font=self.font,
                             padx=10, pady=8)
        self.text.pack(fill="both", expand=True)
        self.visible = False
        self.draggable = bool(prefs.get("drag", False))
        self._hwnd = None
        self._drag_off = None
        self._maxchars = 38
        self._lines = 6
        self.win.withdraw()
        self.win.update_idletasks()
        # 初始位置：存档位置优先，否则屏幕右上角
        pos = prefs.get("osd_pos")
        if not (isinstance(pos, (list, tuple)) and len(pos) == 2):
            pos = [self._screen_w() - 380, 24]
        self.pos = [int(pos[0]), int(pos[1])]
        for widget in (self.win, self.text):
            widget.bind("<Button-1>", self._drag_start)
            widget.bind("<B1-Motion>", self._drag_move)
            widget.bind("<ButtonRelease-1>", self._drag_end)

    # ---- 几何 ----
    def _screen_w(self):
        return self.win.winfo_screenwidth()

    def _screen_h(self):
        return self.win.winfo_screenheight()

    def _clamp(self, x, y):
        sw, sh = self._screen_w(), self._screen_h()
        x = max(-self._w + 60, min(x, sw - 60))
        y = max(0, min(y, sh - 30))
        return int(x), int(y)

    def _size(self):
        cw = max(7, self.font.measure("M"))
        lh = self.font.metrics("linespace")
        return cw * self._maxchars + 26, lh * self._lines + 18

    # ---- HWND / 样式 ----
    def _top_hwnd(self):
        if self._hwnd:
            return self._hwnd
        h = self.win.winfo_id()
        root = self.user32.GetAncestor(h, self.GA_ROOT)
        self._hwnd = root or h
        return self._hwnd

    def _apply_style(self):
        hwnd = self._top_hwnd()
        ex = self.user32.GetWindowLongW(hwnd, self.GWL_EXSTYLE)
        if self.visible and not self.draggable:
            ex |= self.WS_EX_TRANSPARENT | self.WS_EX_LAYERED | self.WS_EX_NOACTIVATE
        else:
            ex &= ~(self.WS_EX_TRANSPARENT | self.WS_EX_NOACTIVATE)
        ex |= self.WS_EX_TOOLWINDOW
        self.user32.SetWindowLongW(hwnd, self.GWL_EXSTYLE, ex)
        self.user32.SetWindowPos(hwnd, wt.HWND(0), 0, 0, 0, 0,
                                 self.SWP_NOMOVE | self.SWP_NOSIZE | self.SWP_NOZORDER |
                                 self.SWP_NOACTIVATE | self.SWP_FRAMECHANGED)

    def _raise_topmost(self):
        self.user32.SetWindowPos(self._top_hwnd(), self.HWND_TOPMOST, 0, 0, 0, 0,
                                 self.SWP_NOMOVE | self.SWP_NOSIZE | self.SWP_NOACTIVATE)

    # ---- 显示/隐藏/拖动 ----
    def show(self):
        w, h = self._size()
        self._w, self._h = w, h
        x, y = self._clamp(self.pos[0], self.pos[1])
        self.pos = [x, y]
        self.win.geometry(f"{w}x{h}+{x}+{y}")
        self.visible = True
        self.win.deiconify()
        self.win.attributes("-topmost", True)
        self.win.update_idletasks()
        self._apply_style()
        self._raise_topmost()
        self.update_text()

    def hide(self):
        self.visible = False
        self.win.withdraw()

    def set_draggable(self, flag):
        self.draggable = bool(flag)
        self.prefs["drag"] = self.draggable
        if self.visible:
            self._apply_style()

    def _drag_start(self, e):
        if not self.draggable:
            return
        self._drag_off = (self.win.winfo_x() - e.x_root, self.win.winfo_y() - e.y_root)

    def _drag_move(self, e):
        if not self.draggable or not self._drag_off:
            return
        x = e.x_root + self._drag_off[0]
        y = e.y_root + self._drag_off[1]
        x, y = self._clamp(x, y)
        self.win.geometry(f"+{x}+{y}")
        self.pos = [x, y]

    def _drag_end(self, e=None):
        self._drag_off = None
        self.prefs["osd_pos"] = list(self.pos)

    # ---- 文本 ----
    @staticmethod
    def _num(v, fmt, width):
        if v is None:
            return f"{'—':>{width}}"
        try:
            return f"{fmt.format(float(v)):>{width}}"
        except Exception:
            return f"{'—':>{width}}"

    def _build_lines(self, extra=""):
        rows = self.monitor.snapshot()
        cm = self.cpumon.snapshot()

        def col(v, spec, w, suffix=""):
            if v is None:
                return f"{'—':>{w}}{suffix}"
            try:
                return f"{spec.format(float(v)):>{w}}{suffix}"
            except Exception:
                return f"{'—':>{w}}{suffix}"

        lines = []
        for i in range(2):
            r = rows[i] if i < len(rows) else None
            lab = f"GPU{i}"
            lines.append(
                f"{lab:<10}"
                + col(r.get("util") if r else None, "{:.0f}", 4, "%") + " "
                + col(r.get("temp") if r else None, "{:.0f}", 4, "C") + " "
                + col(r.get("power") if r else None, "{:.0f}", 5, "W") + " "
                + col(r.get("sm") if r else None, "{:.0f}", 4, "MHz"))
        # CPU
        if cm.get("p_mhz") is not None:
            fq = f"{cm['p_mhz'] / 1000.0:>4.2f}GHz"
        elif cm.get("freq_cur") is not None:
            fq = f"{cm['freq_cur'] / 1000.0:>4.2f}GHz"
        else:
            fq = f"{'—':>7}"
        lines.append("CPU       "
                     + col(cm.get("util"), "{:.0f}", 4, "%") + " "
                     + col(cm.get("temp"), "{:.0f}", 4, "C") + " "
                     + col(cm.get("power"), "{:.0f}", 5, "W") + " " + fq)
        if cm.get("mem_used") is not None and cm.get("mem_total") is not None:
            ms = f"{cm['mem_used']:.1f}/{cm['mem_total']:.1f}GB"
        else:
            ms = "—"
        lines.append("RAM       " + col(cm.get("mem_pct"), "{:.0f}", 4, "%") + " " + ms)
        while len(lines) < 5:
            lines.append("")
        lines.append(extra or "")
        # 修齐每行宽度，避免窗口尺寸抖动
        return [ln[:self._maxchars].ljust(self._maxchars) for ln in lines]

    def update_text(self, extra=""):
        if not self.visible:
            return
        self.text.configure(text="\n".join(self._build_lines(extra)))
        self._raise_topmost()


# ---------------------------------------------------------------- GUI
def run_gui():
    import tkinter as tk
    from tkinter import ttk

    try:
        devs = list_devices()
        if not devs:
            raise RuntimeError("没有找到可用的 OpenCL 设备")
    except (cl.Error, RuntimeError) as exc:
        from tkinter import messagebox
        messagebox.showerror("无法初始化 OpenCL", f"请检查显卡连接和 OpenCL 驱动。\n{exc}")
        return

    prefs = load_prefs()
    mon = Monitor()
    mon.start()
    cpumon = CpuMonitor()
    cpumon.start()

    root = tk.Tk()
    root.title("GPU 压测 v2.3 · cuBLAS / OpenCL + OSD")
    root.geometry("1000x820")
    root.minsize(960, 780)
    bg, panel, fg, accent = "#14161a", "#1e2127", "#e8eaed", "#4fc3f7"
    root.configure(bg=bg)
    try:
        root.iconbitmap(default=ICON_ICO)
    except Exception:
        pass

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("TFrame", background=panel)
    style.configure("TLabel", background=panel, foreground=fg,
                    font=("Microsoft YaHei UI", 9))
    style.configure("TButton", font=("Microsoft YaHei UI", 9))
    style.configure("TNotebook", background=bg)
    style.configure("TNotebook.Tab", font=("Microsoft YaHei UI", 9), padding=(12, 4))

    osd = Osd(root, mon, cpumon, prefs)
    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=8, pady=8)

    # ============ 监控页 ============
    mon_page = ttk.Frame(nb, padding=10)
    nb.add(mon_page, text="实时监控")

    card = ttk.Frame(mon_page, padding=10)
    card.pack(fill="x")
    titles = [tk.StringVar(value=f"GPU {i}") for i in range(2)]
    value_labels = []
    for i in range(2):
        box = ttk.Frame(card, padding=8)
        box.grid(row=0, column=i, sticky="nsew", padx=6)
        ttk.Label(box, textvariable=titles[i], font=("Microsoft YaHei UI", 10, "bold"),
                  foreground=accent).grid(row=0, column=0, columnspan=2, sticky="w")
        rows = [("利用率", "%", 0), ("功耗", " W", 0), ("温度", " ℃", 0),
                ("核心频率", " MHz", 0), ("显存频率", " MHz", 0),
                ("显存占用", " MiB", 0), ("功耗墙", " W", 0), ("PCIe", "", 0)]
        lbls = {}
        for r, (name, unit, nd) in enumerate(rows, start=1):
            ttk.Label(box, text=name).grid(row=r, column=0, sticky="w")
            lb = ttk.Label(box, text="—", font=("Consolas", 11, "bold"))
            lb.grid(row=r, column=1, sticky="e", padx=(16, 0))
            lbls[name] = (lb, unit)
        value_labels.append(lbls)

    # ---- CPU 卡片 ----
    cpu_card = ttk.Frame(mon_page, padding=10)
    cpu_card.pack(fill="x", pady=(6, 0))
    cpu_left = ttk.Frame(cpu_card)
    cpu_left.pack(side="left", anchor="n")
    cpu_title_lbl = ttk.Label(cpu_left, text="CPU", font=("Microsoft YaHei UI", 10, "bold"),
                              foreground="#a5d6a7")
    cpu_title_lbl.grid(row=0, column=0, columnspan=4, sticky="w")
    cpu_fields = [("util", "利用率"), ("temp", "温度"), ("power", "功耗"),
                  ("freq", "频率"), ("fan", "风扇"), ("mem", "内存")]
    cpu_lbls = {}
    for idx, (key, label) in enumerate(cpu_fields):
        r = 1 + idx // 2
        c = (idx % 2) * 2
        ttk.Label(cpu_left, text=label).grid(row=r, column=c, sticky="w", padx=(0, 4), pady=1)
        lb = ttk.Label(cpu_left, text="—", font=("Consolas", 11, "bold"))
        lb.grid(row=r, column=c + 1, sticky="w", padx=(2, 26), pady=1)
        cpu_lbls[key] = lb
    cpu_hint = ttk.Label(cpu_left, text="温度/功耗/核频需管理员助手（启动时弹一次 UAC）",
                         foreground="#9aa0a6", font=("Microsoft YaHei UI", 8))
    cpu_hint.grid(row=4, column=0, columnspan=4, sticky="w", pady=(4, 0))

    bars_canvas = tk.Canvas(cpu_card, bg="#0d0f12", highlightthickness=0,
                            height=126, width=470)
    bars_canvas.pack(side="right", padx=(10, 0))

    graph_frame = ttk.Frame(mon_page, padding=10)
    graph_frame.pack(fill="both", expand=True, pady=(6, 0))
    canvas = tk.Canvas(graph_frame, bg="#0d0f12", highlightthickness=0, height=240)
    canvas.pack(fill="both", expand=True)

    ctrl = ttk.Frame(mon_page, padding=(10, 6))
    ctrl.pack(fill="x")
    osd_var = tk.BooleanVar(value=bool(prefs.get("osd", False)) or ("--osd" in sys.argv))
    chk_osd = tk.Checkbutton(ctrl, text="显示桌面 OSD（置顶悬浮窗）", variable=osd_var,
                             bg=panel, fg=fg, selectcolor=panel, activebackground=panel,
                             activeforeground=fg, font=("Microsoft YaHei UI", 9))
    chk_osd.pack(side="left")
    drag_var = tk.BooleanVar(value=bool(prefs.get("drag", False)))
    chk_drag = tk.Checkbutton(ctrl, text="OSD 可拖动", variable=drag_var,
                              bg=panel, fg=fg, selectcolor=panel, activebackground=panel,
                              activeforeground=fg, font=("Microsoft YaHei UI", 9))
    chk_drag.pack(side="left", padx=10)
    log_var = tk.BooleanVar(value=False)
    chk_log = tk.Checkbutton(ctrl, text="记录 CSV 日志", variable=log_var,
                             bg=panel, fg=fg, selectcolor=panel, activebackground=panel,
                             activeforeground=fg, font=("Microsoft YaHei UI", 9))
    chk_log.pack(side="left", padx=12)
    retry_btn = ttk.Button(ctrl, text="启用 CPU 温度监控", command=launch_cpu_helper)
    retry_btn.pack(side="left", padx=6)
    peak_lbl = ttk.Label(ctrl, text="峰值：—")
    peak_lbl.pack(side="right")

    def toggle_drag():
        osd.set_draggable(drag_var.get())
        save_prefs(prefs)

    chk_drag.configure(command=toggle_drag)

    def toggle_osd():
        if osd_var.get():
            osd.show()
        else:
            osd.hide()
        prefs["osd"] = bool(osd_var.get())
        save_prefs(prefs)

    chk_osd.configure(command=toggle_osd)

    log_path = [None]
    log_file = [None]
    log_writer = [None]

    def draw_cpu_bars(cm):
        bars_canvas.delete("all")
        w = bars_canvas.winfo_width() or 470
        h = bars_canvas.winfo_height() or 126
        per = cm.get("per") or []
        n = len(per) or cpumon.n_threads
        if n < 1:
            return
        top = 16
        bot = 13
        gap = 3
        bw = (w - 10 - gap * (n - 1)) / n
        for i in range(n):
            v = per[i] if i < len(per) else 0.0
            v = max(0.0, min(100.0, float(v or 0)))
            bh = max(1.0, (h - top - bot) * v / 100.0)
            x = 5 + i * (bw + gap)
            color = "#4caf50" if v < 60 else ("#ffb74d" if v < 85 else "#e57373")
            bars_canvas.create_rectangle(x, h - bot - bh, x + bw, h - bot, fill=color, outline="")
            bars_canvas.create_text(x + bw / 2, h - bot + 5, text=str(i), fill="#6b7280",
                                    font=("Consolas", 6), anchor="n")
        bars_canvas.create_text(4, 2, text="每逻辑核利用率 %", fill="#8b949e", anchor="nw",
                                font=("Microsoft YaHei UI", 8))

    def _nice_ceiling(v):
        for lim in (50, 100, 150, 200, 250, 300, 350, 400, 500):
            if v <= lim:
                return float(lim)
        return float(int(v / 50 + 1) * 50)

    def draw_graph():
        canvas.delete("all")
        w = max(canvas.winfo_width(), 500)
        h = max(canvas.winfo_height(), 200)
        rows = mon.snapshot()
        cm = cpumon.snapshot()

        def cur_of(i, key):
            try:
                v = rows[i].get(key) if i < len(rows) else None
                return v
            except Exception:
                return None

        g0u, g1u = cur_of(0, "util"), cur_of(1, "util")
        g0t, g1t = cur_of(0, "temp"), cur_of(1, "temp")
        g0p, g1p = cur_of(0, "power"), cur_of(1, "power")
        peak_power = max([v for v in (g0p, g1p, cm.get("power")) if v is not None] + [0.0])
        pymax = _nice_ceiling(max(60.0, peak_power * 1.15))

        panels = [
            ("利用率 %", 100.0, [("GPU0", mon.hist_util[0], "#4fc3f7", g0u, "{:.0f}%"),
                               ("GPU1", mon.hist_util[1], "#80deea", g1u, "{:.0f}%"),
                               ("CPU", cpumon.hist_util, "#a5d6a7", cm.get("util"), "{:.0f}%")]),
            ("温度 ℃", 100.0, [("GPU0", mon.hist_temp[0], "#e57373", g0t, "{:.0f}℃"),
                              ("GPU1", mon.hist_temp[1], "#ffab91", g1t, "{:.0f}℃"),
                              ("CPU", cpumon.hist_temp, "#ffd54f", cm.get("temp"), "{:.0f}℃")]),
            ("功耗 W", pymax, [("GPU0", mon.hist_power[0], "#ffb74d", g0p, "{:.0f}W"),
                              ("GPU1", mon.hist_power[1], "#ffe082", g1p, "{:.0f}W"),
                              ("CPU", cpumon.hist_power, "#b39ddb", cm.get("power"), "{:.0f}W")]),
        ]

        left = 34
        right = 136
        plot_w = max(160, w - left - right)
        top = 4
        bottom_pad = 14
        ph = (h - top - bottom_pad) / 3.0
        for pi, (title, ymax, series) in enumerate(panels):
            y0 = top + pi * ph
            pt = y0 + 14
            pb = y0 + ph - 4
            # grid + y tick labels
            for frac in (0.0, 0.5, 1.0):
                yy = pb - frac * (pb - pt)
                canvas.create_line(left, yy, left + plot_w, yy, fill="#1b212b")
                canvas.create_text(left - 5, yy, text="%.0f" % (ymax * frac), fill="#5b6570",
                                   anchor="e", font=("Consolas", 7))
            canvas.create_text(left + 2, y0 + 1, text=title, fill="#9aa0a6", anchor="nw",
                               font=("Microsoft YaHei UI", 8, "bold"))
            for name, hist, color, cur, fmt in series:
                n = len(hist)
                if n >= 2:
                    pts = []
                    for i, v in enumerate(hist):
                        x = left + plot_w * (180 - n + i) / 179.0
                        y = pb - min(ymax, max(0.0, float(v))) / ymax * (pb - pt)
                        pts.extend([x, y])
                    canvas.create_line(*pts, fill=color, width=2)
            # legend + live values
            lx = w - right + 8
            for i, (name, _h, color, cur, fmt) in enumerate(series):
                ly = y0 + 6 + i * 16
                canvas.create_rectangle(lx, ly + 3, lx + 8, ly + 11, fill=color, outline="")
                canvas.create_text(lx + 12, ly + 7, text=name, fill="#c3cad1", anchor="w",
                                   font=("Consolas", 8))
                vtxt = "—" if cur is None else fmt.format(float(cur))
                canvas.create_text(w - 8, ly + 7, text=vtxt, fill=color, anchor="e",
                                   font=("Consolas", 8, "bold"))
        # x axis: 180 slots * 0.7s ~= 2 min
        xb = h - 9
        canvas.create_text(left, xb, text="2 分钟前", fill="#5b6570", anchor="w",
                           font=("Microsoft YaHei UI", 7))
        canvas.create_text(left + plot_w / 2, xb, text="1 分钟前", fill="#5b6570", anchor="center",
                           font=("Microsoft YaHei UI", 7))
        canvas.create_text(left + plot_w, xb, text="现在", fill="#5b6570", anchor="e",
                           font=("Microsoft YaHei UI", 7))

    def tick():
        rows = mon.snapshot()
        for i in range(2):
            lbls = value_labels[i]
            r = rows[i] if i < len(rows) else None
            model = r.get("name") if r else None
            titles[i].set(f"GPU {i} · {model or '暂无型号'}")
            def put(key, val, unit):
                lb, u = lbls[key]
                lb.configure(text="—" if val is None else f"{val:g}{u}")
            if r:
                put("利用率", r["util"], "")
                put("功耗", r["power"], " W")
                put("温度", r["temp"], " ℃")
                put("核心频率", r["sm"], " MHz")
                put("显存频率", r["mem"], " MHz")
                put("显存占用", r["vram"], " MiB")
                lb, _ = lbls["功耗墙"]
                wl, mx = r.get("limit"), r.get("max_limit")
                if wl is None:
                    lb.configure(text="—")
                elif mx and abs(mx - wl) > 0.5:
                    lb.configure(text=f"{wl:g} W（上限 {mx:g}）")
                else:
                    lb.configure(text=f"{wl:g} W")
                lb, _ = lbls["PCIe"]
                lb.configure(text=f"Gen{r['gen']} x{r['width']}")
            else:
                for k in lbls:
                    lbls[k][0].configure(text="—")

        cm = cpumon.snapshot()
        cpu_title_lbl.configure(text=f"CPU · {cpumon.name} · {cpumon.n_threads} 线程")
        cpu_lbls["util"].configure(
            text="—" if cm.get("util") is None else f"{cm['util']:.0f} %")
        cpu_lbls["temp"].configure(
            text="—" if cm.get("temp") is None else f"{cm['temp']:.0f} ℃")
        cpu_lbls["power"].configure(
            text="—" if cm.get("power") is None else f"{cm['power']:.1f} W")
        if cm.get("p_mhz") is not None:
            cpu_lbls["freq"].configure(text=f"P {cm['p_mhz'] / 1000:.2f} / E {(cm.get('e_mhz') or 0) / 1000:.2f} GHz")
        elif cm.get("freq_cur") is not None:
            cpu_lbls["freq"].configure(text=f"{cm['freq_cur'] / 1000:.2f} GHz")
        else:
            cpu_lbls["freq"].configure(text="—")
        fans = cm.get("fans") or []
        if fans:
            cpu_lbls["fan"].configure(text=f"{fans[0].get('rpm', 0):.0f} RPM")
        else:
            cpu_lbls["fan"].configure(text="—（无传感器）")
        if cm.get("mem_pct") is not None:
            cpu_lbls["mem"].configure(text=f"{cm['mem_pct']:.0f}% · {cm.get('mem_used', 0):.1f}/{cm.get('mem_total', 0):.1f} GB")
        else:
            cpu_lbls["mem"].configure(text="—")
        if cm.get("helper_ok"):
            cpu_hint.configure(text="CPU 温度/功耗：LibreHardwareMonitor 管理员助手已连接", foreground="#7ee787")
        else:
            cpu_hint.configure(text="CPU 温度/功耗/核频未读取 —— 需管理员助手（启动时弹一次 UAC；没授权就点下面的「启用 CPU 温度监控」）", foreground="#ffb74d")
        draw_cpu_bars(cm)

        p = mon.peak[0]
        cp = cpumon.peak
        peak_lbl.configure(
            text=f"GPU0 峰值 {p['util']:.0f}% {p['power']:.0f}W {p['temp']:.0f}℃ ｜ "
                 f"CPU {cp['util']:.0f}% {cp['power']:.0f}W {cp['temp']:.0f}℃")
        draw_graph()

        # OSD
        extra = ""
        try:
            st = bstate.get("stat") or {}
            if bstate.get("runner") is not None and st.get("gflops"):
                extra = (f"STRESS {bstate.get('devshort', 'GPU')} N={st.get('n')} "
                         f"{st['gflops']:.0f} GFLOPS  x{st.get('rounds', 0)}")
        except Exception:
            extra = ""
        osd.update_text(extra)

        if log_var.get() and rows:
            if not log_file[0]:
                os.makedirs(os.path.join(APP_DIR, "log"), exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                path = os.path.join(APP_DIR, "log", f"monitor-{stamp}.csv")
                log_file[0] = open(path, "w", newline="", encoding="utf-8-sig")
                log_writer[0] = csv.writer(log_file[0])
                log_writer[0].writerow([
                    "time",
                    "g0_util", "g0_power", "g0_temp", "g0_sm", "g0_mem", "g0_vram", "g0_pcie",
                    "g1_util", "g1_power", "g1_temp", "g1_sm", "g1_mem", "g1_vram", "g1_pcie",
                    "cpu_util", "cpu_temp", "cpu_power", "cpu_p_mhz", "cpu_e_mhz",
                    "cpu_mem_pct", "fan0_rpm"])
            r0 = rows[0] if len(rows) > 0 else {}
            r1 = rows[1] if len(rows) > 1 else {}
            fans = cm.get("fans") or []
            fans_rpm = fans[0].get("rpm") if fans else None
            log_writer[0].writerow([
                time.strftime("%H:%M:%S"),
                r0.get("util"), r0.get("power"), r0.get("temp"), r0.get("sm"),
                r0.get("mem"), r0.get("vram"), f"Gen{r0.get('gen')}x{r0.get('width')}" if r0 else "",
                r1.get("util"), r1.get("power"), r1.get("temp"), r1.get("sm"),
                r1.get("mem"), r1.get("vram"), f"Gen{r1.get('gen')}x{r1.get('width')}" if r1 else "",
                cm.get("util"), cm.get("temp"), cm.get("power"), cm.get("p_mhz"),
                cm.get("e_mhz"), cm.get("mem_pct"), fans_rpm])
            log_file[0].flush()
        elif not log_var.get() and log_file[0]:
            log_file[0].close()
            log_file[0] = None
        root.after(800, tick)

    # ============ 压测页 ============
    bench_page = ttk.Frame(nb, padding=10)
    nb.add(bench_page, text="显卡压测")
    nb.select(bench_page)

    top = ttk.Frame(bench_page, padding=(12, 10))
    top.pack(fill="x")
    ttk.Label(top, text="显卡").grid(row=0, column=0, sticky="w")
    names = [d[0] for d in devs]
    preferred = next((i for i, name in enumerate(names) if "5070" in name), 0)
    dev_var = tk.StringVar(value=names[preferred])
    dev_box = ttk.Combobox(top, textvariable=dev_var, values=names, state="readonly", width=34)
    dev_box.grid(row=0, column=1, sticky="w", padx=8)
    ttk.Label(top, text="负载").grid(row=0, column=2, sticky="w", padx=(10,0))
    cuda_label = "CUDA 满载 · cuBLAS FP32"
    mode_choices = {cuda_label: "cuda", "OpenCL 矩阵乘法": "sgemm", "OpenCL FMA 烤机": "fma"}
    mode_var = tk.StringVar()
    mode_box = ttk.Combobox(top, textvariable=mode_var, values=list(mode_choices),
                            state="readonly", width=26)
    mode_box.grid(row=0, column=3, sticky="w", padx=8)
    controls = ttk.Frame(bench_page, padding=(12, 5))
    controls.pack(fill="x")
    ttk.Label(controls, text="矩阵 N").pack(side="left")
    n_var = tk.StringVar(value="4096")
    n_box = ttk.Combobox(controls, textvariable=n_var, state="readonly", width=9, values=MATRIX_SIZES)
    n_box.pack(side="left", padx=8)
    auto_var = tk.BooleanVar(value=True)
    auto_box = tk.Checkbutton(controls, text="OpenCL 自动加压", variable=auto_var,
                              bg=panel, fg=fg, selectcolor=panel, activebackground=panel,
                              activeforeground=fg, font=("Microsoft YaHei UI", 9))
    auto_box.pack(side="left", padx=8)
    ttk.Label(controls, text="CUDA 时长").pack(side="left", padx=(18,0))
    time_var = tk.StringVar(value="60 秒")
    durations = {"15 秒": 15, "60 秒": 60, "5 分钟": 300, "手动停止": 0}
    time_box = ttk.Combobox(controls, textvariable=time_var, width=10, values=list(durations))
    time_box.pack(side="left", padx=8)
    hint = ttk.Label(bench_page, foreground="#aebbc7", padding=(12,8))
    hint.pack(fill="x")
    def controls_state(busy=False):
        mode = mode_choices[mode_var.get()]
        for box in (dev_box, mode_box):
            box.configure(state="disabled" if busy else "readonly")
        n_box.configure(state="readonly" if not busy and mode=="sgemm" else "disabled")
        auto_box.configure(state="normal" if not busy and mode=="sgemm" else "disabled")
        time_box.configure(state="readonly" if not busy and mode=="cuda" else "disabled")
        if mode == "cuda":
            n_var.set("4096")
            hint.configure(text="CUDA    固定 N = 4096，每批 6 次计算。达到 82℃ 或温度监控中断时自动停止。")
        elif mode == "sgemm":
            hint.configure(text="OpenCL    仅矩阵乘法模式支持调整 N 和自动加压。")
        else:
            hint.configure(text="OpenCL    纯 FP32 运算，适合对比算力。")
    def select_device(event=None):
        nv = devs[names.index(dev_var.get())][3] is not None
        mode_box.configure(values=list(mode_choices)[0 if nv else 1:])
        mode_var.set(cuda_label if nv and cuda_libraries() else "OpenCL 矩阵乘法")
        controls_state()
    dev_box.bind("<<ComboboxSelected>>", select_device)
    mode_box.bind("<<ComboboxSelected>>", lambda event: controls_state())
    select_device()

    stat = ttk.Frame(bench_page, padding=12)
    stat.pack(fill="x")
    watts = ttk.Label(stat, text="等待开始", foreground=accent, font=("Microsoft YaHei UI", 19, "bold"))
    watts.pack(anchor="w")
    cur = ttk.Label(stat, text="—", foreground=fg, font=("Consolas", 15))
    cur.pack(anchor="w", pady=(8,4))
    detail = ttk.Label(stat, text="就绪", foreground="#c2c8ce", wraplength=800)
    detail.pack(anchor="w")
    btns = ttk.Frame(bench_page, padding=12)
    btns.pack(fill="x")
    start_btn = ttk.Button(btns, text="开始满载")
    start_btn.pack(side="left")
    stop_btn = ttk.Button(btns, text="停止", state="disabled")
    stop_btn.pack(side="left", padx=8)
    bstate = {"bench": None, "runner": None, "stop": None, "peak": 0., "stat": {},
              "devshort": "GPU", "peak_w": 0.}

    def b_start():
        if bstate["runner"] is not None:
            return
        idx = names.index(dev_var.get())
        mode = mode_choices[mode_var.get()]
        ev = threading.Event()
        def on_stat(st):
            bstate["stat"] = st
        try:
            if mode == "cuda":
                b = r = CudaLoad(devs[idx], ev, on_stat, mon, durations[time_var.get()])
            else:
                b = Bench(devs[idx], int(n_var.get()), mode)
                r = Runner(b, ev, on_stat)
        except Exception as exc:
            detail.configure(text="初始化失败：" + str(exc))
            return
        bstate.update(bench=b, runner=r, stop=ev, peak=0., peak_w=0., stat={},
                      devshort=b.name.replace("NVIDIA GeForce ", ""))
        controls_state(True)
        start_btn.configure(state="disabled")
        stop_btn.configure(state="normal")
        watts.configure(text="正在准备负载，首次加载可能需要十几秒")
        cur.configure(text="—")
        detail.configure(text=f"{b.name}    {mode_var.get()}")
        r.start()
        b_tick()

    def b_stop():
        if bstate["runner"] is not None:
            bstate["stop"].set()
            stop_btn.configure(state="disabled")
            detail.configure(text="等待本批计算完成…")

    def b_tick():
        b, r = bstate["bench"], bstate["runner"]
        if r is None:
            return
        alive = r.is_alive()
        st = bstate["stat"]
        if st.get("gflops"):
            cur.configure(text=f"{st['gflops']/1000:.2f} TFLOPS    Avg {st['avg_gflops']/1000:.2f} TFLOPS")
            bstate["peak"] = max(bstate["peak"], st["gflops"])
            rows = mon.snapshot()
            row = st.get("row", {})
            if b.mode != "cuda" and b.nv_idx is not None and b.nv_idx < len(rows):
                row = rows[b.nv_idx]
            power, limit, util, temp = (row.get(k) for k in ("power","limit","util","temp"))
            bstate["peak_w"] = max(bstate["peak_w"], power or 0., st.get("peak_w", 0.))
            items = []
            if power is not None:
                items.append(f"{power:.1f} W" + (f" / {limit:.0f} W" if limit else ""))
            if util is not None:
                items.append(f"{util:.0f}%")
            if temp is not None:
                items.append(f"{temp:.1f}℃")
            watts.configure(text="     ".join(items) or b.name)
            tag = f"N={st['n']}" if b.mode != "fma" else f"FMA × {b.gsize}"
            if b.mode == "cuda":
                tag += f"    {st['elapsed']:.0f} 秒"
            if not bstate["stop"].is_set():
                detail.configure(text=f"{tag}    {st['rounds']} 轮    峰值 {bstate['peak']/1000:.2f} TFLOPS    峰值功耗 {bstate['peak_w']:.1f} W")
            cap = MAX_AUTO_N_4060 if "4060" in b.name else MAX_AUTO_N
            if (b.mode == "sgemm" and auto_var.get() and util is not None and util < 88
                    and b.n < cap and not bstate["stop"].is_set()):
                r.grow_to = min(cap, max(b.n+1024, int(b.n*1.25)//64*64))
        if alive:
            root.after(250, b_tick)
            return
        watts.configure(text="本次测试已结束")
        summary = getattr(r, "summary", "已停止")
        if st.get("error"):
            summary = "停止原因：" + st["error"]
        detail.configure(text=summary + f"    峰值 {bstate['peak']/1000:.2f} TFLOPS")
        bstate.update(bench=None, runner=None, stop=None)
        start_btn.configure(state="normal")
        stop_btn.configure(state="disabled")
        controls_state()

    start_btn.configure(command=b_start)
    stop_btn.configure(command=b_stop)


    def on_close():
        if bstate["runner"] is not None:
            b_stop()
            root.after(150, on_close)
            return
        try:
            with open(CPU_STOP, "w", encoding="utf-8") as f:
                f.write("stop")
        except Exception:
            pass
        prefs["osd"] = bool(osd_var.get())
        prefs["drag"] = bool(drag_var.get())
        prefs["osd_pos"] = list(osd.pos)
        save_prefs(prefs)
        mon.alive = False
        cpumon.alive = False
        try:
            root.destroy()
        except Exception:
            pass

    root.protocol("WM_DELETE_WINDOW", on_close)

    tick()
    if osd_var.get():
        root.after(200, toggle_osd)
    root.mainloop()


def run_selftest():
    print("OpenCL 设备：")
    for i, d in enumerate(list_devices()):
        print(f"  [{i}] {d[0]}   NVIDIA={d[3]}")
    print("\nnvidia-smi 双卡读取：", read_smi())
    print("\nCPU 名称:", cpu_name_from_registry())
    try:
        import psutil
        print("psutil:", psutil.__version__, " 逻辑核:", psutil.cpu_count(logical=True),
              " 总利用率:", psutil.cpu_percent(interval=None), "%")
        f = psutil.cpu_freq()
        print("cpu_freq:", f)
    except Exception as e:
        print("psutil 不可用:", e)
    hp = read_cpu_helper()
    print("CPU 助手数据:", json.dumps(hp, ensure_ascii=False)[:500] if hp else "无（需要管理员助手）")
    for entry in list_devices():
        if entry[3] is None:
            continue
        print(f"\n=== {entry[0]} ===")
        try:
            b = Bench(entry, 1024)
            err, scale = b.verify(256)
            print(f"  正确性：最大误差 {err:.3e}（参考 {scale:.1f}）")
            b.alloc(4096)
            b.run_once()
            t0 = time.time()
            best = 0.0
            while time.time() - t0 < 5:
                flops, sec = b.run_once()
                best = max(best, flops / sec / 1e9)
            print(f"  N=4096 峰值 {best:.1f} GFLOPS")
            print("  监控：", read_smi()[entry[3]])
        except Exception as e:
            print("  失败：", e)
        try:
            b2 = Bench(entry, mode="fma")
            t0 = time.time()
            best2 = 0.0
            while time.time() - t0 < 5:
                flops, sec = b2.run_once()
                best2 = max(best2, flops / sec / 1e9)
            print(f"  FMA 烤机 iters={b2.iters} gsize={b2.gsize} 峰值 {best2:.1f} GFLOPS")
            print("  监控：", read_smi()[entry[3]])
        except Exception as e:
            print("  FMA 失败：", e)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        run_selftest()
    else:
        run_gui()
