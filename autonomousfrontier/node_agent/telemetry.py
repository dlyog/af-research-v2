# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Accelerator and host telemetry for the AutonomousFrontier node agent. Standard library only.

Every sampler returns the same record shape, so NVIDIA, Trainium and Apple silicon can be
shown side by side:

  {"kind": "cuda" | "neuron" | "mps" | "cpu",
   "util": {unit: percent}, "mem_used_gb", "mem_total_gb", "procs": [{"pid", "mem_gb"}],
   "power_w", "temp_c", ...}

NVIDIA data comes from nvidia-smi, Trainium data from neuron-monitor (both from cuda2neuron),
Apple silicon from ioreg (no sudo) and powermetrics (needs passwordless sudo).
"""
from __future__ import annotations

import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import threading
import time

GB = 1024 ** 3


def _num(value: str):
    value = value.strip()
    if not value or value.startswith("[") or value in ("N/A", "Not Supported"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


class HostReader:
    """CPU from /proc/stat deltas; memory from /proc/meminfo; compiler and process scan via ps."""

    def __init__(self) -> None:
        self._prev = None

    def cpu_pct(self) -> float | None:
        try:
            with open("/proc/stat") as f:
                fields = [float(x) for x in f.readline().split()[1:]]
        except OSError:
            return None
        idle, total = fields[3] + fields[4], sum(fields)
        prev, self._prev = self._prev, (idle, total)
        if not prev or total == prev[1]:
            return None
        return 100.0 * (1.0 - (idle - prev[0]) / (total - prev[1]))

    @staticmethod
    def memory() -> dict:
        info = {}
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    key, rest = line.split(":", 1)
                    info[key] = float(rest.split()[0]) * 1024
        except OSError:
            return {}
        total, avail = info.get("MemTotal"), info.get("MemAvailable")
        if not total:
            return {}
        return {"mem_total_gb": total / GB, "mem_avail_gb": (avail or 0) / GB,
                "mem_used_gb": (total - (avail or 0)) / GB}

    @staticmethod
    def processes() -> list[dict]:
        try:
            out = subprocess.run(["ps", "-eo", "pid=,ppid=,rss=,etimes=,args="], capture_output=True,
                                 text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        procs = []
        for line in out.splitlines():
            parts = line.split(None, 4)
            if len(parts) < 5:
                continue
            pid, ppid, rss, etimes, args = parts
            procs.append({"pid": int(pid), "ppid": int(ppid), "rss_gb": float(rss) * 1024 / GB,
                          "elapsed_s": int(etimes), "args": args})
        return procs

    def sample(self) -> tuple[dict, list[dict], list[dict]]:
        host = {"cpu_pct": self.cpu_pct(), **self.memory()}
        procs = self.processes()
        compilers = [{"pid": p["pid"], "rss_gb": p["rss_gb"], "elapsed_s": p["elapsed_s"], "cmd": p["args"][:160]}
                     for p in procs if "neuronx-cc" in p["args"] or "neuronx_cc" in p["args"]]
        return host, compilers, procs


class _Streamer(threading.Thread):
    """Runs a long-lived command and hands each output line to `on_line`."""

    def __init__(self, cmd: list[str], on_line) -> None:
        super().__init__(daemon=True)
        self.cmd, self.on_line, self.proc = cmd, on_line, None

    def run(self) -> None:
        while True:
            try:
                self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                             text=True, bufsize=1)
                for line in self.proc.stdout:
                    if line.strip():
                        self.on_line(line)
            except OSError:
                pass
            time.sleep(2)  # restart if the tool exits


class NeuronSampler:
    kind = "neuron"

    def __init__(self, state_dir: str) -> None:
        self.latest: dict = {}
        self.hardware: dict = {}
        config = {"period": "1s",
                  "neuron_runtimes": [{"tag_filter": ".*", "metrics": [
                      {"type": "neuroncore_counters"}, {"type": "memory_used"},
                      {"type": "neuron_runtime_vcpu_usage"}, {"type": "execution_stats"}]}],
                  "system_metrics": [{"type": "vcpu_usage"}, {"type": "memory_info"},
                                     {"type": "neuron_hw_counters"}]}
        path = os.path.join(state_dir, "neuron_monitor.json")
        with open(path, "w") as f:
            json.dump(config, f)
        binary = shutil.which("neuron-monitor") or "/opt/aws/neuron/bin/neuron-monitor"
        self.streamer = _Streamer([binary, "-c", path], self._on_line)
        self.streamer.start()

    def _on_line(self, line: str) -> None:
        try:
            doc = json.loads(line)
        except json.JSONDecodeError:
            return
        hw = doc.get("neuron_hardware_info") or {}
        if hw and not hw.get("error"):
            self.hardware = {"device_type": hw.get("neuron_device_type"), "core_version": hw.get("neuroncore_version"),
                             "devices": hw.get("neuron_device_count"), "cores_per_device": hw.get("neuroncore_per_device_count"),
                             "logical_core_config": hw.get("logical_neuroncore_config"),
                             "device_mem_gb": (hw.get("neuron_device_memory_size") or 0) / GB}
        util, flops, procs, dev_bytes = {}, {}, [], 0
        for rt in doc.get("neuron_runtime_data") or []:
            report = rt.get("report") or {}
            cores = ((report.get("neuroncore_counters") or {}).get("neuroncores_in_use")) or {}
            for core, c in cores.items():
                key = f"nc{core}"
                util[key] = util.get(key, 0.0) + float(c.get("neuroncore_utilization") or 0.0)
                flops[key] = flops.get(key, 0.0) + float(c.get("effective_flops") or 0.0)
            mem = (report.get("memory_used") or {})
            used = mem.get("neuron_runtime_used_bytes") or {}
            dev = float(used.get("neuron_device") or 0)
            dev_bytes += dev
            ex = (report.get("execution_stats") or {})
            lat = ((ex.get("latency_stats") or {}).get("total_latency")) or {}
            summ = ex.get("execution_summary") or {}
            errs = ex.get("error_summary") or {}
            procs.append({"pid": rt.get("pid"), "mem_gb": dev / GB, "host_mem_gb": float(used.get("host") or 0) / GB,
                          "graphs_loaded": len(mem.get("loaded_models") or []),
                          "executions": summ.get("completed"),
                          "exec_p50_ms": (lat.get("p50") or 0) * 1000, "exec_p99_ms": (lat.get("p99") or 0) * 1000,
                          "errors": sum(int(v or 0) for v in errs.values()),
                          "vcpu_pct": sum(float(v or 0) for v in (((report.get("neuron_runtime_vcpu_usage") or {})
                                                                    .get("vcpu_usage")) or {}).values())})
        total_cores = (self.hardware.get("devices") or 1) * (self.hardware.get("cores_per_device") or 0)
        for i in range(total_cores):
            util.setdefault(f"nc{i}", 0.0)
        self.latest = {"kind": "neuron", "util": dict(sorted(util.items())), "flops": flops, "procs": procs,
                       "mem_used_gb": dev_bytes / GB, "mem_total_gb": self.hardware.get("device_mem_gb"),
                       "t_sample": time.time()}

    def sample(self) -> dict:
        if self.latest and time.time() - self.latest.get("t_sample", 0) < 5:
            return self.latest
        return {"kind": "neuron", "util": {}, "procs": [], "stale": True}


class CudaSampler:
    kind = "cuda"
    FIELDS = "index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm,name"

    def __init__(self, state_dir: str) -> None:
        self.gpus: dict[str, dict] = {}
        self.procs: list[dict] = []
        self.hardware: dict = {}
        self.streamer = _Streamer(["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits",
                                   "-lms", "1000"], self._on_line)
        self.streamer.start()
        threading.Thread(target=self._proc_loop, daemon=True).start()

    def _on_line(self, line: str) -> None:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9 or not parts[0].isdigit():
            return
        idx = parts[0]
        self.hardware.setdefault("gpus", {})[idx] = parts[8]
        self.gpus[idx] = {"util": _num(parts[1]), "mem_util": _num(parts[2]), "mem_used_mb": _num(parts[3]),
                          "mem_total_mb": _num(parts[4]), "power_w": _num(parts[5]), "temp_c": _num(parts[6]),
                          "sm_clock_mhz": _num(parts[7]), "t": time.time()}

    def _proc_loop(self) -> None:
        while True:
            try:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                procs = []
                for line in out.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 2 and parts[0].isdigit():
                        mb = _num(parts[1])
                        procs.append({"pid": int(parts[0]), "mem_gb": (mb or 0) / 1024})
                self.procs = procs
            except (OSError, subprocess.SubprocessError):
                pass
            time.sleep(2)

    def sample(self) -> dict:
        util = {f"gpu{i}": g["util"] for i, g in sorted(self.gpus.items())}
        first = next(iter(self.gpus.values()), {})
        total_mb = sum(g["mem_total_mb"] or 0 for g in self.gpus.values())
        used_mb = sum(g["mem_used_mb"] or 0 for g in self.gpus.values())
        procs_gb = sum(p["mem_gb"] for p in self.procs)
        return {"kind": "cuda", "util": util, "procs": list(self.procs),
                # GB10 (unified memory) reports no device totals: fall back to the sum over processes.
                "mem_used_gb": used_mb / 1024 if used_mb else procs_gb,
                "mem_total_gb": total_mb / 1024 if total_mb else None,
                "power_w": first.get("power_w"), "temp_c": first.get("temp_c"),
                "sm_clock_mhz": first.get("sm_clock_mhz"), "mem_util": first.get("mem_util")}




class MacHostReader:
    """macOS host CPU and memory: ps and vm_stat, no sudo."""

    def sample(self) -> tuple[dict, list[dict], list[dict]]:
        host = {}
        try:
            ncpu = int(subprocess.run(["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True).stdout)
            out = subprocess.run(["ps", "-A", "-o", "%cpu="], capture_output=True, text=True, timeout=5).stdout
            host["cpu_pct"] = min(100.0, sum(float(x) for x in out.split()) / ncpu)
            total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
            vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
            page = int(re.search(r"page size of (\d+)", vm).group(1))
            pages = {k.strip(): int(v.strip(" .")) for k, v in
                     (line.split(":", 1) for line in vm.splitlines()[1:] if ":" in line)}
            avail = (pages.get("Pages free", 0) + pages.get("Pages inactive", 0)
                     + pages.get("Pages speculative", 0)) * page
            host.update(mem_total_gb=total / GB, mem_avail_gb=avail / GB, mem_used_gb=(total - avail) / GB)
        except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
            pass
        return host, [], []


class MpsSampler:
    """Apple silicon GPU: utilization and memory from ioreg; power, frequency and
    temperature from powermetrics when passwordless sudo allows it."""
    kind = "mps"

    def __init__(self, state_dir: str) -> None:
        self.power: dict = {}
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        self.hardware = {"chip": brand.stdout.strip() or "Apple silicon"}
        self.powermetrics = subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0
        if self.powermetrics:
            threading.Thread(target=self._power_loop, daemon=True).start()

    def _power_loop(self) -> None:
        while True:
            try:
                out = subprocess.run(["sudo", "-n", "powermetrics", "--samplers", "gpu_power,thermal",
                                      "-i", "1000", "-n", "1", "-f", "plist"],
                                     capture_output=True, timeout=10).stdout
                doc = plistlib.loads(out.split(b"\0")[0])
                gpu = doc.get("gpu") or {}
                self.power = {"power_w": (gpu.get("gpu_energy") or 0) / 1000 or None,
                              "freq_mhz": gpu.get("freq_hz", 0) / 1e6 if gpu.get("freq_hz") else None,
                              "thermal": doc.get("thermal_pressure")}
            except Exception:
                time.sleep(5)

    def sample(self) -> dict:
        util, used = None, None
        try:
            out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
                                 capture_output=True, text=True, timeout=5).stdout
            m = re.search(r'"Device Utilization %"=(\d+)', out)
            util = float(m.group(1)) if m else None
            m = re.search(r'"In use system memory"=(\d+)', out)
            used = int(m.group(1)) / GB if m else None
        except (OSError, subprocess.SubprocessError):
            pass
        return {"kind": "mps", "util": {"gpu0": util} if util is not None else {}, "procs": [],
                "mem_used_gb": used, "mem_total_gb": None, "power_w": self.power.get("power_w"),
                "freq_mhz": self.power.get("freq_mhz"), "thermal": self.power.get("thermal")}


class CpuSampler:
    kind = "cpu"
    hardware: dict = {}

    def __init__(self, state_dir: str) -> None:
        pass

    def sample(self) -> dict:
        return {"kind": "cpu", "util": {}, "procs": []}


def make_sampler(kind: str, state_dir: str):
    return {"neuron": NeuronSampler, "cuda": CudaSampler, "mps": MpsSampler}.get(kind, CpuSampler)(state_dir)


def make_host_reader():
    return MacHostReader() if platform.system() == "Darwin" else HostReader()


def detect_kind() -> str:
    if shutil.which("neuron-monitor") or os.path.exists("/opt/aws/neuron/bin/neuron-monitor"):
        return "neuron"
    if shutil.which("nvidia-smi"):
        return "cuda"
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mps"
    return "cpu"


# What each kind of node reports, shown by `af <node> agent install` and the UI.
CAPABILITIES = {
    "host": ["CPU utilization %", "host memory used / total (GB)"],
    "cuda": ["GPU utilization % per GPU", "GPU memory used (GB)", "memory-controller utilization %",
             "power (W)", "temperature (C)", "SM clock (MHz)", "processes using the GPU"],
    "neuron": ["NeuronCore utilization % per core", "effective FLOP/s per core", "device memory used / total (GB)",
               "per-process execution latency p50 / p99", "execution errors", "Neuron compiler processes"],
    "mps": ["GPU utilization %", "GPU memory in use (GB)",
            "GPU power (W), frequency, thermal pressure (with passwordless sudo for powermetrics)"],
    "cpu": [],
    "training": ["TRAINING or IDLE", "active run name and elapsed time", "step, loss, tokens/s from the run log"],
}
