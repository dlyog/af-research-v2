# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""CUDA to AWS Neuron (Trainium) migration: scan a training script, hand the port to a coding
agent, and compare the result on both kinds of hardware.

The Neuron way of doing each thing follows the bundled aws-baseline profile, which runs on CUDA,
Neuron, Apple silicon and CPU from one train.py (native torch-neuronx: the "neuron" device and
process-group backend, torch.compile with backend="neuron", bf16 compute, NKI kernels with an
eager fallback).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# (id, pattern, severity, what it is, the Neuron way). Severity: blocker (no Neuron equivalent:
# must be replaced), change (needs a device-aware branch), check (may work; verify speed/numerics).
RULES = [
    ("cuda-graphs", r"torch\.cuda\.(CUDAGraph|graphs?\b|make_graphed_callables)", "blocker",
     "CUDA graphs", "remove; torch.compile(backend=\"neuron\") already captures the whole graph"),
    ("cuda-streams", r"torch\.cuda\.(Stream|Event|stream)\b", "blocker",
     "CUDA streams and events", "remove; Neuron schedules the compiled graph itself"),
    ("triton", r"^\s*import\s.*\btriton\b|^\s*from\s+triton\b|@triton\.(jit|autotune)", "blocker",
     "Triton kernels", "rewrite as an NKI kernel (nki.jit), keeping a PyTorch eager fallback "
     "as the baseline does for its ReLU² kernel"),
    ("flash-attn", r"flash_attn|xformers", "blocker",
     "flash-attn / xFormers", "F.scaled_dot_product_attention (the baseline's attention), "
     "or an NKI attention kernel for speed"),
    ("cuda-only-lib", r"^\s*(import\s.*|from\s+)\b(bitsandbytes|apex|transformer_engine|deepspeed|cupy)\b",
     "blocker", "CUDA-only library", "drop it, or use the plain PyTorch equivalent"),
    ("device-cuda", r"\.cuda\(|device\s*=\s*['\"]cuda|torch\.device\(\s*['\"]cuda", "change",
     "hard-coded CUDA device", "detect the device (the baseline's detect_device_type) and use "
     "torch.device(\"neuron\") on Trainium"),
    ("nccl", r"['\"]nccl['\"]", "change",
     "NCCL process group", "dist.init_process_group(\"neuron\") on Trainium"),
    ("cuda-sync", r"torch\.cuda\.synchronize", "change",
     "CUDA synchronize", "torch.neuron.synchronize() on Trainium (the baseline's synchronize())"),
    ("cuda-device-api", r"torch\.cuda\.(set_device|device_count|current_device|get_device_name|"
     r"is_bf16_supported)", "change",
     "CUDA device queries", "branch on the device type; on Trainium the device is just \"neuron\" "
     "and each torchrun process gets its own NeuronCore"),
    ("cuda-memory", r"torch\.cuda\.(memory_allocated|max_memory_allocated|reset_peak_memory_stats|"
     r"empty_cache|memory_reserved|mem_get_info)", "change",
     "CUDA memory statistics", "guard them by device type; on Trainium read device memory from the "
     "af node agent (af metrics) or neuron-monitor"),
    ("amp", r"torch\.cuda\.amp|GradScaler|torch\.autocast\(\s*['\"]cuda|autocast\(", "change",
     "CUDA automatic mixed precision", "compute in bf16 directly (the baseline's compute_dtype_for); "
     "bf16 needs no GradScaler"),
    ("inductor", r"backend\s*=\s*['\"]inductor['\"]|mode\s*=\s*['\"](max-autotune[\w-]*|reduce-overhead)['\"]",
     "change", "Inductor-specific compile options", "torch.compile(model, backend=\"neuron\", dynamic=False)"),
    ("dynamic-shapes", r"mark_dynamic|dynamic\s*=\s*True", "change",
     "dynamic shapes", "keep shapes static: Neuron compiles once per shape, so fix batch and "
     "sequence length and pad or drop the last partial batch"),
    ("compile", r"torch\.compile\((?![^)]*backend)", "check",
     "torch.compile without a backend", "pass backend=\"neuron\" on Trainium (Inductor is the default)"),
    ("cudnn", r"torch\.backends\.(cudnn|cuda)\.", "check",
     "cuDNN / CUDA backend flags", "no effect on Neuron; guard or drop"),
    ("fp16", r"torch\.(float16|half)\b|\.half\(\)", "check",
     "fp16", "prefer bf16 on Trainium"),
]

# A line that checks the device itself, or sits inside an if/elif/try that does, is already
# device-aware: reported, but as "guarded".
GUARD = re.compile(r"""(device(_type|\.type)?\s*==\s*['"](cuda|neuron)['"]|torch\.cuda\.is_available\(\)|"""
                   r"""['"]cuda['"]\s+(in|==)|^\s*(el)?if\s+.*\b(cuda|neuron)\b|_HAS_NKI)""")


def _enclosing(lines: list[str], i: int) -> list[str]:
    """The lines that open the blocks line i is in (its if/for/def/... ancestors), innermost first."""
    def indent(s):
        return len(s) - len(s.lstrip())
    out, level = [], indent(lines[i])
    for j in range(i - 1, -1, -1):
        s = lines[j]
        if s.strip() and not s.lstrip().startswith("#") and indent(s) < level:
            out.append(s)
            level = indent(s)
            if s.lstrip().startswith(("else", "elif")):   # the if/elif chain this branch belongs to
                for k in range(j - 1, -1, -1):
                    above = lines[k]
                    if above.strip() and indent(above) == level and above.lstrip().startswith(("if ", "elif ")):
                        out.append(above)
                        if above.lstrip().startswith("if "):
                            break
                    elif above.strip() and indent(above) < level:
                        break
            if level == 0:
                break
    return out


@dataclass
class Finding:
    line: int
    rule: str
    severity: str
    what: str
    neuron: str
    text: str
    guarded: bool


def _string_lines(text: str) -> set:
    """Line numbers (1-based) covered by multi-line string literals: docstrings are prose, not code."""
    import io
    import tokenize
    inside = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.STRING and tok.end[0] > tok.start[0]:
                inside.update(range(tok.start[0], tok.end[0] + 1))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return inside


def scan(text: str) -> list[Finding]:
    lines = text.splitlines()
    strings = _string_lines(text)
    found = []
    for i, line in enumerate(lines):
        code = line.split("#", 1)[0]
        if not code.strip() or (i + 1) in strings:
            continue
        for rule, pattern, severity, what, neuron in RULES:
            if re.search(pattern, code):
                guarded = any(GUARD.search(s.split("#", 1)[0]) for s in [line, *_enclosing(lines, i)])
                found.append(Finding(i + 1, rule, severity, what, neuron, line.strip()[:100], guarded))
                break  # one finding per line: the first (most severe) rule
    return found


def report(findings: list[Finding], name: str) -> str:
    """Plain text: what blocks Neuron, what needs a device branch, what to check."""
    todo = [f for f in findings if not f.guarded]
    out = [f"{name}: {len(todo)} to migrate"
           f" ({sum(f.severity == 'blocker' for f in todo)} blocker, "
           f"{sum(f.severity == 'change' for f in todo)} change, {sum(f.severity == 'check' for f in todo)} check)"
           f"; {len(findings) - len(todo)} already device-guarded"]
    for severity in ("blocker", "change", "check"):
        group = [f for f in todo if f.severity == severity]
        if group:
            out.append(f"\n{severity.upper()}")
        for f in group:
            out.append(f"  line {f.line:<5} {f.what}: {f.text}")
            out.append(f"             -> {f.neuron}")
    if not todo:
        out.append("\nNothing CUDA-only outside device guards. Next: af migrate parity CUDA_NODE NEURON_NODE")
    out.append("\nLaunch on trn2.3xlarge: NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=4 "
               "{script} (see configs/af.json.example.trn2); add --compile in the profile's launch args.")
    return "\n".join(out)


def goal(profile: str, source_profile: str, scan_report: str, node: str) -> str:
    """The migration goal handed to a coding agent by `af migrate start`."""
    return f"""Port the training profile {profile} (copied from {source_profile}, which runs on CUDA) to AWS Neuron
(Trainium) on node {node}, keeping it working on CUDA as well.

Work in this order, one af run per step:
1. Make it run: fix every BLOCKER and CHANGE in the scan below, with device-aware branches like the
   aws-baseline profile's train.py (detect_device_type, init_runtime, synchronize, compute_dtype_for).
   Add "neuron" to "platforms" in profiles/{profile}/profile.json and the Neuron launch arguments
   (e.g. "--compile") under "launch". Prove it with a short run: af run 3min --node {node}.
2. Parity: af migrate parity <cuda node> {node} 10min, then af compare on the two runs. Explain any gap
   in the metric (numerics, dtype, shapes) before optimizing.
3. Speed: read af knowledge code neuron --helped and af knowledge notes neuron first; change one
   thing per run and keep what helps.
Record what you learned with af note after each run.

Scan of {profile}/train.py (af migrate scan):
{scan_report}"""
