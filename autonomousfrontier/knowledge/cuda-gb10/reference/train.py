# Copyright 2026 DLYog Lab Research Services LLC
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by DLYog Lab Research Services LLC, 2026: the reference implementation of the neuron-trn2
# Table of Knowledge recipe (a GPT-style model trained for 30 minutes on one Trainium2 chip). It runs in
# af's aws-baseline profile: af knowledge reference neuron-trn2 --to profiles/aws-baseline/train.py
# Reference implementation of the cuda-gb10 Table of Knowledge: the neuron-trn2 reference adapted to one
# NVIDIA GB10 (exact fused-SDPA attention with the sink, a 65,536-token batch, a 10 s end-of-run reserve).
# af knowledge reference cuda-gb10 --to profiles/aws-baseline/train.py
from __future__ import annotations
import argparse
import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
# Proxy for process launch, captured before the heavy imports below. Used to
# align the self-managed budget clock with the runner's startup allowance.
_PROCESS_STARTED = time.monotonic()
# neuronx-cc --distribution-strategy=llm-training (scheduling only; +0.45% speed in screen and full run).
os.environ["NEURON_CC_FLAGS"] = (os.environ.get("NEURON_CC_FLAGS", "") + " --distribution-strategy=llm-training").strip()
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from prepare import (
    EVAL_TIMEOUT_SECONDS,
    TOKENIZER_VOCAB_SIZE,
    TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS,
    TRAIN_STARTUP_STEPS_EXCLUDED,
    TRAIN_TIME_BUDGET_SECONDS,
    Tokenizer,
    causality_check,
    ensure_tokenizer,
    evaluate_bpb,
    get_dist_info,
    make_dataloader,
    print0,
    record_step_boundary,
)



# TRAINIUM_EXTERNAL_CONFIG_V1
# Every declared tunable is loaded from the trial's immutable JSON config.
# Hyperparameters embedded directly in train.py

SEED = 42
EMBEDDING_BETAS = [0.8, 0.99]
HEAD_BETAS = [0.8, 0.96]
ATTN_SINK_LR = 0.01   # Adam LR of the per-head sink logits (zero init = softmax off-by-one)
ATTN_GATE_LR = 0.001   # 's gate (Qiu et al.); +0.000524 at -4.1% speed on 47, so ~-0.001 intrinsic
SCALAR_BETAS = [0.9, 0.95]
BIGRAM_BETAS = [0.85, 0.95]
EMBEDDING_WEIGHT_DECAY = 0.001
HEAD_WEIGHT_DECAY = 0.01
SCALAR_WEIGHT_DECAY = 0.0
BIGRAM_WEIGHT_DECAY = 0.0035   # retest above 0.0025 now that Muon WD is 0.01
ADAM_EPS = 1e-10
MUON_BETA2 = 0.89   # retest on 58 -0.00127 vs its lineage parent, never on a the best model )
MUON_NS_STEPS = 5
MUON_MOMENTUM_START = 0.80   # lower start after the longer low-momentum ramp won (warmup 350: -0.00047; 400 tied)
MUON_MOMENTUM_END = 0.89   # parabola through 0.85/0.88/0.90/0.95 bottoms near 0.89
MUON_MOMENTUM_WARMUP = 350   # retest on 59 -0.00127 vs its lineage parent, never on a the best model )
TOKENIZER_THREADS = 4
TOKENIZER_BATCH_SIZE = 128
COMPUTE_PRECISION = 'bf16'
# Settings of the reference configuration
# Train directly at the trusted scorer's 1024-token context.
# No 2048/4096 curriculum; no local-attention branch; same architecture at train/eval.
SEQ_LEN = 1024
DEPTH = 5
ASPECT_RATIO = 180
HEAD_DIM = 128
DEVICE_BATCH_SIZE = 32
TOTAL_BATCH_SIZE = 65536
NUM_STEPS = 1000000
TIME_BUDGET = 1800   # seconds of training (a plain value, so af run 3min can set it)
MAX_TRAIN_SECONDS = TIME_BUDGET
CHECKPOINT_RESERVE_SECONDS = 10.0

STARTUP_LAUNCH_MARGIN_SECONDS = 30.0
LOGIT_SOFTCAP = 15.0   # retest on the fixed head gradient (oa26 near-tie was pre-fix)
EMBEDDING_LR = 0.20
UNEMBEDDING_LR = 0.002
MATRIX_LR = 0.05
SCALAR_LR = 0.3
WEIGHT_DECAY = 0.0125   # retest on 45 (pipelined, ~2% more tokens); flat on 43
ATTN_WEIGHT_DECAY = 0.010   # attention (Q/K/V/O) Muon decay; MLP keeps WEIGHT_DECAY tried this split but the loop reset every group)
WARMUP_STEPS = 20
GRAD_CLIP = 0.0
WARMDOWN_RATIO = 0.625   # warmdown direction continued after the 0.60 win (51)
FINAL_LR_FRAC = 0.025   # parabola through 0.01/0.02/0.03 bottoms near 0.025
MLP_DIM = 10240   # still wider MLP on the best model
USE_BIGRAM_HASH = True
BIGRAM_VOCAB_SIZE = 524288
BIGRAM_DIM = 256
BIGRAM_LR = 0.50
BIGRAM_INIT_LAMBDA = 0.05
USE_SMEAR = False
SMEAR_INIT_LAMBDA = 0.05
USE_NONZERO_VO_INIT = True
VO_INIT_STD_MULT = 0.51718
QK_INIT_MULT = 0.55148
USE_QK_PAIR_MUON = True
# EXPERIMENT: first-layer value residual, fixed 50/50 mixture.
# Layer 1 is unchanged; layers 2+ mix their own V with layer 1's raw V.
# No new parameters. False restores the baseline attention computation.
USE_VALUE_RESIDUAL = False
ADAM_ACCUM_STEPS = 1
EARLY_TOTAL_BATCH_SIZE = 65536
FULL_TOTAL_BATCH_SIZE = 65536
BATCH_GROW_PROGRESS = 0.0
USE_SEQ_CURRICULUM = False
SHORT_SEQ_LEN = 1024
SHORT_DEVICE_BATCH_SIZE = 32
LONG_SEQ_LEN = 1024
LONG_DEVICE_BATCH_SIZE = 32   # ga 2 -> 1; valid now that the head-gradient scatter is fixed
LONG_CONTEXT_PROGRESS = 0.0
WARM_BOTH_CONTEXTS_DURING_STARTUP = False
# Scorer alignment: prepare.py eval-public defaults.
EVAL_SEQ_LEN = 1024
EVAL_DEVICE_BATCH_SIZE = 1
def neuron_available() -> bool:
    try:
        torch.device("neuron")
        return True
    except Exception:
        return False

def detect_device_type(requested: str = "") -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if neuron_available():
        return "neuron"
    return "cpu"

def init_runtime(device_type: str):
    assert device_type in {"cpu", "cuda", "neuron"}
    torch.manual_seed(SEED)
    ddp, rank, local_rank, world_size = get_dist_info()
    if ddp and device_type == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    elif ddp and device_type == "neuron":
        dist.init_process_group("neuron")
        device = torch.device("neuron")
    elif ddp:
        dist.init_process_group("gloo")
        device = torch.device("cpu")
    else:
        device = torch.device(device_type)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return ddp, rank, local_rank, world_size, device

def cleanup_runtime() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "neuron" and hasattr(torch, "neuron"):
        torch.neuron.synchronize()

def compute_dtype_for(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "neuron":
        return torch.bfloat16 if COMPUTE_PRECISION == "bf16" else torch.float32
    return torch.float32

# -----------------------------------------------------------------------------
# Model
@dataclass
class GPTConfig:
    sequence_len: int
    vocab_size: int
    n_layer: int
    n_head: int
    n_embd: int

COMPUTE_DTYPE: torch.dtype = torch.bfloat16

def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))

_NKI_PARTITION = 128
_NKI_LOGICAL_CORES = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))

def _nki_row_grid(rows: int) -> int:
    # Use both physical cores of LNC2 when the row tiles split evenly.
    # A one-program fallback keeps smaller supported shapes fully covered.
    return 2 if _NKI_LOGICAL_CORES == 2 and rows % (2 * _NKI_PARTITION) == 0 else 1

try:
    import nki
    import nki.language as nl
    import nki.isa as nisa
    @nki.jit
    def _relu_sq_fwd(x):
        """Fused y = relu(x)**2 for a 2-D [M, N] tensor, tiled over rows."""
        M, N = x.shape
        out = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
        tiles_per_program = ((M + _NKI_PARTITION - 1) // _NKI_PARTITION) // nl.num_programs(0)
        first_tile = nl.program_id(0) * tiles_per_program
        for t in nl.affine_range(tiles_per_program):
            rows = nl.ds((first_tile + t) * _NKI_PARTITION, _NKI_PARTITION)
            xb = nl.ndarray((_NKI_PARTITION, N), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=xb, src=x[rows])
            rb = nl.ndarray((_NKI_PARTITION, N), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rb, data=xb, op0=nl.maximum, operand0=0.0)  # relu
            yb = nl.ndarray((_NKI_PARTITION, N), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=yb, data1=rb, data2=rb, op=nl.multiply)     # square
            nisa.dma_copy(dst=out[rows], src=yb)
        return out
    @nki.jit
    def _relu_sq_bwd(x, grad_out):
        """Backward of relu(x)**2: grad_in = grad_out * 2 * relu(x)."""
        M, N = x.shape
        tile_n = 2048 if N % 2048 == 0 else N
        out = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
        tiles_per_program = ((M + _NKI_PARTITION - 1) // _NKI_PARTITION) // nl.num_programs(0)
        first_tile = nl.program_id(0) * tiles_per_program
        for t in nl.affine_range(tiles_per_program):
            rows = nl.ds((first_tile + t) * _NKI_PARTITION, _NKI_PARTITION)
            for col_tile in nl.affine_range(N // tile_n):
                cols = nl.ds(col_tile * tile_n, tile_n)
                xb = nl.ndarray((_NKI_PARTITION, tile_n), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=xb, src=x[rows, cols])
                gb = nl.ndarray((_NKI_PARTITION, tile_n), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=gb, src=grad_out[rows, cols])
                rb = nl.ndarray((_NKI_PARTITION, tile_n), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=rb, data=xb, op0=nl.maximum, operand0=0.0)   # relu(x)
                two_r = nl.ndarray((_NKI_PARTITION, tile_n), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=two_r, data=rb, op0=nl.multiply, operand0=2.0)
                yb = nl.ndarray((_NKI_PARTITION, tile_n), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=yb, data1=two_r, data2=gb, op=nl.multiply)
                nisa.dma_copy(dst=out[rows, cols], src=yb)
        return out
    # Construct LNC2 Kernel objects before torch.compile traces a callsite.
    _relu_sq_fwd_lnc2 = _relu_sq_fwd[2]
    _relu_sq_bwd_lnc2 = _relu_sq_bwd[2]

    class _ReluSquaredNKI(torch.autograd.Function):

        @staticmethod
        def forward(ctx, x):
            flat_x = x.reshape(-1, x.shape[-1])
            kernel = _relu_sq_fwd_lnc2 if _nki_row_grid(flat_x.shape[0]) == 2 else _relu_sq_fwd
            y = kernel(flat_x).reshape(x.shape)
            ctx.save_for_backward(x)
            return y
        @staticmethod
        def backward(ctx, grad_out):
            (x,) = ctx.saved_tensors
            flat_x = x.reshape(-1, x.shape[-1])
            flat_g = grad_out.reshape(-1, x.shape[-1]).contiguous()
            kernel = _relu_sq_bwd_lnc2 if _nki_row_grid(flat_x.shape[0]) == 2 else _relu_sq_bwd
            return kernel(flat_x, flat_g).reshape(x.shape)
    _HAS_NKI = True
except Exception:  # nki unavailable (e.g. CPU/GPU dev box) -- eager path still works
    _HAS_NKI = False

# oa56: preserve the bf16 projection boundary while fusing its relu-squared epilogue.
if _HAS_NKI:
    @nki.jit
    def _mlp_projection_relu(xt, weight):
        K, M = xt.shape
        N, _ = weight.shape
        programs = nl.num_programs(0)
        local_n = N // programs
        assert K % 128 == 0 and M % 128 == 0 and local_n % 512 == 0
        pre = nl.ndarray((M, N), dtype=xt.dtype, buffer=nl.shared_hbm)
        out = nl.ndarray((M, N), dtype=xt.dtype, buffer=nl.shared_hbm)
        first_col = nl.program_id(0) * local_n
        # Each physical core owns half the output columns. Its 10 MiB weight
        # slab stays in SBUF and is reused across every token-row tile.
        weight_cache = nl.ndarray((128, K // 128, local_n), dtype=weight.dtype, buffer=nl.sbuf)
        # Hardware DMA transpose accepts a leading extent16 and a trailing
        # multiple of128. Reshape access patterns preserve all weight values.
        nisa.dma_transpose(
            dst=weight_cache.ap(pattern=[[(K // 128) * local_n, 128],
                [local_n, K // 128], [16, local_n // 16], [1, 16]]),
            src=weight.ap(pattern=[[K, 16], [128, K // 128],
                [16 * K, local_n // 16], [1, 128]], offset=first_col * K),
            axes=(3, 1, 2, 0), dge_mode=nisa.dge_mode.hwdge,
        )
        for mi in nl.affine_range(M // 128):
            rows = nl.ds(mi * 128, 128)
            input_cache = nl.ndarray((128, K // 128, 128), dtype=xt.dtype, buffer=nl.sbuf)
            for ki in nl.affine_range(K // 128):
                kk = nl.ds(ki * 128, 128)
                nisa.dma_copy(dst=input_cache[:, ki, :], src=xt[kk, rows])
            for ni in nl.affine_range(local_n // 512):
                local_cols = nl.ds(ni * 512, 512)
                cols = nl.ds(first_col + ni * 512, 512)
                acc = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                for ki in nl.affine_range(K // 128):
                    nisa.nc_matmul(dst=acc, stationary=input_cache[:, ki, :], moving=weight_cache[:, ki, local_cols])
                u = nl.ndarray((128, 512), dtype=xt.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=u, src=acc)
                nisa.dma_copy(dst=pre[rows, cols], src=u)
                positive = nl.ndarray((128, 512), dtype=xt.dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=positive, data=u, op0=nl.maximum, operand0=0.0)
                y = nl.ndarray((128, 512), dtype=xt.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=y, data1=positive, data2=positive, op=nl.multiply)
                nisa.dma_copy(dst=out[rows, cols], src=y)
        return pre, out

    _mlp_projection_relu_lnc2 = _mlp_projection_relu[2]
    _mlp_projection_relu_lnc1 = _mlp_projection_relu[1]

    class _MLPProjectionReluSquaredNKI(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight):
            flat = x.reshape(-1, x.shape[-1])
            mlp_kernel = _mlp_projection_relu_lnc2 if _NKI_LOGICAL_CORES == 2 else _mlp_projection_relu_lnc1
            pre, out = mlp_kernel(flat.transpose(0, 1).contiguous(), weight.contiguous())
            ctx.save_for_backward(flat, weight, pre)
            ctx.input_shape = x.shape
            return out.reshape(*x.shape[:-1], weight.shape[0])

        @staticmethod
        def backward(ctx, grad_out):
            x, weight, pre = ctx.saved_tensors
            bwd_kernel = _relu_sq_bwd_lnc2 if _nki_row_grid(pre.shape[0]) == 2 else _relu_sq_bwd
            grad = bwd_kernel(pre, grad_out.reshape(pre.shape).contiguous())
            return torch.matmul(grad, weight).reshape(ctx.input_shape), torch.matmul(grad.transpose(0, 1), x)

if neuron_available():
    assert _HAS_NKI, "oa56 MLP kernel unavailable"
    print0("oa56_mlp_cached: NKI projection+relu2 active; bf16 projection boundary preserved")

# --- fused softcap cross-entropy loss head ---


try:
    import nki
    import nki.language as nl
    import nki.isa as nisa

    _LOSS_PARTITION = 128
    # Free-dimension tile. 128 x 1024 fp32 is 512 KB per SBUF buffer, so the deepest
    # kernel below holds well inside the 24 MiB SBUF while keeping DMA descriptors large.
    # Tiling inside the kernel (rather than unrolling a Python loop over vocabulary
    # chunks) also keeps the Neuron graph small: Gemini's chunked-CE candidate, which
    # unrolls in Python, compiled for over 15 minutes without reaching a training step.
    _LOSS_FREE = 1024

    @nki.jit
    def _softcap_expsum(u, cap):
        """Row sums of exp(cap*tanh(u/cap) - cap), fp32, over the whole vocabulary.

        `u` is the [M, N] pre-activation logit tensor. Only the [M, 1] result reaches
        HBM; the fp32 softcapped logits exist solely inside SBUF, one tile at a time.
        """
        M, N = u.shape
        blocks = (N + _LOSS_FREE - 1) // _LOSS_FREE
        out = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        tiles_per_program = ((M + _LOSS_PARTITION - 1) // _LOSS_PARTITION) // nl.num_programs(0)
        first_tile = nl.program_id(0) * tiles_per_program
        for tile in nl.affine_range(tiles_per_program):
            rows = nl.ds((first_tile + tile) * _LOSS_PARTITION, _LOSS_PARTITION)
            # One partial per free-dimension block, reduced once at the end. Writing
            # separate partials avoids an in-place accumulate, which would make dst and
            # data alias inside a single ISA instruction.
            parts = nl.ndarray((_LOSS_PARTITION, blocks), dtype=nl.float32, buffer=nl.sbuf)
            for block in nl.affine_range(blocks):
                cols = nl.ds(block * _LOSS_FREE, _LOSS_FREE)
                ub = nl.ndarray((_LOSS_PARTITION, _LOSS_FREE), dtype=u.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=ub, src=u[rows, cols])
                zb = nl.ndarray((_LOSS_PARTITION, _LOSS_FREE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(zb, nl.tanh, ub, scale=1.0 / cap)
                eb = nl.ndarray((_LOSS_PARTITION, _LOSS_FREE), dtype=nl.float32, buffer=nl.sbuf)
                # exp(cap*z - cap) and the free-axis reduction in one Scalar Engine op.
                nisa.activation(eb, nl.exp, zb, scale=cap, bias=-cap,
                                reduce_op=nl.add, reduce_res=parts[:, nl.ds(block, 1)])
            acc = nl.ndarray((_LOSS_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
            summed = nl.ndarray((_LOSS_PARTITION, blocks), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(summed, nl.copy, parts, reduce_op=nl.add, reduce_res=acc)
            nisa.dma_copy(dst=out[rows], src=acc)
        return out

    @nki.jit
    def _softcap_grad(u, lse, cap):
        """d(loss)/d(u) over the whole vocabulary, excluding the one-hot target term.

        Returns p * (1 - z^2) where z = tanh(u/cap) and p = exp(cap*z - lse), i.e. the
        softmax probability times the softcap derivative. z is recomputed from u rather
        than read back from a stored [rows, V] tensor.
        """
        M, N = u.shape
        out = nl.ndarray((M, N), dtype=u.dtype, buffer=nl.shared_hbm)
        tiles_per_program = ((M + _LOSS_PARTITION - 1) // _LOSS_PARTITION) // nl.num_programs(0)
        first_tile = nl.program_id(0) * tiles_per_program
        for tile in nl.affine_range(tiles_per_program):
            rows = nl.ds((first_tile + tile) * _LOSS_PARTITION, _LOSS_PARTITION)
            lb = nl.ndarray((_LOSS_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lb, src=lse[rows])
            neg = nl.ndarray((_LOSS_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg, data=lb, op0=nl.multiply, operand0=-1.0)
            for block in nl.affine_range((N + _LOSS_FREE - 1) // _LOSS_FREE):
                cols = nl.ds(block * _LOSS_FREE, _LOSS_FREE)
                ub = nl.ndarray((_LOSS_PARTITION, _LOSS_FREE), dtype=u.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=ub, src=u[rows, cols])
                zb = nl.ndarray((_LOSS_PARTITION, _LOSS_FREE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(zb, nl.tanh, ub, scale=1.0 / cap)
                # p = exp(cap*z - lse); the per-row lse rides in as the activation bias.
                pb = nl.ndarray((_LOSS_PARTITION, _LOSS_FREE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(pb, nl.exp, zb, scale=cap, bias=neg)
                # sech^2 = 1 - z^2, then g = p * sech^2, all inside SBUF.
                sq = nl.ndarray((_LOSS_PARTITION, _LOSS_FREE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=sq, data1=zb, data2=zb, op=nl.multiply)
                dz = nl.ndarray((_LOSS_PARTITION, _LOSS_FREE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=dz, data=sq, op0=nl.multiply, operand0=-1.0,
                                   op1=nl.add, operand1=1.0)
                gb = nl.ndarray((_LOSS_PARTITION, _LOSS_FREE), dtype=u.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=gb, data1=pb, data2=dz, op=nl.multiply)
                nisa.dma_copy(dst=out[rows, cols], src=gb)
        return out

    _softcap_expsum_lnc2 = _softcap_expsum[2]
    _softcap_grad_lnc2 = _softcap_grad[2]

    # Measured: the compiler's own lowering of the softcap loss is faster than these NKI kernels
    # (0.3948 vs 0.4019 s/step), so they stay defined but unused.
    _HAS_LOSS_NKI = False
except Exception:  # NKI unavailable (CPU dev box); the eager path below still runs.
    _HAS_LOSS_NKI = False


# one-pass NKI kernel for the softcapped cross-entropy logit gradient (loss head backward):
# g = exp(cap*z - lse) * (1 - z^2) * rs - [col == target] * rh with z = tanh(u/cap), rs = keep*scale and
# rh = sech^2(target)*keep*scale per row. Replaces the compiler's elementwise chain over the [rows, vocab] logits.
USE_NKI_CE_GRAD = True
_CE_CAP = LOGIT_SOFTCAP
_CE_FB = 1024
if _HAS_NKI:
    @nki.jit
    def _ce_grad(u, lse, tgt, rs, rh):
        """u [M, V] bf16; lse, tgt (target index as fp32), rs, rh: [M, 1] fp32. Returns g [M, V] (u.dtype)."""
        M, V = u.shape
        g = nl.ndarray((M, V), dtype=u.dtype, buffer=nl.shared_hbm)
        tiles = M // _NKI_PARTITION // nl.num_programs(0)
        first = nl.program_id(0) * tiles
        col = nl.ndarray((_NKI_PARTITION, _CE_FB), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=col, pattern=[[1, _CE_FB]], offset=0, channel_multiplier=0)
        for ti in nl.affine_range(tiles):
            rows = nl.ds((first + ti) * _NKI_PARTITION, _NKI_PARTITION)
            row = nl.ndarray((_NKI_PARTITION, 4), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=row[:, nl.ds(0, 1)], src=lse[rows, :])
            nisa.dma_copy(dst=row[:, nl.ds(1, 1)], src=tgt[rows, :])
            nisa.dma_copy(dst=row[:, nl.ds(2, 1)], src=rs[rows, :])
            nisa.dma_copy(dst=row[:, nl.ds(3, 1)], src=rh[rows, :])
            neg = nl.ndarray((_NKI_PARTITION, 4), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg, data=row, op0=nl.multiply, operand0=-1.0)
            for c in range(V // _CE_FB):
                cols = nl.ds(c * _CE_FB, _CE_FB)
                ub = nl.ndarray((_NKI_PARTITION, _CE_FB), dtype=u.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=ub, src=u[rows, cols])
                z = nl.ndarray((_NKI_PARTITION, _CE_FB), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=z, op=nl.tanh, data=ub, scale=1.0 / _CE_CAP)
                p = nl.ndarray((_NKI_PARTITION, _CE_FB), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=p, op=nl.exp, data=z, scale=_CE_CAP, bias=neg[:, nl.ds(0, 1)])
                zz = nl.ndarray((_NKI_PARTITION, _CE_FB), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=zz, op=nl.square, data=z)
                w = nl.ndarray((_NKI_PARTITION, _CE_FB), dtype=nl.float32, buffer=nl.sbuf)
                # rs * (1 - z^2) = copy(-rs * z^2 + rs) on the Scalar Engine no GpSimd)
                nisa.activation(dst=w, op=nl.copy, data=zz, scale=neg[:, nl.ds(2, 1)], bias=row[:, nl.ds(2, 1)])
                tc = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=tc, data=row[:, nl.ds(1, 1)], op0=nl.subtract, operand0=float(c * _CE_FB))
                h = nl.ndarray((_NKI_PARTITION, _CE_FB), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=h, data=col, op0=nl.equal, operand0=tc, op1=nl.multiply,
                                   operand1=row[:, nl.ds(3, 1)])
                t = nl.ndarray((_NKI_PARTITION, _CE_FB), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=t, data1=p, data2=w, op=nl.multiply)
                gb = nl.ndarray((_NKI_PARTITION, _CE_FB), dtype=u.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=gb, data1=t, data2=h, op=nl.subtract)
                nisa.dma_copy(dst=g[rows, cols], src=gb)
        return g

    _ce_grad_lnc = {1: _ce_grad[1], 2: _ce_grad[2]}

LOSS_VOCAB_CHUNK = 0   # 0 means one call over the whole vocabulary
LOSS_ROW_CHUNK = 16384   # rows per backward block (16 rows x 1024 tokens)


def _chunks(vocab, chunk):
    step = vocab if not chunk else chunk
    for start in range(0, vocab, step):
        yield start, min(start + step, vocab)


class _FusedSoftcapCrossEntropy(torch.autograd.Function):
    """cross_entropy(cap*tanh((x @ w.T)/cap), targets) without materializing logits."""

    @staticmethod
    def forward(ctx, x, weight, targets, cap, vocab, chunk):
        rows = x.shape[0]
        # prepare.py's dataloader pads short sequences with target -1, and the reference
        # passes ignore_index=-1. Ignored rows must contribute nothing to the sum AND be
        # excluded from the mean's denominator, exactly as F.cross_entropy does.
        valid = (targets >= 0)
        safe = targets.clamp_min(0).to(torch.int32)
        count = valid.sum().clamp_min(1)
        total = torch.zeros((rows, 1), dtype=torch.float32, device=x.device)
        saved = []
        for start, stop in _chunks(vocab, chunk):
            u = torch.nn.functional.linear(x, weight[start:stop])
            # Keep the bf16 pre-activations. Recomputing them in backward costs a full
            # [rows, width] x [width, vocab] matmul, which measured at +22.5 ms/step --
            # more than the materialization it was meant to avoid. This is still far
            # below the reference, which held fp32 logits plus tanh and log_softmax
            # intermediates; one bf16 tensor is a quarter of that.
            saved.append(u)
            if _HAS_LOSS_NKI and x.device.type == "neuron" and rows % _LOSS_PARTITION == 0:
                kernel = _softcap_expsum_lnc2 if _nki_row_grid(rows) == 2 else _softcap_expsum
                total = total + kernel(u, cap)
            else:
                z = torch.tanh(u.float() / cap)
                total = total + torch.exp(cap * z - cap).sum(dim=-1, keepdim=True)
        # logsumexp = cap + log(sum exp(z - cap)); exact because softcap bounds z.
        lse = torch.log(total) + cap
        # the denominator is built from the bf16 logits in `saved`, but the target
        # logit was recomputed independently in fp32, so training optimised a slightly
        # different objective than it scored. Gather the target from the same tensor.
        assert len(saved) == 1, "gather form requires LOSS_VOCAB_CHUNK == 0"
        u_target = torch.gather(saved[0], 1, safe.long().unsqueeze(1)).float()
        z_target = torch.tanh(u_target / cap)
        loss_rows = (lse - cap * z_target) * valid.unsqueeze(-1).float()
        ctx.save_for_backward(x, weight, safe, lse, z_target, valid, count, *saved)
        ctx.settings = (cap, vocab, chunk)
        return loss_rows.sum() / count.float()

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, safe, lse, z_target, valid, count, *saved = ctx.saved_tensors
        cap, vocab, chunk = ctx.settings
        scale = (grad_out / count.float()).float()
        keep = valid.unsqueeze(-1).float()
        # The one-hot term carries the same softcap derivative as the rest of the row,
        # and is zero for an ignored row.
        sech_target = (1.0 - z_target * z_target) * keep * scale
        grad_x = torch.zeros_like(x)
        grad_w = torch.zeros_like(weight)
        rows = x.shape[0]
        for index, (start, stop) in enumerate(_chunks(vocab, chunk)):
            piece = weight[start:stop]
            u_all = saved[index]
            cols = torch.arange(start, stop, device=x.device, dtype=safe.dtype)
            gw = None
            # walk the rows in LOSS_ROW_CHUNK blocks. At 32 rows/rank a single
            # [32768, 8192] elementwise block ran ~2.3% slower per step than the same work
            # at 16 rows/rank; the head grad is summed across blocks in fp32.
            for r0 in range(0, rows, LOSS_ROW_CHUNK):
                rs = slice(r0, min(r0 + LOSS_ROW_CHUNK, rows))
                u = u_all[rs]
                n = u.shape[0]
                if (USE_NKI_CE_GRAD and _HAS_NKI and u.device.type == "neuron" and start == 0 and stop == vocab
                        and cap == _CE_CAP and n % (2 * _NKI_PARTITION) == 0 and vocab % _CE_FB == 0 and u.dtype == x.dtype):
                    g = _ce_grad_lnc[_nki_row_grid(n)](
                        u.contiguous(), lse[rs].contiguous(), safe[rs].float().unsqueeze(1),
                        (keep[rs] * scale).contiguous(), sech_target[rs].contiguous())
                else:
                    z = torch.tanh(u.float() / cap)
                    g = torch.exp(cap * z - lse[rs]) * (1.0 - z * z)
                    # fold the one-hot target term into g before the matmuls (the old
                    # grad_w.index_add_ scatter gave a head gradient 13%/284% off at 16/32 rows).
                    hit = (safe[rs].unsqueeze(1) == cols.unsqueeze(0)).float()
                    g = (g * keep[rs] * scale - hit * sech_target[rs]).to(x.dtype)   # ignored rows contribute nothing
                grad_x[rs] = grad_x[rs] + torch.matmul(g, piece)
                part = torch.matmul(g.transpose(0, 1), x[rs]).float()
                gw = part if gw is None else gw + part
            grad_w[start:stop] = gw.to(grad_w.dtype)
        return grad_x, grad_w, None, None, None, None


def fused_softcap_cross_entropy(x, weight, targets, cap, vocab, chunk=LOSS_VOCAB_CHUNK):
    return _FusedSoftcapCrossEntropy.apply(x, weight, targets, cap, vocab, chunk)

USE_NKI_RELU2 = False

def relu_squared(x: torch.Tensor) -> torch.Tensor:
    """relu(x)**2, via the example NKI kernel when enabled, else eager."""

    if USE_NKI_RELU2 and _HAS_NKI and x.device.type == "neuron" and (x.numel() // x.shape[-1]) % _NKI_PARTITION == 0:
        return _ReluSquaredNKI.apply(x)
    return F.relu(x).square()

class Linear(nn.Linear):
    """Linear without bias that casts weight to input dtype (allows bf16 input with f32 weight)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(dtype=x.dtype), None)

# custom flash attention. q and k are RMS-normalised per head after rope (F.rms_norm, no gain) and q
# carries the 1/sqrt(128) softmax scale, so every logit satisfies |s| <= sqrt(128) ~= 11.3 and exp(s) cannot
# overflow: the forward needs no running max. It computes S^T blocks (keys on partitions), exponentiates them
# straight into the stationary layout P @ V needs, and gets softmax denominators from a ones column appended
# to V (fp32 PSUM). The backward recomputes P = exp(S - lse) query-major, keeps P, dS and dS^T of one
# (batch, head) pair in SBUF, and accumulates dK^T, dV^T (over query tiles) and dQ^T (over key tiles) in PSUM.
# Measured per layer at B=32, H=8: forward 1.99 ms vs 3.69 ms for the nkilib kernel the SDPA lowering uses.
if _HAS_NKI:
    @nki.jit
    def _flash_fwd_rn(q, k, v, cos_t, sin_t, mask, gate, sink_e):
        B, T, C = q.shape
        D = _NKI_PARTITION
        H = C // D
        BH = B * H
        assert D == _NKI_PARTITION and T % 512 == 0
        NT = T // _NKI_PARTITION
        H2 = D // 2
        out = nl.ndarray((B, T, C), dtype=v.dtype, buffer=nl.shared_hbm)
        lse = nl.ndarray((BH, _NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.shared_hbm)
        q_hat = nl.ndarray((BH, T, D), dtype=q.dtype, buffer=nl.shared_hbm)
        k_hat = nl.ndarray((BH, T, D), dtype=k.dtype, buffer=nl.shared_hbm)
        r_q = nl.ndarray((BH, _NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.shared_hbm)
        r_k = nl.ndarray((BH, _NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.shared_hbm)
        hper = H // nl.num_programs(0)   # heads per core (any batch size works)
        first_h = nl.program_id(0) * hper
        mask_sb = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=v.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=mask_sb, src=mask)
        # rope tables, token-major like the q/k tiles: cs[p, j, d] = cos_t[j*128 + p, d] (sin carries the sign).
        cos_sb = nl.ndarray((_NKI_PARTITION, NT, D), dtype=cos_t.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=cos_sb, src=cos_t.ap(pattern=[[D, _NKI_PARTITION], [_NKI_PARTITION * D, NT], [1, D]], offset=0))
        sin_sb = nl.ndarray((_NKI_PARTITION, NT, D), dtype=sin_t.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=sin_sb, src=sin_t.ap(pattern=[[D, _NKI_PARTITION], [_NKI_PARTITION * D, NT], [1, D]], offset=0))
        for bi in nl.affine_range(B):
            for hh in nl.affine_range(hper):
                bh = bi * H + first_h + hh
                xo = bi * T * C + (first_h + hh) * D
                # token-major loads (one DMA each), then q^T / k^T via Tensor Engine transposes
                # raw (pre-rope, pre-norm) q and k, token-major; rope + RMSNorm (+ softmax scale for q) in-kernel.
                hats = []
                for which in range(2):
                    src = q if which == 0 else k
                    raw = nl.ndarray((_NKI_PARTITION, NT, D), dtype=src.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=raw, src=src.ap(pattern=[[C, _NKI_PARTITION], [_NKI_PARTITION * C, NT], [1, D]], offset=xo))
                    ya = nl.ndarray((_NKI_PARTITION, NT, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=ya, data1=raw, data2=cos_sb, op=nl.multiply)
                    yb = nl.ndarray((_NKI_PARTITION, NT, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=yb[:, :, nl.ds(0, H2)], data1=raw[:, :, nl.ds(H2, H2)], data2=sin_sb[:, :, nl.ds(0, H2)], op=nl.multiply)
                    nisa.tensor_tensor(dst=yb[:, :, nl.ds(H2, H2)], data1=raw[:, :, nl.ds(0, H2)], data2=sin_sb[:, :, nl.ds(H2, H2)], op=nl.multiply)
                    y = nl.ndarray((_NKI_PARTITION, NT, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=y, data1=ya, data2=yb, op=nl.add)
                    ss = nl.ndarray((_NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.sbuf)
                    for j in range(NT):
                        junk = nl.ndarray((_NKI_PARTITION, D), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=junk, op=nl.square, data=y[:, j, :], reduce_op=nl.add, reduce_res=ss[:, nl.ds(j, 1)],
                                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
                    rr = nl.ndarray((_NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=rr, op=nl.rsqrt, data=ss, scale=1.0 / D, bias=1.1920929e-07)
                    xh = nl.ndarray((_NKI_PARTITION, NT, D), dtype=src.dtype, buffer=nl.sbuf)
                    gain = (1.0 / (D ** 0.5)) if which == 0 else 1.0
                    for j in range(NT):
                        nisa.tensor_scalar(dst=xh[:, j, :], data=y[:, j, :], op0=nl.multiply, operand0=rr[:, nl.ds(j, 1)],
                                           op1=nl.multiply, operand1=gain)
                    dst_hat = q_hat if which == 0 else k_hat
                    dst_r = r_q if which == 0 else r_k
                    nisa.dma_copy(dst=dst_hat.ap(pattern=[[D, _NKI_PARTITION], [_NKI_PARTITION * D, NT], [1, D]], offset=bh * T * D), src=xh)
                    nisa.dma_copy(dst=dst_r[bh], src=rr)
                    hats.append(xh)
                q_tm = hats[0]
                k_tm = hats[1]
                q_sb = nl.ndarray((_NKI_PARTITION, T), dtype=q.dtype, buffer=nl.sbuf)
                k_sb = nl.ndarray((_NKI_PARTITION, T), dtype=k.dtype, buffer=nl.sbuf)
                for j in nl.affine_range(NT):
                    tq = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=q.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tq, data=q_tm[:, j, :], engine=nisa.tensor_engine)
                    nisa.tensor_copy(dst=q_sb[:, nl.ds(j * _NKI_PARTITION, _NKI_PARTITION)], src=tq)
                    tk = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=k.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tk, data=k_tm[:, j, :], engine=nisa.tensor_engine)
                    nisa.tensor_copy(dst=k_sb[:, nl.ds(j * _NKI_PARTITION, _NKI_PARTITION)], src=tk)
                # V with a ones column: va[k, j, 0:D] = v[j*128 + k, :], va[k, j, D] = 1.
                va = nl.ndarray((_NKI_PARTITION, NT, D + 1), dtype=v.dtype, buffer=nl.sbuf)
                nisa.memset(dst=va[:, :, nl.ds(D, 1)], value=1.0)
                # one DMA: va[p, j, d] = v[bh, j*128 + p, d]
                nisa.dma_copy(dst=va[:, :, nl.ds(0, D)],
                              src=v.ap(pattern=[[C, _NKI_PARTITION], [_NKI_PARTITION * C, NT], [1, D]], offset=xo))
                # output gate for this (batch, head), token-major like lse: g_sb[p, j] = gate(token j*128 + p)
                g_sb = nl.ndarray((_NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=g_sb, src=gate[bh])
                # exp(sink logit) of this head joins every query's softmax denominator (its value is zero)
                es_sb = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=es_sb, src=sink_e[bh])
                # pT[k, j, q] = exp(s[q, j*128 + k]) for q >= j*128 (diagonal block masked).
                pT = nl.ndarray((_NKI_PARTITION, NT, T), dtype=v.dtype, buffer=nl.sbuf)
                for j in range(NT):
                    start = j * _NKI_PARTITION
                    width = T - start
                    for c in range((width + 511) // 512):
                        c0 = c * 512
                        cw = 512 if width - c0 >= 512 else width - c0
                        s_ps = nl.ndarray((_NKI_PARTITION, cw), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps, stationary=k_sb[:, nl.ds(start, _NKI_PARTITION)], moving=q_sb[:, nl.ds(start + c0, cw)])
                        if c0 == 0:
                            diag = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=v.dtype, buffer=nl.sbuf)
                            nisa.activation(dst=diag, op=nl.exp, data=s_ps[:, nl.ds(0, _NKI_PARTITION)])
                            nisa.tensor_tensor(dst=pT[:, j, nl.ds(start, _NKI_PARTITION)], data1=diag, data2=mask_sb, op=nl.multiply)
                            if cw > _NKI_PARTITION:
                                nisa.activation(dst=pT[:, j, nl.ds(start + _NKI_PARTITION, cw - _NKI_PARTITION)], op=nl.exp, data=s_ps[:, nl.ds(_NKI_PARTITION, cw - _NKI_PARTITION)])
                        else:
                            nisa.activation(dst=pT[:, j, nl.ds(start + c0, cw)], op=nl.exp, data=s_ps)
                lse_sb = nl.ndarray((_NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.sbuf)
                o_all = nl.ndarray((_NKI_PARTITION, NT, D), dtype=v.dtype, buffer=nl.sbuf)
                for i in range(NT):
                    o_ps = nl.ndarray((_NKI_PARTITION, D + 1), dtype=nl.float32, buffer=nl.psum)
                    for j in range(i + 1):
                        nisa.nc_matmul(dst=o_ps, stationary=pT[:, j, nl.ds(i * _NKI_PARTITION, _NKI_PARTITION)], moving=va[:, j, :])
                    den = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=den, data1=o_ps[:, nl.ds(D, 1)], data2=es_sb, op=nl.add)
                    recip = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=recip, data=den)
                    rg = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=rg, data1=recip, data2=g_sb[:, nl.ds(i, 1)], op=nl.multiply)
                    nisa.tensor_scalar(dst=o_all[:, i, :], data=o_ps[:, nl.ds(0, D)], op0=nl.multiply, operand0=rg)
                    nisa.activation(dst=lse_sb[:, nl.ds(i, 1)], op=nl.log, data=den)
                nisa.dma_copy(dst=out.ap(pattern=[[C, _NKI_PARTITION], [_NKI_PARTITION * C, NT], [1, D]], offset=xo), src=o_all)
                nisa.dma_copy(dst=lse[bh], src=lse_sb)
        return out, lse, q_hat, k_hat, r_q, r_k

    @nki.jit
    def _flash_bwd_tm(q, k, v, o, do, lse, mask_q, gate):
        BH, T, D = q.shape
        B, _, C = v.shape
        H = C // D
        assert D == _NKI_PARTITION and T % 512 == 0
        NT = T // _NKI_PARTITION
        NC = T // 512
        dq = nl.ndarray((BH, T, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk = nl.ndarray((BH, T, D), dtype=k.dtype, buffer=nl.shared_hbm)
        dv = nl.ndarray((B, T, C), dtype=v.dtype, buffer=nl.shared_hbm)
        rowdot = nl.ndarray((BH, _NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.shared_hbm)   # rowsum(dY * Y)
        hper = H // nl.num_programs(0)   # heads per core (any batch size works)
        first_h = nl.program_id(0) * hper
        mask_sb = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=v.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=mask_sb, src=mask_q)
        for bi in nl.affine_range(B):
            for hh in nl.affine_range(hper):
                bh = bi * H + first_h + hh
                xo = bi * T * C + (first_h + hh) * D
                q_tm = nl.ndarray((_NKI_PARTITION, NT, D), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=q_tm, src=q.ap(pattern=[[D, _NKI_PARTITION], [_NKI_PARTITION * D, NT], [1, D]], offset=bh * T * D))
                k_tm = nl.ndarray((_NKI_PARTITION, NT, D), dtype=k.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=k_tm, src=k.ap(pattern=[[D, _NKI_PARTITION], [_NKI_PARTITION * D, NT], [1, D]], offset=bh * T * D))
                v_tm = nl.ndarray((_NKI_PARTITION, NT, D), dtype=v.dtype, buffer=nl.sbuf)
                o_tm = nl.ndarray((_NKI_PARTITION, NT, D), dtype=v.dtype, buffer=nl.sbuf)
                do_tm = nl.ndarray((_NKI_PARTITION, NT, D), dtype=v.dtype, buffer=nl.sbuf)
                # one DMA each: x_tm[p, j, d] = x[bh, j*128 + p, d]
                nisa.dma_copy(dst=v_tm, src=v.ap(pattern=[[C, _NKI_PARTITION], [_NKI_PARTITION * C, NT], [1, D]], offset=xo))
                nisa.dma_copy(dst=o_tm, src=o.ap(pattern=[[C, _NKI_PARTITION], [_NKI_PARTITION * C, NT], [1, D]], offset=xo))
                nisa.dma_copy(dst=do_tm, src=do.ap(pattern=[[C, _NKI_PARTITION], [_NKI_PARTITION * C, NT], [1, D]], offset=xo))
                lse_sb = nl.ndarray((_NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=lse_sb, src=lse[bh])
                neg_lse = nl.ndarray((_NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_lse, data=lse_sb, op0=nl.multiply, operand0=-1.0)
                # o and do are the gated output Y = g * O and its gradient dY. rowsum(dY * Y) equals
                # rowsum(dO * O) of the ungated attention (the softmax backward's D) and gives the gate gradient;
                # the attention itself needs dO = g * dY.
                dq_row = nl.ndarray((_NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.sbuf)
                for i in nl.affine_range(NT):
                    prod = nl.ndarray((_NKI_PARTITION, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod, data1=do_tm[:, i, :], data2=o_tm[:, i, :], op=nl.multiply)
                    junk = nl.ndarray((_NKI_PARTITION, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar_reduce(dst=junk, data=prod, op0=nl.multiply, operand0=1.0,
                                              reduce_op=nl.add, reduce_res=dq_row[:, nl.ds(i, 1)])
                nisa.dma_copy(dst=rowdot[bh], src=dq_row)
                g_sb = nl.ndarray((_NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=g_sb, src=gate[bh])
                dog_tm = nl.ndarray((_NKI_PARTITION, NT, D), dtype=v.dtype, buffer=nl.sbuf)
                for i in nl.affine_range(NT):
                    nisa.tensor_scalar(dst=dog_tm[:, i, :], data=do_tm[:, i, :], op0=nl.multiply, operand0=g_sb[:, nl.ds(i, 1)])
                do_tm = dog_tm
                # Layout conversions on the Tensor Engine (bit-exact transpose mode).
                q_sb = nl.ndarray((_NKI_PARTITION, T), dtype=q.dtype, buffer=nl.sbuf)
                k_sb = nl.ndarray((_NKI_PARTITION, T), dtype=k.dtype, buffer=nl.sbuf)
                vT_sb = nl.ndarray((_NKI_PARTITION, T), dtype=v.dtype, buffer=nl.sbuf)
                doT_sb = nl.ndarray((_NKI_PARTITION, T), dtype=v.dtype, buffer=nl.sbuf)
                for j in nl.affine_range(NT):
                    t1 = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=q.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=t1, data=q_tm[:, j, :], engine=nisa.tensor_engine)
                    nisa.tensor_copy(dst=q_sb[:, nl.ds(j * _NKI_PARTITION, _NKI_PARTITION)], src=t1)
                    t2 = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=k.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=t2, data=k_tm[:, j, :], engine=nisa.tensor_engine)
                    nisa.tensor_copy(dst=k_sb[:, nl.ds(j * _NKI_PARTITION, _NKI_PARTITION)], src=t2)
                    t3 = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=v.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=t3, data=v_tm[:, j, :], engine=nisa.tensor_engine)
                    nisa.tensor_copy(dst=vT_sb[:, nl.ds(j * _NKI_PARTITION, _NKI_PARTITION)], src=t3)
                    t4 = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=v.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=t4, data=do_tm[:, j, :], engine=nisa.tensor_engine)
                    nisa.tensor_copy(dst=doT_sb[:, nl.ds(j * _NKI_PARTITION, _NKI_PARTITION)], src=t4)
                # Pass A: _NKI_PARTITION and dS, query-major, zero-padded to 512-key chunks.
                p_all = nl.ndarray((_NKI_PARTITION, NT, T), dtype=v.dtype, buffer=nl.sbuf)
                ds_all = nl.ndarray((_NKI_PARTITION, NT, T), dtype=v.dtype, buffer=nl.sbuf)
                for i in range(NT):
                    kw = (i + 1) * _NKI_PARTITION
                    padded = ((kw + 511) // 512) * 512
                    for c in range((kw + 511) // 512):
                        c0 = c * 512
                        cw = 512 if kw - c0 >= 512 else kw - c0
                        s_ps = nl.ndarray((_NKI_PARTITION, cw), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps, stationary=q_sb[:, nl.ds(i * _NKI_PARTITION, _NKI_PARTITION)], moving=k_sb[:, nl.ds(c0, cw)])
                        dp_ps = nl.ndarray((_NKI_PARTITION, cw), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps, stationary=doT_sb[:, nl.ds(i * _NKI_PARTITION, _NKI_PARTITION)], moving=vT_sb[:, nl.ds(c0, cw)])
                        last = c0 + cw == kw
                        body = cw - _NKI_PARTITION if last else cw
                        if body > 0:
                            nisa.activation(dst=p_all[:, i, nl.ds(c0, body)], op=nl.exp, data=s_ps[:, nl.ds(0, body)],
                                            bias=neg_lse[:, nl.ds(i, 1)], scale=1.0)
                        if last:
                            pd = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=v.dtype, buffer=nl.sbuf)
                            nisa.activation(dst=pd, op=nl.exp, data=s_ps[:, nl.ds(body, _NKI_PARTITION)],
                                            bias=neg_lse[:, nl.ds(i, 1)], scale=1.0)
                            nisa.tensor_tensor(dst=p_all[:, i, nl.ds(c0 + body, _NKI_PARTITION)], data1=pd, data2=mask_sb, op=nl.multiply)
                        nisa.scalar_tensor_tensor(dst=ds_all[:, i, nl.ds(c0, cw)], data=dp_ps, op0=nl.subtract,
                                                  operand0=dq_row[:, nl.ds(i, 1)], op1=nl.multiply,
                                                  operand1=p_all[:, i, nl.ds(c0, cw)])
                    if padded > kw:
                        nisa.memset(dst=p_all[:, i, nl.ds(kw, padded - kw)], value=0.0)
                        nisa.memset(dst=ds_all[:, i, nl.ds(kw, padded - kw)], value=0.0)
                # dS^T blocks (key-major) for dQ, zero where query tile < key tile inside a 512-query chunk.
                dst_all = nl.ndarray((_NKI_PARTITION, NT, T), dtype=v.dtype, buffer=nl.sbuf)
                for j in range(NT):
                    for i in range(NT):
                        if i >= j:
                            tp = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=v.dtype, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=ds_all[:, i, nl.ds(j * _NKI_PARTITION, _NKI_PARTITION)], engine=nisa.tensor_engine)
                            nisa.tensor_copy(dst=dst_all[:, j, nl.ds(i * _NKI_PARTITION, _NKI_PARTITION)], src=tp)
                        elif i >= (j // 4) * 4:
                            nisa.memset(dst=dst_all[:, j, nl.ds(i * _NKI_PARTITION, _NKI_PARTITION)], value=0.0)
                # dQ^T, dK^T, dV^T in 512-wide chunks.
                dv_all = nl.ndarray((_NKI_PARTITION, NT, D), dtype=v.dtype, buffer=nl.sbuf)
                dq_all = nl.ndarray((_NKI_PARTITION, NT, D), dtype=q.dtype, buffer=nl.sbuf)
                dk_all = nl.ndarray((_NKI_PARTITION, NT, D), dtype=k.dtype, buffer=nl.sbuf)
                for c in range(NC):
                    dq_ps = nl.ndarray((_NKI_PARTITION, 512), dtype=nl.float32, buffer=nl.psum)
                    for j in range(4 * c + 4):
                        nisa.nc_matmul(dst=dq_ps, stationary=k_tm[:, j, :], moving=dst_all[:, j, nl.ds(c * 512, 512)])
                    dq_sb = nl.ndarray((_NKI_PARTITION, 512), dtype=q.dtype, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=dq_sb, src=dq_ps)
                    for b4 in range(4):
                        tq2 = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=q.dtype, buffer=nl.psum)
                        nisa.nc_transpose(dst=tq2, data=dq_sb[:, nl.ds(b4 * _NKI_PARTITION, _NKI_PARTITION)], engine=nisa.tensor_engine)
                        nisa.tensor_copy(dst=dq_all[:, c * 4 + b4, :], src=tq2)
                    dk_ps = nl.ndarray((_NKI_PARTITION, 512), dtype=nl.float32, buffer=nl.psum)
                    dv_ps = nl.ndarray((_NKI_PARTITION, 512), dtype=nl.float32, buffer=nl.psum)
                    for i in range(4 * c, NT):
                        nisa.nc_matmul(dst=dk_ps, stationary=q_tm[:, i, :], moving=ds_all[:, i, nl.ds(c * 512, 512)])
                        nisa.nc_matmul(dst=dv_ps, stationary=do_tm[:, i, :], moving=p_all[:, i, nl.ds(c * 512, 512)])
                    dk_sb = nl.ndarray((_NKI_PARTITION, 512), dtype=k.dtype, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=dk_sb, src=dk_ps)
                    for b4 in range(4):
                        tk2 = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=k.dtype, buffer=nl.psum)
                        nisa.nc_transpose(dst=tk2, data=dk_sb[:, nl.ds(b4 * _NKI_PARTITION, _NKI_PARTITION)], engine=nisa.tensor_engine)
                        nisa.tensor_copy(dst=dk_all[:, c * 4 + b4, :], src=tk2)
                    dvT_sb = nl.ndarray((_NKI_PARTITION, 512), dtype=v.dtype, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=dvT_sb, src=dv_ps)
                    for b4 in range(4):
                        tv = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=v.dtype, buffer=nl.psum)
                        nisa.nc_transpose(dst=tv, data=dvT_sb[:, nl.ds(b4 * _NKI_PARTITION, _NKI_PARTITION)], engine=nisa.tensor_engine)
                        nisa.tensor_copy(dst=dv_all[:, c * 4 + b4, :], src=tv)
                nisa.dma_copy(dst=dv.ap(pattern=[[C, _NKI_PARTITION], [_NKI_PARTITION * C, NT], [1, D]], offset=xo), src=dv_all)
                nisa.dma_copy(dst=dq.ap(pattern=[[D, _NKI_PARTITION], [_NKI_PARTITION * D, NT], [1, D]], offset=bh * T * D), src=dq_all)
                nisa.dma_copy(dst=dk.ap(pattern=[[D, _NKI_PARTITION], [_NKI_PARTITION * D, NT], [1, D]], offset=bh * T * D), src=dk_all)
        return dq, dk, dv, rowdot

    @nki.jit
    def _ropenorm_bwd(dxh, xh, r, cos_t, sin_t, gain, n_head):
        """Backward of x_hat = gain * rmsnorm(rope(x)) for token-major [BH, T, D] tensors.
        dxh: grad of x_hat; xh: x_hat; r: [BH, 128, T//128] rstd of rope(x); returns dx (grad of raw x)."""
        BH, T, D = xh.shape
        H = n_head
        B = BH // H
        C = H * D
        NT = T // _NKI_PARTITION
        H2 = D // 2
        dx = nl.ndarray((B, T, C), dtype=xh.dtype, buffer=nl.shared_hbm)
        hper = H // nl.num_programs(0)   # heads per core (any batch size works)
        first_h = nl.program_id(0) * hper
        cos_sb = nl.ndarray((_NKI_PARTITION, NT, D), dtype=cos_t.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=cos_sb, src=cos_t.ap(pattern=[[D, _NKI_PARTITION], [_NKI_PARTITION * D, NT], [1, D]], offset=0))
        sin_sb = nl.ndarray((_NKI_PARTITION, NT, D), dtype=sin_t.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=sin_sb, src=sin_t.ap(pattern=[[D, _NKI_PARTITION], [_NKI_PARTITION * D, NT], [1, D]], offset=0))
        for bi in nl.affine_range(B):
            for hh in nl.affine_range(hper):
                bh = bi * H + first_h + hh
                xo = bi * T * C + (first_h + hh) * D
                g = nl.ndarray((_NKI_PARTITION, NT, D), dtype=xh.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=g, src=dxh.ap(pattern=[[D, _NKI_PARTITION], [_NKI_PARTITION * D, NT], [1, D]], offset=bh * T * D))
                x = nl.ndarray((_NKI_PARTITION, NT, D), dtype=xh.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=x, src=xh.ap(pattern=[[D, _NKI_PARTITION], [_NKI_PARTITION * D, NT], [1, D]], offset=bh * T * D))
                rr = nl.ndarray((_NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=rr, src=r[bh])
                # d(x_hat) . x_hat per token = gain^2 * (dn . xn); dy = r * (dn - xn * mean(dn . xn)) with
                # dn = gain * g, xn = x / gain -> dy = r * gain * (g - x * dot / (D * gain^2))
                prod = nl.ndarray((_NKI_PARTITION, NT, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod, data1=g, data2=x, op=nl.multiply)
                dot = nl.ndarray((_NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.sbuf)
                for j in range(NT):
                    junk = nl.ndarray((_NKI_PARTITION, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar_reduce(dst=junk, data=prod[:, j, :], op0=nl.multiply, operand0=1.0,
                                              reduce_op=nl.add, reduce_res=dot[:, nl.ds(j, 1)])
                coef = nl.ndarray((_NKI_PARTITION, NT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=coef, data=dot, op0=nl.multiply, operand0=-1.0 / (D * gain * gain))
                dy = nl.ndarray((_NKI_PARTITION, NT, D), dtype=nl.float32, buffer=nl.sbuf)
                for j in range(NT):
                    # (x * coef_j) + g
                    nisa.scalar_tensor_tensor(dst=dy[:, j, :], data=x[:, j, :], op0=nl.multiply, operand0=coef[:, nl.ds(j, 1)],
                                              op1=nl.add, operand1=g[:, j, :])
                    nisa.tensor_scalar(dst=dy[:, j, :], data=dy[:, j, :], op0=nl.multiply, operand0=rr[:, nl.ds(j, 1)],
                                       op1=nl.multiply, operand1=gain)
                # rope adjoint: dx = dy * cos + rot(dy * sin), rot swaps the two halves
                e = nl.ndarray((_NKI_PARTITION, NT, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=e, data1=dy, data2=sin_sb, op=nl.multiply)
                c = nl.ndarray((_NKI_PARTITION, NT, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=c, data1=dy, data2=cos_sb, op=nl.multiply)
                o = nl.ndarray((_NKI_PARTITION, NT, D), dtype=xh.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=o[:, :, nl.ds(0, H2)], data1=c[:, :, nl.ds(0, H2)], data2=e[:, :, nl.ds(H2, H2)], op=nl.add)
                nisa.tensor_tensor(dst=o[:, :, nl.ds(H2, H2)], data1=c[:, :, nl.ds(H2, H2)], data2=e[:, :, nl.ds(0, H2)], op=nl.add)
                nisa.dma_copy(dst=dx.ap(pattern=[[C, _NKI_PARTITION], [_NKI_PARTITION * C, NT], [1, D]], offset=xo), src=o)
        return dx

    # Construct the LNC-specific kernel objects before torch.compile traces a callsite.
    _flash_fwd_lnc = {1: _flash_fwd_rn[1], 2: _flash_fwd_rn[2]}
    _flash_bwd_lnc = {1: _flash_bwd_tm[1], 2: _flash_bwd_tm[2]}
    _ropenorm_bwd_lnc = {1: _ropenorm_bwd[1], 2: _ropenorm_bwd[2]}
    _FLASH_MASKS = {}

    def _flash_masks(device):
        if device not in _FLASH_MASKS:
            i = torch.arange(_NKI_PARTITION, device=device)
            kq = (i.view(1, -1) >= i.view(-1, 1)).to(torch.bfloat16)   # [k, q]: q >= k
            _FLASH_MASKS[device] = (kq, kq.t().contiguous())            # and [q, k]: k <= q
        return _FLASH_MASKS[device]

    class _NormedFlashAttention(torch.autograd.Function):
        """Raw (pre-rope, pre-norm) q, k and v: [B, T, H*D] heads read/written in place by strided DMA,
        no head-major copies); cos_t, sin_t: [T, D] rope tables.
        Forward kernel applies rope, RMSNorm (fp32, eps = fp32 eps as F.rms_norm) and the softmax scale to q,
        then attention; the backward runs the flash backward on the normalised tensors and chains the
        gradients through norm and rope in _ropenorm_bwd."""

        @staticmethod
        def forward(ctx, q, k, v, cos_t, sin_t, z, sink):
            # z = gate logits [B, T, H]; the kernels take g = 2*sigmoid(z) as [B*H, 128, T/128] (lse layout)
            b, t, h = z.shape
            g = 2.0 * torch.sigmoid(z.float().permute(0, 2, 1).reshape(b * h, t // _NKI_PARTITION, _NKI_PARTITION).transpose(1, 2).contiguous())
            # sink = per-head logits [H]; the kernel takes exp(sink) per (batch, head) as [B*H, 128, 1]
            sink_bh = sink.float().repeat(b)
            sink_e = torch.exp(sink_bh).view(b * h, 1, 1).expand(b * h, _NKI_PARTITION, 1).contiguous()
            mask_kq, _ = _flash_masks(q.device)
            o, lse, q_hat, k_hat, r_q, r_k = _flash_fwd_lnc[_NKI_LOGICAL_CORES](q, k, v, cos_t, sin_t, mask_kq, g, sink_e)
            ctx.save_for_backward(q_hat, k_hat, v, o, lse, r_q, r_k, cos_t, sin_t, g, sink_bh)
            ctx.z_dtype = z.dtype
            ctx.sink_dtype = sink.dtype
            return o

        @staticmethod
        def backward(ctx, grad_o):
            q_hat, k_hat, v, o, lse, r_q, r_k, cos_t, sin_t, g, sink_bh = ctx.saved_tensors
            _, mask_qk = _flash_masks(q_hat.device)
            dq_hat, dk_hat, dv, rowdot = _flash_bwd_lnc[_NKI_LOGICAL_CORES](q_hat, k_hat, v, o, grad_o.contiguous(), lse, mask_qk, g)
            D = q_hat.shape[-1]
            H = v.shape[-1] // D
            dq = _ropenorm_bwd_lnc[_NKI_LOGICAL_CORES](dq_hat, q_hat, r_q, cos_t, sin_t, 1.0 / math.sqrt(D), H)
            dk = _ropenorm_bwd_lnc[_NKI_LOGICAL_CORES](dk_hat, k_hat, r_k, cos_t, sin_t, 1.0, H)
            # dL/dz = sum_d(dY * O) * g * (1 - g/2) = rowsum(dY * Y) * (1 - g/2)
            bh, p, nt = rowdot.shape
            dz = (rowdot * (1.0 - 0.5 * g)).transpose(1, 2).reshape(bh // H, H, nt * p).permute(0, 2, 1).to(ctx.z_dtype)
            # dL/db_h = -sum over queries of p_sink * rowsum(dO * O) (ungated attention; = rowsum(dY * Y)), p_sink = exp(b_h - lse)
            dsink = -(torch.exp(sink_bh.view(-1, 1, 1) - lse) * rowdot).sum(dim=(1, 2)).view(-1, H).sum(0).to(ctx.sink_dtype)
            return dq, dk, dv, None, None, dz, dsink


# NKI backward for the token and bigram-hash embeddings (replaces the compiler's zero-fill + index_add_ /
# embedding_dense_backward). Per 128-token tile, rows with equal indices are summed on TensorE, later duplicates
# are skipped via an out-of-bounds index, and the tile is added into the dense bf16 gradient by indirect
# gather -> add -> scatter; tiles run in sequence so rows repeated across tiles accumulate.
_EMB_V_TOK = ((TOKENIZER_VOCAB_SIZE + 63) // 64) * 64
_EMB_V_BG = BIGRAM_VOCAB_SIZE
_EMB_OOB = 1073741824.0   # 2**30: row indices >= the table size are skipped
USE_NKI_EMBED_BWD = True
if _HAS_NKI:
    def _emb_tile_rows(idx_hbm, t, trl, lohi):
        """Index column for tile t with duplicates (and rows outside [lo, hi)) replaced by _EMB_OOB, plus E (bf16)."""
        ic = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ic, src=idx_hbm.ap(pattern=[[1, _NKI_PARTITION], [1, 1]], offset=t * _NKI_PARTITION))
        icf = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=icf, src=ic)
        ib = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ib, src=idx_hbm.ap(pattern=[[0, _NKI_PARTITION], [1, _NKI_PARTITION]], offset=t * _NKI_PARTITION))
        ibf = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ibf, src=ib)
        e = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=e, data=ibf, op0=nl.equal, operand0=icf)
        el = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=el, data1=e, data2=trl, op=nl.multiply)
        cnt = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=cnt, op=nl.add, data=el, axis=1)
        if lohi is not None:
            below = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=below, data=icf, op0=nl.less, operand0=lohi[:, nl.ds(0, 1)])
            above = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=above, data=icf, op0=nl.greater_equal, operand0=lohi[:, nl.ds(1, 1)])
            bad = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
            # (below + cnt) + above
            nisa.scalar_tensor_tensor(dst=bad, data=below, op0=nl.add, operand0=cnt, op1=nl.add, operand1=above)
        else:
            bad = cnt
        badc = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=badc, data=bad, op0=nl.minimum, operand0=1.0, op1=nl.multiply, operand1=_EMB_OOB)
        kf = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=kf, data1=badc, data2=icf, op=nl.maximum)
        ku = nl.ndarray((_NKI_PARTITION, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ku, src=kf)
        return ku, e


    @nki.jit
    def embed_scatter_bwd_inplace(g_tok, idx, g_bg, hidx, lohi_tab, dw_tok, dw_bg):
        """g_tok [N, C] bf16, idx [N, 1] int32 (< _EMB_V_TOK), g_bg [N, Db] bf16, hidx [N, 1] int32 (< _EMB_V_BG),
        lohi_tab [programs, 2] fp32 bigram row range owned by each program; dw_tok [_EMB_V_TOK, C], dw_bg [_EMB_V_BG, Db] zero-filled
        by the caller (the graph orders that memset before this kernel) and accumulated in place, then returned (aliased)."""
        N, C = g_tok.shape
        _, Db = g_bg.shape
        progs = nl.num_programs(0)
        core = nl.program_id(0)
        cc = C // progs                  # token-table columns owned by this core
        c0 = core * cc
        lohi = nl.ndarray((_NKI_PARTITION, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lohi, src=lohi_tab.ap(pattern=[[0, _NKI_PARTITION], [1, 2]], offset=core * 2))
        tri = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=tri, pattern=[[1, _NKI_PARTITION]], offset=0, channel_multiplier=-1)     # j - i
        trl = nl.ndarray((_NKI_PARTITION, _NKI_PARTITION), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=trl, data=tri, op0=nl.less, operand0=0.0)          # 1 where j < i
        for t in nl.sequential_range(N // _NKI_PARTITION):
            # token table
            ku, e = _emb_tile_rows(idx, t, trl, None)
            gt = nl.ndarray((_NKI_PARTITION, cc), dtype=g_tok.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=gt, src=g_tok.ap(pattern=[[C, _NKI_PARTITION], [1, cc]], offset=t * _NKI_PARTITION * C + c0))
            ex = nl.ndarray((_NKI_PARTITION, cc), dtype=dw_tok.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=ex, src=dw_tok.ap(pattern=[[C, _NKI_PARTITION], [1, cc]], offset=c0, vector_offset=ku, indirect_dim=0),
                          oob_mode=nisa.oob_mode.skip)
            res = nl.ndarray((_NKI_PARTITION, cc), dtype=dw_tok.dtype, buffer=nl.sbuf)
            for j in nl.affine_range(cc // 512):
                ps = nl.ndarray((_NKI_PARTITION, 512), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps, stationary=e, moving=gt[:, nl.ds(j * 512, 512)])
                nisa.tensor_tensor(dst=res[:, nl.ds(j * 512, 512)], data1=ps, data2=ex[:, nl.ds(j * 512, 512)], op=nl.add)
            nisa.dma_copy(dst=dw_tok.ap(pattern=[[C, _NKI_PARTITION], [1, cc]], offset=c0, vector_offset=ku, indirect_dim=0), src=res,
                          oob_mode=nisa.oob_mode.skip)
            # bigram table
            kb, eb = _emb_tile_rows(hidx, t, trl, lohi)
            gb = nl.ndarray((_NKI_PARTITION, Db), dtype=g_bg.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=gb, src=g_bg[nl.ds(t * _NKI_PARTITION, _NKI_PARTITION), :])
            exb = nl.ndarray((_NKI_PARTITION, Db), dtype=g_bg.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=exb, src=dw_bg.ap(pattern=[[Db, _NKI_PARTITION], [1, Db]], offset=0, vector_offset=kb, indirect_dim=0),
                          oob_mode=nisa.oob_mode.skip)
            psb = nl.ndarray((_NKI_PARTITION, Db), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=psb, stationary=eb, moving=gb)
            resb = nl.ndarray((_NKI_PARTITION, Db), dtype=g_bg.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=resb, data1=psb, data2=exb, op=nl.add)
            nisa.dma_copy(dst=dw_bg.ap(pattern=[[Db, _NKI_PARTITION], [1, Db]], offset=0, vector_offset=kb, indirect_dim=0), src=resb,
                          oob_mode=nisa.oob_mode.skip)
        return dw_tok, dw_bg

    _embed_bwd_lnc = {1: embed_scatter_bwd_inplace[1], 2: embed_scatter_bwd_inplace[2]}
    _EMB_LOHI = {}

    def _embed_lohi(device):
        if device not in _EMB_LOHI:
            rb = _EMB_V_BG // _NKI_LOGICAL_CORES
            _EMB_LOHI[device] = torch.tensor([[k * rb, (k + 1) * rb] for k in range(_NKI_LOGICAL_CORES)],
                                             dtype=torch.float32, device=device)
        return _EMB_LOHI[device]

    class _EmbedPairNKI(torch.autograd.Function):
        """Token rows wte[idx] and bigram rows bigram[h] (plain gathers); backward is embed_scatter_bwd."""

        @staticmethod
        def forward(ctx, w_tok, w_bg, idx, h):
            ctx.save_for_backward(idx, h)
            return F.embedding(idx, w_tok), F.embedding(h, w_bg)

        @staticmethod
        def backward(ctx, g_tok, g_bg):
            idx, h = ctx.saved_tensors
            n = idx.numel()
            # zero-filled by the graph (ordered before the kernel), accumulated in place by the kernel.
            # the token table accumulates in fp32 (frequent tokens repeat across up to 256 tiles)
            dw_tok = torch.zeros(_EMB_V_TOK, g_tok.shape[-1], dtype=torch.float32, device=g_tok.device)
            dw_bg = torch.zeros(_EMB_V_BG, g_bg.shape[-1], dtype=g_bg.dtype, device=g_bg.device)
            dw_tok, dw_bg = _embed_bwd_lnc[_NKI_LOGICAL_CORES](
                g_tok.reshape(n, -1).contiguous(), idx.reshape(n, 1).to(torch.int32),
                g_bg.reshape(n, -1).contiguous(), h.reshape(n, 1).to(torch.int32), _embed_lohi(g_tok.device), dw_tok, dw_bg)
            return dw_tok.to(g_tok.dtype), dw_bg, None, None


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    rot = torch.cat((x[..., d:], x[..., :d]), dim=-1)
    return x * cos + rot * sin

class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        assert self.head_dim * self.n_head == self.n_embd
        self.c_q = Linear(config.n_embd, config.n_embd, bias=False)
        self.c_k = Linear(config.n_embd, config.n_embd, bias=False)
        self.c_v = Linear(config.n_embd, config.n_embd, bias=False)
        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)
        self.gate_weight = nn.Parameter(torch.zeros(config.n_head, config.n_embd))  # no RNG draw
        self.sink = nn.Parameter(torch.zeros(config.n_head))   # learned sink logit per head (no RNG draw)
    def _gate(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # per-token, per-head output gate from this layer's normalized input; 2*sigmoid(0) = 1 at init.
        b, t, c = y.shape
        gate = (2.0 * torch.sigmoid(F.linear(x, self.gate_weight.to(x.dtype)).float())).to(y.dtype)
        return (y.view(b, t, self.n_head, self.head_dim) * gate.unsqueeze(-1)).view(b, t, c)
    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, t, c = x.shape
        q = self.c_q(x).view(b, t, self.n_head, self.head_dim)
        k = self.c_k(x).view(b, t, self.n_head, self.head_dim)
        v = self.c_v(x).view(b, t, self.n_head, self.head_dim)
        if USE_VALUE_RESIDUAL:
            if v0 is None:
                # Preserve the first layer's raw values and their gradient path.
                v0 = v
            else:
                # This is always V from layer 1, not the previous layer's mixture.
                v = 0.5 * v + 0.5 * v0
        if x.device.type == "neuron" and t % 512 == 0 and self.head_dim == _NKI_PARTITION:
            # rope, q/k RMSNorm and the softmax scale happen inside the flash kernels.
            # q, k, v stay [B, T, C]; the kernels address each head by stride (no head-major copies).
            cos_t = cos[0, :, 0, :].contiguous()
            sin_t = sin[0, :, 0, :].contiguous()
            z = F.linear(x, self.gate_weight.to(x.dtype))   # gate logits; the gate is applied in-kernel
            y = _NormedFlashAttention.apply(q.reshape(b, t, c), k.reshape(b, t, c), v.reshape(b, t, c), cos_t, sin_t, z, self.sink)
            return self.c_proj(y), v0
        q = norm(apply_rotary_emb(q, cos, sin))
        k = norm(apply_rotary_emb(k, cos, sin))
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if x.device.type == "cuda":
            # GB10: fused SDPA instead of a materialized T x T softmax (memory-bound at 273 GB/s).
            # Same maths: the sink is key 0 with a zero value, its logit carried by an extra
            # head dimension (q: 1, k: sink/scale); a dummy query 0 keeps the causal mask aligned.
            d, pad = self.head_dim, 8
            scale = 1.0 / math.sqrt(d)
            ones = torch.ones(b, self.n_head, t, 1, dtype=q.dtype, device=q.device)
            qp = F.pad(torch.cat([q, ones], dim=-1), (0, pad - 1, 1, 0))
            kp = F.pad(k, (0, pad))
            sink_key = F.pad((self.sink / scale).to(k.dtype).view(1, -1, 1, 1), (d, pad - 1))
            kp = torch.cat([sink_key.expand(b, -1, -1, -1), kp], dim=2)
            vp = F.pad(v, (0, pad, 1, 0))
            y = F.scaled_dot_product_attention(qp, kp, vp, is_causal=True, scale=scale)[:, :, 1:, :d]
            y = y.transpose(1, 2).contiguous().view(b, t, c)
            return self.c_proj(self._gate(x, y)), v0
        # explicit causal softmax with the zero-value sink column (same maths as the flash kernels)
        att = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(self.head_dim))
        causal = torch.ones(t, t, dtype=torch.bool, device=q.device).tril()
        att = att.masked_fill(~causal, float("-inf"))
        sink = self.sink.to(att.dtype).view(1, -1, 1, 1).expand(b, -1, t, 1)
        p = torch.softmax(torch.cat([att, sink], dim=-1).float(), dim=-1)[..., :t].to(v.dtype)
        y = torch.matmul(p, v)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.c_proj(self._gate(x, y)), v0

class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, MLP_DIM, bias=False)
        self.c_proj = Linear(MLP_DIM, config.n_embd, bias=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "neuron" and (x.numel() // x.shape[-1]) % 256 == 0:
            hidden = _MLPProjectionReluSquaredNKI.apply(x, self.c_fc.weight.to(dtype=x.dtype))
            return self.c_proj(hidden)
        return self.c_proj(relu_squared(self.c_fc(x)))

class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)
        self.resid_lambda = nn.Parameter(torch.ones(1))
        # x0 skip: mixes initial embedding into each layer's input (stabilizes deep nets)
        self.x0_lambda = nn.Parameter(torch.zeros(1))
    def forward(
        self, x: torch.Tensor, x0: torch.Tensor, cos: torch.Tensor,
        sin: torch.Tensor, v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.resid_lambda.to(x.dtype) * x + self.x0_lambda.to(x0.dtype) * x0
        attn_out, v0 = self.attn(norm(x), cos, sin, v0)
        x = x + attn_out
        x = x + self.mlp(norm(x))
        return x, v0

class _EmbeddingIndexAdd(torch.autograd.Function):
    """Dense embedding gradient without a vocabulary-sized one-hot matrix."""
    @staticmethod
    def forward(ctx, weight, indices):
        ctx.save_for_backward(indices)
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        return F.embedding(indices, weight)

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        grad_weight = torch.zeros(ctx.weight_shape, dtype=ctx.weight_dtype, device=grad_output.device)
        grad_weight.index_add_(0, indices.reshape(-1).long(), grad_output.reshape(-1, ctx.weight_shape[1]))
        return grad_weight, None


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        padded_vocab_size = ((config.vocab_size + 63) // 64) * 64
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
        })
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)

        if USE_BIGRAM_HASH:
            assert BIGRAM_DIM <= config.n_embd
            # Preserve the reference initialization RNG stream for fixed signs
            # and all dense weights; only the zeroed feature table gets larger.
            self.bigram_embed = nn.Embedding(32768, BIGRAM_DIM)
            if BIGRAM_VOCAB_SIZE != 32768:
                self.bigram_embed = nn.Embedding(
                    BIGRAM_VOCAB_SIZE, BIGRAM_DIM,
                    _weight=torch.zeros(BIGRAM_VOCAB_SIZE, BIGRAM_DIM),
                )
            sign_table = torch.randn(TOKENIZER_VOCAB_SIZE, BIGRAM_DIM).sign().to(torch.bfloat16)
            self.register_buffer("bigram_sign_table", sign_table, persistent=True)
            self.bigram_lambda = nn.Parameter(torch.tensor(BIGRAM_INIT_LAMBDA))
            assert BIGRAM_VOCAB_SIZE == _EMB_V_BG and padded_vocab_size == _EMB_V_TOK
        else:
            self.bigram_embed = None
            self.bigram_lambda = None
        self.smear_lambda = nn.Parameter(torch.tensor(SMEAR_INIT_LAMBDA)) if USE_SMEAR else None
        cos, sin = self._precompute_rotary_embeddings(config.sequence_len, config.n_embd // config.n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
    @torch.no_grad()
    def init_weights(self) -> None:
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.3343)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.00054)
        s = math.sqrt(3.0) * self.config.n_embd**-0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -QK_INIT_MULT * s, QK_INIT_MULT * s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -QK_INIT_MULT * s, QK_INIT_MULT * s)
            if USE_NONZERO_VO_INIT:
                # Record-setting modded-nanoGPT variants moved V/O away from the
                # old random-V/zero-O start. Keep the scale deliberately small.
                vo_bound = math.sqrt(3.0) * VO_INIT_STD_MULT * self.config.n_embd**-0.5
                torch.nn.init.uniform_(block.attn.c_v.weight, -vo_bound, vo_bound)
                torch.nn.init.uniform_(block.attn.c_proj.weight, -vo_bound, vo_bound)
            else:
                torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
                torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -0.24996 * s, 0.24996 * s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
            torch.nn.init.zeros_(block.attn.gate_weight)
            torch.nn.init.zeros_(block.attn.sink)
            block.resid_lambda.fill_(1.0)
            block.x0_lambda.fill_(0.06)
        if self.bigram_embed is not None:
            # Zero init makes the feature start as an exact no-op; the learned
            # lambda is therefore safe even though it starts at 0.05.
            torch.nn.init.zeros_(self.bigram_embed.weight)
            self.bigram_lambda.fill_(BIGRAM_INIT_LAMBDA)
        if self.smear_lambda is not None:
            self.smear_lambda.fill_(SMEAR_INIT_LAMBDA)
        cos, sin = self._precompute_rotary_embeddings(self.config.sequence_len, self.config.n_embd // self.config.n_head)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
    def _precompute_rotary_embeddings(self, seq_len: int, head_dim: int, base: int = 100000):
        device = self.transformer.wte.weight.device
        freqs = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (freqs / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        table = torch.outer(t, inv_freq)
        cos = table.cos().to(COMPUTE_DTYPE)                              #TKC
        sin = table.sin().to(COMPUTE_DTYPE)                              #TKC
        cos = torch.cat((cos, cos), dim=-1)[None, :, None, :]   #TKC [1, T, 1, head_dim]
        sin = torch.cat((sin, -sin), dim=-1)[None, :, None, :]  #TKC sign baked in
        return cos, sin
    def get_device(self) -> torch.device:
        return self.transformer.wte.weight.device
    def estimate_flops(self) -> int:
        """Estimate FLOPs per token (forward + backward). Attention QK^T and AV are O(T) per token."""
        nparams = sum(p.numel() for p in self.parameters())
        non_matmul = self.transformer.wte.weight.numel() + 2 * self.config.n_layer  # per-block scalars
        if self.bigram_embed is not None:
            non_matmul += self.bigram_embed.weight.numel()
        if self.bigram_lambda is not None:
            non_matmul += self.bigram_lambda.numel()
        if self.smear_lambda is not None:
            non_matmul += self.smear_lambda.numel()
        h = self.config.n_head
        d = self.config.n_embd // self.config.n_head
        t = self.config.sequence_len
        # QK^T: 2*h*d*T per token, AV: 2*h*d*T per token, x3 for fwd+bwd
        attn_flops = self.config.n_layer * 12 * h * d * t
        return 6 * (nparams - non_matmul) + attn_flops
    def setup_optimizer(self):
        scalar_params = []
        qk_params = []
        matrix_params = []
        for block in self.transformer.h:
            scalar_params.extend([block.resid_lambda, block.x0_lambda])
            qk_params.extend([block.attn.c_q.weight, block.attn.c_k.weight])
            matrix_params.extend([block.attn.c_v.weight, block.attn.c_proj.weight])
            matrix_params.extend(block.mlp.parameters())
        if self.smear_lambda is not None:
            scalar_params.append(self.smear_lambda)
        if self.bigram_lambda is not None:
            scalar_params.append(self.bigram_lambda)
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        dmodel_lr_scale = (self.config.n_embd / 768) ** -0.5
        param_groups = [
            dict(kind="adamw", params=embedding_params, lr=EMBEDDING_LR * dmodel_lr_scale, betas=EMBEDDING_BETAS, eps=ADAM_EPS, weight_decay=EMBEDDING_WEIGHT_DECAY),
            dict(kind="adamw", params=lm_head_params, lr=UNEMBEDDING_LR * dmodel_lr_scale, betas=HEAD_BETAS, eps=ADAM_EPS, weight_decay=HEAD_WEIGHT_DECAY),
            dict(kind="adamw", params=scalar_params, lr=SCALAR_LR, betas=SCALAR_BETAS, eps=ADAM_EPS, weight_decay=SCALAR_WEIGHT_DECAY),
        ]
        gate_params = [block.attn.gate_weight for block in self.transformer.h]
        sink_params = [block.attn.sink for block in self.transformer.h]
        if self.bigram_embed is not None:
            param_groups.append(dict(
                kind="adamw", params=list(self.bigram_embed.parameters()),
                lr=BIGRAM_LR * dmodel_lr_scale, betas=BIGRAM_BETAS,
                eps=ADAM_EPS, weight_decay=BIGRAM_WEIGHT_DECAY,
            ))
        if USE_QK_PAIR_MUON:
            param_groups.append(dict(
                kind="muon_qk_pair", params=qk_params, lr=MATRIX_LR, momentum=MUON_MOMENTUM_END,
                beta2=MUON_BETA2, ns_steps=MUON_NS_STEPS, weight_decay=ATTN_WEIGHT_DECAY,
                n_head=self.config.n_head, head_dim=self.config.n_embd // self.config.n_head,
            ))
        else:
            matrix_params.extend(qk_params)
        # the MLP Muon groups (5 matrices each, 23.1 / 20.8 ms, were the
        # optimizer's critical path. Split each into 3 + 2 matrices; per-matrix maths is
        # unchanged (every Muon op is batched per matrix). OPT_OWNERS below balances ranks.
        for shape in sorted({p.shape for p in matrix_params}):
            params = [p for p in matrix_params if p.shape == shape]
            chunks = [params[:3], params[3:]] if MLP_DIM in shape and len(params) == 5 else [params]
            wd = WEIGHT_DECAY if MLP_DIM in shape else ATTN_WEIGHT_DECAY
            for chunk in chunks:
                param_groups.append(dict(kind="muon", params=chunk, lr=MATRIX_LR, momentum=MUON_MOMENTUM_END, beta2=MUON_BETA2, ns_steps=MUON_NS_STEPS, weight_decay=wd))
        # appended last so the existing group indices/owners are unchanged
        param_groups.append(dict(kind="adamw", params=gate_params, lr=ATTN_GATE_LR * dmodel_lr_scale, betas=HEAD_BETAS, eps=ADAM_EPS, weight_decay=0.0))
        param_groups.append(dict(kind="adamw", params=sink_params, lr=ATTN_SINK_LR, betas=SCALAR_BETAS, eps=ADAM_EPS, weight_decay=0.0))
        opt = MuonAdamW(param_groups)
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
            group["family_weight_decay"] = group["weight_decay"]
        return opt
    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, loss_reduction: str = "mean"):
        _b, t = idx.shape
        assert t <= self.config.sequence_len
        cos, sin = self.cos[:, :t], self.sin[:, :t]
        nki_embed = (USE_NKI_EMBED_BWD and _HAS_NKI and self.bigram_embed is not None and idx.device.type == "neuron"
                     and idx.numel() % _NKI_PARTITION == 0)
        if not nki_embed:
            x = self.transformer.wte(idx).to(COMPUTE_DTYPE)
        if self.bigram_embed is not None:
            # Hash [previous token, current token] into a compact embedding table.
            # The first token of each sequence uses a reserved row.
            cur = idx.to(torch.int32)
            prev = torch.cat([torch.zeros_like(cur[:, :1]), cur[:, :-1]], dim=1)
            mod = BIGRAM_VOCAB_SIZE - 1
            h_tail = torch.bitwise_xor(36313 * cur, 27191 * prev) % mod
            h = torch.cat([torch.full_like(h_tail[:, :1], mod), h_tail[:, 1:]], dim=1)
            sign_idx = torch.bitwise_xor(cur, prev) % self.bigram_sign_table.shape[0]
            signs = self.bigram_sign_table[sign_idx].to(COMPUTE_DTYPE)
            if nki_embed:
                x, bg_rows = _EmbedPairNKI.apply(self.transformer.wte.weight, self.bigram_embed.weight, idx, h)
                x = x.to(COMPUTE_DTYPE)
                bg = bg_rows.to(COMPUTE_DTYPE) * signs
            else:
                bg = _EmbeddingIndexAdd.apply(self.bigram_embed.weight, h).to(COMPUTE_DTYPE) * signs
            x = torch.cat([
                x[..., :BIGRAM_DIM] + self.bigram_lambda.to(x.dtype) * bg,
                x[..., BIGRAM_DIM:],
            ], dim=-1)
        if self.smear_lambda is not None:
            # Direct one-token look-back. No future-token access; causality is preserved.
            prev_x = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
            x = x + self.smear_lambda.to(x.dtype) * prev_x
        x = norm(x)
        x0 = x
        v0 = None
        for block in self.transformer.h:
            x, v0 = block(x, x0, cos, sin, v0)
        x = norm(x)
        if targets is None or loss_reduction != "mean":
            # Scoring path, untouched: prepare.py's evaluate_bpb calls model(x) with no
            # targets and recomputes cross-entropy from these logits itself.
            logits = self.lm_head(x)[..., :self.config.vocab_size].float()
            logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)
            if targets is None:
                return logits
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
                reduction=loss_reduction,
            )
            if loss_reduction == "none":
                return loss.view_as(targets)
            return loss
        return fused_softcap_cross_entropy(
            x.reshape(-1, x.size(-1)),
            self.lm_head.weight[:self.config.vocab_size].to(x.dtype),
            targets.reshape(-1),
            LOGIT_SOFTCAP,
            self.config.vocab_size,
        )

def build_config(depth: int = DEPTH) -> GPTConfig:
    base_dim = depth * ASPECT_RATIO
    n_embd = ((base_dim + HEAD_DIM - 1) // HEAD_DIM) * HEAD_DIM
    n_head = n_embd // HEAD_DIM
    return GPTConfig(
        sequence_len=SEQ_LEN,
        vocab_size=TOKENIZER_VOCAB_SIZE,
        n_layer=depth,
        n_head=n_head,
        n_embd=n_embd,
    )

# -----------------------------------------------------------------------------
# Optimizer
POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

def _polar_express_impl(g, momentum_buffer, second, momentum, beta2, ns_steps):
    momentum_buffer.lerp_(g, 1 - momentum)
    g = g.lerp_(momentum_buffer, momentum)
    x = g.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else g
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if x.shape[-2] > x.shape[-1]:
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            xtx = x.mT @ x
            x = a * x + x @ (b * xtx + c * (xtx @ xtx))
    else:
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            xxt = x @ x.mT
            x = a * x + (b * xxt + c * (xxt @ xxt)) @ x
    g = x
    red_dim = -1 if g.shape[-2] >= g.shape[-1] else -2
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    second.lerp_(v_mean, 1 - beta2)
    step_size = second.clamp_min(1e-10).rsqrt()
    scaled = (v_mean * red_dim_size) * step_size.square()
    v_norm_new = scaled.sum(dim=(-2, -1), keepdim=True).sqrt()
    return g * (step_size * (v_norm / v_norm_new.clamp_min(1e-10))).to(g.dtype)

def _muon_weight_update_impl(g, w, momentum_buffer, second, lr, momentum, wd, beta2, ns_steps):
    update = _polar_express_impl(g, momentum_buffer, second, momentum, beta2, ns_steps)
    mask = (update * w) >= 0
    w.sub_(lr * update + lr * wd * w * mask)
    return w

try:
    import torch_neuronx  # noqa: F401
    _OPT_BACKEND = "neuron"
except ImportError:
    _OPT_BACKEND = "inductor"   # CUDA or CPU: the same optimizer maths through Inductor
_compiled_muon_weight_update = torch.compile(_muon_weight_update_impl, backend=_OPT_BACKEND, dynamic=False)

_compiled_polar_express = torch.compile(_polar_express_impl, backend=_OPT_BACKEND, dynamic=False)

# whole Muon group step in one compiled graph (grad stacking + update + bf16 copy-back); the separate eager
# copies and the standalone compiled update measured 17.5 ms vs 13.6 ms fused for a 3 x [1024, 10240] group .
def _muon_fused_impl(grads, params, w, momentum_buffer, second, lr, momentum, wd, beta2, ns_steps):
    g = torch.stack(grads).float()
    _muon_weight_update_impl(g, w, momentum_buffer, second, lr, momentum, wd, beta2, ns_steps)
    for p, wi in zip(params, w.unbind(0)):
        p.copy_(wi)

def _muon_pair_fused_impl(grads, params, w, momentum_buffer, second, lr, momentum, wd, beta2, ns_steps, n_head, head_dim):
    pairs = n_head // 2
    g = torch.cat([gr.view(pairs, 2 * head_dim, gr.shape[-1]) for gr in grads]).float()
    _muon_weight_update_impl(g, w, momentum_buffer, second, lr, momentum, wd, beta2, ns_steps)
    for i, p in enumerate(params):
        p.copy_(w[i * pairs:(i + 1) * pairs].reshape_as(p))

_compiled_muon_fused = torch.compile(_muon_fused_impl, backend=_OPT_BACKEND, dynamic=False)
_compiled_muon_pair_fused = torch.compile(_muon_pair_fused_impl, backend=_OPT_BACKEND, dynamic=False)
USE_FUSED_MUON = True

# Group order: embedding, head, scalars, bigram, qk pairs, v/o, c_proj[0:3], c_proj[3:5], c_fc[0:3], c_fc[3:5].
# owners for the fused-Muon costs (est. ms): r0 c_proj[0:3] 14 + embed 1.5 + head 1.2; r1 c_fc[0:3] 11.6 + qk 4.9;
# r2 bigram 9.8 + v/o 5.1 + scalars 0.6; r3 c_fc[3:5] 7.9 + c_proj[3:5] 7.8
OPT_OWNERS_4 = [0, 0, 2, 2, 1, 2, 0, 3, 1, 3, 3, 2]   # attention gates (tiny AdamW) on r3; sinks on r2

class MuonAdamW(torch.optim.Optimizer):
    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._optimizer_rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        loads = [0] * world
        self._group_owners = [0] * len(self.param_groups)
        sizes = [sum(p.numel() for p in group["params"]) for group in self.param_groups]
        # measured-cost owners for 4 ranks microbenchmark, ms):
        # r0 bigram 8.2 + c_proj x2 ~10.3; r1 qk 3.0 + c_fc x3 14.7;
        # r2 small AdamW + c_proj x3 ~13.4; r3 v/o 4.7 + c_fc x2 11.4.
        if world == 4 and len(self.param_groups) == len(OPT_OWNERS_4):
            for i, owner in enumerate(OPT_OWNERS_4):
                self._group_owners[i] = owner
                loads[owner] += sizes[i]
        else:
            for i in sorted(range(len(sizes)), key=lambda i: (-sizes[i], i)):
                owner = min(range(world), key=lambda rank: (loads[rank], rank))
                self._group_owners[i] = owner
                loads[owner] += sizes[i]
        print0(f"optimizer group owners={self._group_owners} parameter loads={loads}")
    @torch.no_grad()
    def _adamw_step_reference(self, group, do_update: bool):
        beta1, beta2 = group["betas"]
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
                state["grad_accum"] = torch.zeros_like(p)
            state["grad_accum"].add_(p.grad)
            if not do_update:
                continue
            grad = state["grad_accum"].mul_(1.0 / ADAM_ACCUM_STEPS)
            state["step"] += 1
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            p.mul_(1 - group["lr"] * group["weight_decay"])
            exp_avg.lerp_(grad, 1 - beta1)
            exp_avg_sq.lerp_(grad.square(), 1 - beta2)
            bias1 = 1 - beta1 ** state["step"]
            bias2 = 1 - beta2 ** state["step"]
            update = exp_avg / bias1 / ((exp_avg_sq / bias2).sqrt() + group["eps"])
            p.add_(update, alpha=-group["lr"])
            state["grad_accum"].zero_()
    @torch.no_grad()
    def _adamw_step(self, group, do_update: bool):
        # The provided native backend has a fused AdamW kernel whose learning
        # rate and step counters are tensor inputs, avoiding LR specialization.
        if group["params"][0].device.type != "neuron":
            return self._adamw_step_reference(group, do_update)
        # per-parameter eager ops batched into foreach ops (the scalar group paid ~2.8 ms in launches).
        live = [p for p in group["params"] if p.grad is not None]
        if not live or ADAM_ACCUM_STEPS > 1 or not do_update:
            return self._adamw_step_unbatched(group, do_update)
        params, grads32, avgs, squares, steps = [], [], [], [], []
        for p in live:
            state = self.state[p]
            if not state:
                state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                state["master"] = p.detach().to(torch.float32).clone()
                state["exp_avg"] = torch.zeros_like(state["master"])
                state["exp_avg_sq"] = torch.zeros_like(state["master"])
                state["grad32"] = torch.zeros_like(state["master"])
            params.append(state["master"])
            grads32.append(state["grad32"])
            avgs.append(state["exp_avg"])
            squares.append(state["exp_avg_sq"])
            steps.append(state["step"])
        torch._foreach_copy_(grads32, [p.grad for p in live])   # bf16 -> fp32, one launch
        torch._foreach_add_(steps, 1.0)
        beta1, beta2 = group["betas"]
        torch._fused_adamw_(
            params, grads32, avgs, squares, [], steps,
            lr=group["lr"], beta1=beta1, beta2=beta2,
            weight_decay=group["weight_decay"], eps=group["eps"],
            amsgrad=False, maximize=False,
        )
        torch._foreach_copy_(live, params)   # fp32 master -> bf16 parameter
    @torch.no_grad()
    def _adamw_step_unbatched(self, group, do_update: bool):
        # The provided native backend has a fused AdamW kernel whose learning
        # rate and step counters are tensor inputs, avoiding LR specialization.
        if group["params"][0].device.type != "neuron":
            return self._adamw_step_reference(group, do_update)
        params, grads, avgs, squares, steps = [], [], [], [], []
        live = []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                state["master"] = p.detach().to(torch.float32).clone()
                state["exp_avg"] = torch.zeros_like(state["master"])
                state["exp_avg_sq"] = torch.zeros_like(state["master"])
                if ADAM_ACCUM_STEPS > 1:
                    state["grad_accum"] = torch.zeros_like(state["master"])
            grad = p.grad.to(torch.float32)
            if ADAM_ACCUM_STEPS > 1:
                state["grad_accum"].add_(grad)
                if not do_update:
                    continue
                grad = state["grad_accum"] / ADAM_ACCUM_STEPS
            elif not do_update:
                continue
            state["step"].add_(1)
            live.append(p)
            params.append(state["master"])
            grads.append(grad)
            avgs.append(state["exp_avg"])
            squares.append(state["exp_avg_sq"])
            steps.append(state["step"])
        if params:
            beta1, beta2 = group["betas"]
            torch._fused_adamw_(
                params, grads, avgs, squares, [], steps,
                lr=group["lr"], beta1=beta1, beta2=beta2,
                weight_decay=group["weight_decay"], eps=group["eps"],
                amsgrad=False, maximize=False,
            )
            torch._foreach_copy_(live, params)   # fp32 master -> bf16 parameter
        if ADAM_ACCUM_STEPS > 1 and do_update:
            for p in live:
                self.state[p]["grad_accum"].zero_()
    @staticmethod
    def _polar_express_update(g, momentum_buffer, second, group):
        if g.device.type == "neuron":
            # The momentum schedule is a device input, avoiding specialization
            # on hundreds of Python float values during the ramp.
            momentum = torch.tensor(group["momentum"], dtype=torch.float32, device=g.device)
            return _compiled_polar_express(g, momentum_buffer, second, momentum, group["beta2"], group["ns_steps"])
        return _polar_express_impl(g, momentum_buffer, second, group["momentum"], group["beta2"], group["ns_steps"])
    @torch.no_grad()
    def _muon_step(self, group):
        params = group["params"]
        if not params:
            return
        p0 = params[0]
        state = self.state[p0]
        shape = p0.shape
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(len(params), *shape, dtype=torch.float32, device=p0.device)
        if "second_momentum_buffer" not in state:
            state_shape = (len(params), shape[-2], 1) if shape[-2] >= shape[-1] else (len(params), 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=torch.float32, device=p0.device)
        if "stacked_grads" not in state:
            state["stacked_grads"] = torch.empty(len(params), *shape, dtype=torch.float32, device=p0.device)
        first = "stacked_params" not in state
        if first:
            # fp32 master weights, kept across steps; the bf16 parameters are written from them.
            state["stacked_params"] = torch.empty(len(params), *shape, dtype=torch.float32, device=p0.device)
        g = state["stacked_grads"]
        w = state["stacked_params"]
        lr = group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5
        wd = group["weight_decay"]
        if USE_FUSED_MUON and not first and g.device.type == "neuron" and all(p.grad is not None for p in params):
            lr_input = torch.tensor(lr, dtype=torch.float32, device=g.device)
            momentum_input = torch.tensor(group["momentum"], dtype=torch.float32, device=g.device)
            _compiled_muon_fused([p.grad for p in params], params, w, state["momentum_buffer"], state["second_momentum_buffer"],
                                 lr_input, momentum_input, wd, group["beta2"], group["ns_steps"])
            return
        for i, p in enumerate(params):
            if p.grad is None:
                g[i].zero_()
            else:
                g[i].copy_(p.grad)
            if first:
                w[i].copy_(p)
        if g.device.type == "neuron":
            lr_input = torch.tensor(lr, dtype=torch.float32, device=g.device)
            momentum_input = torch.tensor(group["momentum"], dtype=torch.float32, device=g.device)
            _compiled_muon_weight_update(g, w, state["momentum_buffer"], state["second_momentum_buffer"], lr_input, momentum_input, wd, group["beta2"], group["ns_steps"])
        else:
            _muon_weight_update_impl(g, w, state["momentum_buffer"], state["second_momentum_buffer"], lr, group["momentum"], wd, group["beta2"], group["ns_steps"])
        torch._foreach_copy_(params, list(w.unbind(0)))
    @torch.no_grad()
    def _muon_qk_pair_step(self, group):
        """Muon Q/K updates on adjacent head-pairs instead of the full matrix."""
        params = group["params"]
        if not params:
            return
        n_head = group["n_head"]
        head_dim = group["head_dim"]
        assert n_head % 2 == 0
        p0 = params[0]
        pairs_per_param = n_head // 2
        pair_shape = (2 * head_dim, p0.shape[-1])
        npairs = len(params) * pairs_per_param
        state = self.state[p0]
        if "pair_momentum_buffer" not in state:
            state["pair_momentum_buffer"] = torch.zeros(npairs, *pair_shape, dtype=torch.float32, device=p0.device)
        if "pair_second_momentum_buffer" not in state:
            second_shape = (npairs, pair_shape[-2], 1) if pair_shape[-2] >= pair_shape[-1] else (npairs, 1, pair_shape[-1])
            state["pair_second_momentum_buffer"] = torch.zeros(second_shape, dtype=torch.float32, device=p0.device)
        if "pair_stacked_grads" not in state:
            state["pair_stacked_grads"] = torch.empty(npairs, *pair_shape, dtype=torch.float32, device=p0.device)
        first = "pair_stacked_params" not in state
        if first:
            state["pair_stacked_params"] = torch.empty(npairs, *pair_shape, dtype=torch.float32, device=p0.device)
        g = state["pair_stacked_grads"]
        w = state["pair_stacked_params"]
        if USE_FUSED_MUON and not first and g.device.type == "neuron" and all(p.grad is not None for p in params):
            lr = group["lr"] * max(1.0, pair_shape[-2] / pair_shape[-1]) ** 0.5
            lr_input = torch.tensor(lr, dtype=torch.float32, device=g.device)
            momentum_input = torch.tensor(group["momentum"], dtype=torch.float32, device=g.device)
            _compiled_muon_pair_fused([p.grad for p in params], params, w, state["pair_momentum_buffer"], state["pair_second_momentum_buffer"],
                                      lr_input, momentum_input, group["weight_decay"], group["beta2"], group["ns_steps"], n_head, head_dim)
            return
        cursor = 0
        for p in params:
            pv = p.view(n_head, head_dim, p.shape[-1]).view(pairs_per_param, 2 * head_dim, p.shape[-1])
            if p.grad is None:
                g[cursor:cursor + pairs_per_param].zero_()
            else:
                gv = p.grad.view(n_head, head_dim, p.shape[-1]).view(pairs_per_param, 2 * head_dim, p.shape[-1])
                g[cursor:cursor + pairs_per_param].copy_(gv)
            if first:
                w[cursor:cursor + pairs_per_param].copy_(pv)
            cursor += pairs_per_param
        lr = group["lr"] * max(1.0, pair_shape[-2] / pair_shape[-1]) ** 0.5
        wd = group["weight_decay"]
        if g.device.type == "neuron":
            lr_input = torch.tensor(lr, dtype=torch.float32, device=g.device)
            momentum_input = torch.tensor(group["momentum"], dtype=torch.float32, device=g.device)
            _compiled_muon_weight_update(g, w, state["pair_momentum_buffer"], state["pair_second_momentum_buffer"], lr_input, momentum_input, wd, group["beta2"], group["ns_steps"])
        else:
            _muon_weight_update_impl(g, w, state["pair_momentum_buffer"], state["pair_second_momentum_buffer"], lr, group["momentum"], wd, group["beta2"], group["ns_steps"])
        cursor = 0
        for p in params:
            updated = w[cursor:cursor + pairs_per_param].reshape_as(p)
            p.copy_(updated)
            cursor += pairs_per_param
    @torch.no_grad()
    def step(self, step_idx: int = 0):
        do_adam_update = ((step_idx + 1) % ADAM_ACCUM_STEPS == 0)
        for owner, group in zip(self._group_owners, self.param_groups):
            if owner != self._optimizer_rank:
                continue
            if group["kind"] == "adamw":
                self._adamw_step(group, do_adam_update)
            elif group["kind"] == "muon":
                self._muon_step(group)
            elif group["kind"] == "muon_qk_pair":
                self._muon_qk_pair_step(group)
            else:
                raise ValueError(f"unknown optimizer kind: {group['kind']}")
        if dist.is_initialized():
            # All replicas retain the complete model. Only optimizer work/state
            # is assigned to owners; every updated parameter is broadcast before
            # the step boundary, checkpointing, or another forward pass.
            # Native broadcast is zero(non-owner) followed by allreduce(SUM).
            # Submit the same tensors together to avoid one collective per parameter.
            params = []
            non_owned = []
            for owner, group in zip(self._group_owners, self.param_groups):
                params.extend(group["params"])
                if owner != self._optimizer_rank:
                    non_owned.extend(group["params"])
            if non_owned:
                torch._foreach_zero_(non_owned)
            dist.all_reduce_coalesced(params, op=dist.ReduceOp.SUM)

def sync_gradients(model: nn.Module) -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if grads:
        dist.all_reduce_coalesced(grads, op=dist.ReduceOp.AVG)

def save_checkpoint(path: Path, model: GPT, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": asdict(model.config),
        "meta": meta,
    }
    torch.save(payload, path)

def torch_load_weights(path: str | Path, map_location):
    return torch.load(path, map_location=map_location, weights_only=True)

def load_for_eval(checkpoint_path: str, device: torch.device) -> nn.Module:
    global COMPUTE_DTYPE
    COMPUTE_DTYPE = compute_dtype_for(device)
    payload = torch_load_weights(checkpoint_path, map_location="cpu")
    config = GPTConfig(**payload["model_config"])
    model = GPT(config)
    model.init_weights()
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device)
    model.eval()
    return model



def make_stream_dataloader(tokenizer, batch_size: int, seq_len: int, device, rank: int, world_size: int):
    """Train rows built the way the trusted scorer builds validation rows (prepare.make_eval_dataloader).

    The scorer appends every document (BOS-prefixed) to one token stream and cuts rows of seq_len + 1 tokens with
    stride seq_len, so every token is scored, rows usually start mid-document and span document boundaries. The
    default training sampler instead packs whole documents best-fit, discards document tails (~39% of tokens on the
    provided shards) and repeats identical rows each pass. This sampler reads the provided train row groups of this
    rank, discards nothing, and reshuffles row-group and document order on every pass after the first.
    """
    import random
    import pyarrow.parquet as pq
    from prepare import _row_groups_for_split
    row_cap = seq_len + 1
    bos = tokenizer.get_bos_token_id()
    groups = _row_groups_for_split("train", rank, world_size)
    state = {"epoch": 0}
    token_stream: list[int] = []
    row_buffer = torch.empty((batch_size, row_cap), dtype=torch.long)
    inputs = torch.empty((batch_size, seq_len), dtype=torch.int32, device=device)
    targets = torch.empty((batch_size, seq_len), dtype=torch.long, device=device)

    def documents():
        epoch = 0
        while True:
            epoch += 1
            order = list(groups)   # ablation: no per-pass reshuffling of row groups
            for path, rg_idx in order:
                texts = pq.ParquetFile(path).read_row_group(rg_idx).column("text").to_pylist()
                for i in range(0, len(texts), TOKENIZER_BATCH_SIZE):
                    yield tokenizer.encode(texts[i:i + TOKENIZER_BATCH_SIZE], prepend=bos,
                                           num_threads=TOKENIZER_THREADS), epoch

    stream = documents()
    start = 0
    while True:
        for row_idx in range(batch_size):
            while len(token_stream) - start < row_cap:
                docs, epoch = next(stream)
                state["epoch"] = epoch
                if start:
                    del token_stream[:start]
                    start = 0
                for doc in docs:
                    token_stream.extend(doc)
            row_buffer[row_idx] = torch.tensor(token_stream[start:start + row_cap], dtype=torch.long)
            start += seq_len          # stride seq_len, like the scorer: every target token is used exactly once
        inputs.copy_(row_buffer[:, :-1].to(dtype=torch.int32))
        # (Codex X-001): BOS targets have zero bytes and are excluded from the scored BPB
        # (prepare.evaluate_bpb masks nbytes == 0), so do not spend training loss on them.
        # Inputs keep BOS; only the target is ignored (-1), which the fused loss already handles.
        train_y = row_buffer[:, 1:].clone()
        train_y.masked_fill_(train_y == bos, -1)
        targets.copy_(train_y)
        yield inputs, targets, dict(state)

def lr_multiplier(step: int, progress: float = 0.0) -> float:
    if step < WARMUP_STEPS:
        return (step + 1) / max(1, WARMUP_STEPS)

    warmdown_start = 1.0 - WARMDOWN_RATIO
    if progress <= warmdown_start:
        return 1.0
    wd_progress = (progress - warmdown_start) / WARMDOWN_RATIO
    wd_progress = min(max(wd_progress, 0.0), 1.0)
    if wd_progress >= 0.95:
        return FINAL_LR_FRAC
    bucket = min(int((wd_progress / 0.95) * WARMUP_STEPS),
                 WARMUP_STEPS - 1)
    return (WARMUP_STEPS - bucket) / WARMUP_STEPS

def muon_momentum(step: int) -> float:
    frac = min(step / MUON_MOMENTUM_WARMUP, 1.0)
    return (1 - frac) * MUON_MOMENTUM_START + frac * MUON_MOMENTUM_END

def run_profile(model, orig_model, optimizer, train_loader, x, y, grad_accum_steps, device, rank, num_steps, warmup=3):
    from collections import defaultdict
    times, marks = defaultdict(float), {}
    def now():
        synchronize(device)
        return time.monotonic()
    def pre_hook(name):
        def f(_m, _i):
            marks[name] = now()
        return f
    def post_hook(name):
        def f(_m, _i, _o):
            times["fwd/" + name] += now() - marks[name]
        return f
    watched = [("wte", orig_model.transformer.wte), ("lm_head", orig_model.lm_head)]
    for block in orig_model.transformer.h:
        watched += [("attn (all layers)", block.attn), ("mlp (all layers)", block.mlp)]
    handles = []
    for name, mod in watched:
        handles.append(mod.register_forward_pre_hook(pre_hook(name)))
        handles.append(mod.register_forward_hook(post_hook(name)))
    optimizer.zero_grad(set_to_none=True)
    for step in range(warmup + num_steps):
        if step == warmup:
            times.clear()
        for _ in range(grad_accum_steps):
            t0 = now()
            loss = model(x, y)
            t1 = now()
            (loss / grad_accum_steps).backward()
            t2 = now()
            x, y, _ = next(train_loader)
            t3 = now()
            times["fwd/TOTAL"] += t1 - t0
            times["bwd/TOTAL"] += t2 - t1
            times["data next(loader)"] += t3 - t2
        t4 = now()
        sync_gradients(model)
        t5 = now()
        optimizer.step(step)
        t6 = now()
        optimizer.zero_grad(set_to_none=True)
        t7 = now()
        times["grad allreduce"] += t5 - t4
        times["optimizer.step"] += t6 - t5
        times["zero_grad"] += t7 - t6
    for h in handles:
        h.remove()
    if rank == 0:
        modules = sum(v for k, v in times.items() if k.startswith("fwd/") and k != "fwd/TOTAL")
        times["fwd/softcap+xent+glue"] = times["fwd/TOTAL"] - modules
        total = sum(v for k, v in times.items() if not k.startswith("fwd/") or k == "fwd/TOTAL")
        per_step = total / num_steps
        print(f"--- profile: {per_step:.3f} s/step  ~{TOTAL_BATCH_SIZE / per_step:,.0f} tok/s (sync-inflated)")
        for k, v in sorted(times.items(), key=lambda kv: -kv[1]):
            print(f"{k:26s} {1000 * v / num_steps:9.1f} ms/step  {100 * v / total:5.1f}%")


@dataclass(frozen=True)
class TrainStage:
    name: str
    seq_len: int
    device_batch: int
    total_batch: int

def choose_train_stage(step: int, progress: float) -> TrainStage:
    if USE_SEQ_CURRICULUM and WARM_BOTH_CONTEXTS_DURING_STARTUP and step < TRAIN_STARTUP_STEPS_EXCLUDED:
        use_long = (step % 2 == 1)
    else:
        use_long = (not USE_SEQ_CURRICULUM) or progress >= LONG_CONTEXT_PROGRESS
    if use_long:
        seq_len, device_batch, name = LONG_SEQ_LEN, LONG_DEVICE_BATCH_SIZE, "long"
    else:
        seq_len, device_batch, name = SHORT_SEQ_LEN, SHORT_DEVICE_BATCH_SIZE, "short"
    total_batch = FULL_TOTAL_BATCH_SIZE if progress >= BATCH_GROW_PROGRESS else EARLY_TOTAL_BATCH_SIZE
    # During excluded startup we care about compiling shapes, not batch scheduling.
    if step < TRAIN_STARTUP_STEPS_EXCLUDED:
        total_batch = EARLY_TOTAL_BATCH_SIZE
    return TrainStage(name, seq_len, device_batch, total_batch)

def stage_grad_accum(stage: TrainStage, world_size: int) -> int:
    micro = stage.device_batch * stage.seq_len * world_size
    if stage.total_batch % micro != 0:
        raise ValueError(f"stage total_batch={stage.total_batch} must divide micro_tokens={micro}")
    return stage.total_batch // micro

def _causality_check_cpu(model, tokenizer):
    global COMPUTE_DTYPE
    saved_dtype = COMPUTE_DTYPE
    COMPUTE_DTYPE = torch.float32
    try:
        cpu_model = GPT(model.config)
        cpu_model.load_state_dict({k: v.detach().to("cpu", torch.float32) for k, v in model.state_dict().items()})
        cpu_model.eval()
        return causality_check(cpu_model, tokenizer, EVAL_DEVICE_BATCH_SIZE, EVAL_SEQ_LEN, torch.device("cpu"))
    finally:
        COMPUTE_DTYPE = saved_dtype

def main() -> None:
    # hardware stochastic rounding for bf16 results during training only. Set here, before
    # the runtime starts, so load_for_eval (the scorer never calls main) stays deterministic.
    os.environ.setdefault("NEURON_RT_STOCHASTIC_ROUNDING_EN", "1")
    # a distinct seed per rank makes rounding noise independent across ranks, so it
    # averages down in the gradient all-reduce; weights stay identical (owners broadcast them).
    os.environ.setdefault("NEURON_RT_STOCHASTIC_ROUNDING_SEED", str(42 + int(os.environ.get("LOCAL_RANK", "0"))))
    parser = argparse.ArgumentParser(description="AutonomousFrontier reference (neuron-trn2 recipe)")
    parser.add_argument("--device-type", type=str, default="")
    parser.add_argument("--num-steps", type=int, default=int(os.environ.get("AF_NUM_STEPS", NUM_STEPS)))
    parser.add_argument("--max-train-seconds", type=int, default=int(os.environ.get("AF_MAX_TRAIN_SECONDS", MAX_TRAIN_SECONDS)))
    parser.add_argument("--out-dir", type=str, default=os.environ.get("AF_RUN_DIR", "out"))
    parser.add_argument("--eval-public", action=argparse.BooleanOptionalAction, default=os.environ.get("AF_EVAL_PUBLIC", "1") != "0")
    parser.add_argument("--eval-tokens", type=int, default=int(os.environ.get("AF_EVAL_TOKENS", str(4 * 524288))))
    parser.add_argument("--compile", action="store_true", default=os.environ.get("AF_COMPILE", "1") != "0",
                        help="enable torch.compile on the full model")
    parser.add_argument("--compile-only", action="store_true",
                        help="run one synthetic optimizer step to warm the compile cache, then exit")
    parser.add_argument("--profile-steps", type=int, default=0,
                        help="time this many optimizer steps by phase and exit (eager only)")
    parser.add_argument("--nki-relu2", action="store_true", default=os.environ.get("AF_NKI_RELU2", "1") != "0",
                        help="use the example fused NKI relu(x)**2 kernel in the MLP (Neuron only; illustration)")
    args = parser.parse_args()
    global USE_NKI_RELU2
    USE_NKI_RELU2 = args.nki_relu2
    device_type = detect_device_type(args.device_type)
    ddp, rank, _local_rank, world_size, device = init_runtime(device_type)
    global COMPUTE_DTYPE
    COMPUTE_DTYPE = compute_dtype_for(device)
    print0(f"device={device} dtype={COMPUTE_DTYPE} world_size={world_size}")
    print0(f"training target={args.num_steps} steps max_seconds={args.max_train_seconds} official_budget={TRAIN_TIME_BUDGET_SECONDS}s")
    tokenizer = ensure_tokenizer(build_if_missing=False)
    config = build_config()
    print0(f"model_config={json.dumps(asdict(config), indent=2)}")
    model = GPT(config)
    model.init_weights()
    model.to(device)
    if device.type == "neuron" and COMPUTE_DTYPE == torch.bfloat16:
        # Trainium is fastest in bf16: keep the weights themselves in bf16 so no per-call fp32->bf16 casts,
        # gradients stay bf16 (half the all-reduce), and the optimizer keeps fp32 master copies on owner ranks.
        model.to(dtype=torch.bfloat16)
    num_params = sum(p.numel() for p in model.parameters())
    flops_per_token = model.estimate_flops()
    print0(f"num_params={num_params:,} flops_per_token={flops_per_token:e}")
    orig_model = model
    if args.compile:
        compile_backend = "neuron" if device_type == "neuron" else "inductor"
        model = torch.compile(model, backend=compile_backend, dynamic=False)
        print0(f"torch.compile enabled (backend={compile_backend})")

    short_stage = TrainStage("short", SHORT_SEQ_LEN, SHORT_DEVICE_BATCH_SIZE, EARLY_TOTAL_BATCH_SIZE)
    long_stage = TrainStage("long", LONG_SEQ_LEN, LONG_DEVICE_BATCH_SIZE, FULL_TOTAL_BATCH_SIZE)
    short_micro = short_stage.device_batch * short_stage.seq_len * world_size
    long_micro = long_stage.device_batch * long_stage.seq_len * world_size
    if short_micro != long_micro:
        raise ValueError(f"curriculum micro token mismatch: short={short_micro} long={long_micro}")
    print0(
        f"bestshot schedule: micro_tokens={long_micro:,} "
        f"batch={EARLY_TOTAL_BATCH_SIZE:,}->{FULL_TOTAL_BATCH_SIZE:,} "
        f"seq={SHORT_SEQ_LEN}->{LONG_SEQ_LEN} at progress={LONG_CONTEXT_PROGRESS:.2f}"
    )
    print0(
        f"features: bigram={USE_BIGRAM_HASH} smear={USE_SMEAR} nonzero_vo={USE_NONZERO_VO_INIT} "
        f"qk_pair_muon={USE_QK_PAIR_MUON} adam_accum={ADAM_ACCUM_STEPS} "
        f"value_residual={USE_VALUE_RESIDUAL}"
    )
    if args.compile_only:
        optimizer = model.setup_optimizer()
        compile_stages = [short_stage, long_stage] if USE_SEQ_CURRICULUM else [long_stage]
        for compile_idx, st in enumerate(compile_stages):
            st = TrainStage(st.name, st.seq_len, st.device_batch, EARLY_TOTAL_BATCH_SIZE)
            ga = stage_grad_accum(st, world_size)
            synthetic_x = torch.zeros((st.device_batch, st.seq_len), dtype=torch.int32).to(device)
            synthetic_y = torch.zeros((st.device_batch, st.seq_len), dtype=torch.int32).to(device)
            model.zero_grad(set_to_none=True)
            for _ in range(ga):
                loss = model(synthetic_x, synthetic_y)
                (loss / ga).backward()
            sync_gradients(model)
            optimizer.step(compile_idx)
            synchronize(device)
            print0(f"compile-only stage={st.name} shape=({st.device_batch},{st.seq_len}) completed")
        cleanup_runtime()
        return
    # Keep independent iterators so switching context does not rebuild the data pipeline.
    streams = {}
    needed = [("long", LONG_DEVICE_BATCH_SIZE, LONG_SEQ_LEN)]
    if USE_SEQ_CURRICULUM:
        needed.insert(0, ("short", SHORT_DEVICE_BATCH_SIZE, SHORT_SEQ_LEN))
    for name, db, seq in needed:
        loader = make_stream_dataloader(tokenizer, db, seq, device, rank, world_size)
        x0, y0, state0 = next(loader)
        streams[name] = {"loader": loader, "x": x0, "y": y0, "state": state0}
    optimizer = model.setup_optimizer()
    if args.profile_steps > 0:
        assert not args.compile, "profile in eager mode; hooks and syncs break the compiled graph"
        stream = streams["long"]
        profile_stage = TrainStage("long", LONG_SEQ_LEN, LONG_DEVICE_BATCH_SIZE, FULL_TOTAL_BATCH_SIZE)
        profile_ga = stage_grad_accum(profile_stage, world_size)
        run_profile(model, orig_model, optimizer, stream["loader"], stream["x"], stream["y"], profile_ga, device, rank, args.profile_steps)
        cleanup_runtime()
        return
    loop_started = time.monotonic()
    budget_started = loop_started
    smooth_loss = 0.0
    total_train_tokens = 0
    step = 0
    recent_step_times: list[float] = []
    startup_allowance_est = 0.0
    def launch_forward_backward(step_idx: int):
        # Enqueue one training step's forward/backward on the current batch and fetch the next.
        stage_ = choose_train_stage(step_idx, min(max(0.0, (time.monotonic() - budget_started) / args.max_train_seconds), 1.0))
        ga_ = stage_grad_accum(stage_, world_size)
        stream_ = streams[stage_.name]
        optimizer.zero_grad(set_to_none=True)
        last_ = None
        for _ in range(ga_):
            loss_ = model(stream_["x"], stream_["y"])
            last_ = loss_.detach()
            (loss_ / ga_).backward()
            nx, ny, nstate = next(stream_["loader"])
            stream_["x"], stream_["y"], stream_["state"] = nx, ny, nstate
        return last_, stage_, ga_, stream_

    # one-step host/device pipelining. From step TRAIN_STARTUP_STEPS_EXCLUDED on, the next
    # step's forward/backward is enqueued before waiting on this step's synchronize(), so the device
    # is not idle while the host does boundary/stop/logging work. Device execution is in order, so
    # the maths is bit-identical. The first five steps stay strictly unpipelined, so the startup
    # allowance measured by the runner is unaffected; every boundary is still reported once, after
    # its step (and the synchronize) completed.
    prefetched = None
    while step < args.num_steps:
        t0 = time.monotonic()
        if prefetched is None:
            last_loss, stage, grad_accum_steps, stream = launch_forward_backward(step)
        else:
            last_loss, stage, grad_accum_steps, stream = prefetched
            prefetched = None
        if GRAD_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        sync_gradients(model)
        # Charged-budget LR schedule. The budget clock is reset after the fifth
        # completed optimizer step to mirror the official runner.
        progress = min(max(0.0, (time.monotonic() - budget_started) / args.max_train_seconds), 1.0)
        lrm = lr_multiplier(step, progress)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group["kind"] in {"muon", "muon_qk_pair"}:
                group["momentum"] = muon_momentum(step)
                group["weight_decay"] = group["family_weight_decay"]
        optimizer.step(step)
        # Only after the fifth boundary (step index 4) has been reported unpipelined.
        if step >= TRAIN_STARTUP_STEPS_EXCLUDED and step + 1 < args.num_steps:
            prefetched = launch_forward_backward(step + 1)
        synchronize(device)
        record_step_boundary(step)
        dt = time.monotonic() - t0
        # Compilation is excluded startup, not a prediction of steady-state cost.
        if step >= TRAIN_STARTUP_STEPS_EXCLUDED:
            recent_step_times.append(dt)
        train_loss = float(last_loss.item())
        if step + 1 == TRAIN_STARTUP_STEPS_EXCLUDED:
            now = time.monotonic()
            observed_startup = now - _PROCESS_STARTED
            startup_allowance_est = min(observed_startup, TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS)
            excess = max(
                0.0,
                observed_startup + STARTUP_LAUNCH_MARGIN_SECONDS - TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS,
            )
            budget_started = now - excess
        elapsed_after_step = time.monotonic() - budget_started
        reached_min_steps = step + 1 >= TRAIN_STARTUP_STEPS_EXCLUDED
        stop_after_step = (
            step + 1 >= args.num_steps
            or (
                reached_min_steps
                and (
                    elapsed_after_step >= args.max_train_seconds
                    or elapsed_after_step
                    + max(recent_step_times[-20:], default=0.0)
                    + CHECKPOINT_RESERVE_SECONDS
                    >= args.max_train_seconds
                )
            )
        )
        control = torch.tensor(
            [
                1 if (not math.isfinite(train_loss) or train_loss > 100) else 0,
                1 if stop_after_step else 0,
            ],
            device=device,
            dtype=torch.int32,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(control, op=dist.ReduceOp.MAX)
        if int(control[0].item()) != 0:
            raise RuntimeError(f"bad loss detected: {train_loss}")
        total_train_tokens += stage.total_batch
        smooth_loss = 0.9 * smooth_loss + 0.1 * train_loss
        debiased = smooth_loss / (1 - 0.9 ** (step + 1))
        tok_per_sec = stage.total_batch / max(dt, 1e-6)
        if rank == 0 and os.environ.get("TRAINIUM_TELEMETRY") == "1":
            # Already-synchronized timing; no extra accelerator synchronization.
            _peak = None
            _memfn = getattr(getattr(torch, device.type, None), "max_memory_allocated", None)
            if callable(_memfn):
                try:
                    _peak = int(_memfn())
                except Exception:
                    _peak = None
            print("HARNESS_METRIC " + json.dumps({
                "step": step + 1, "raw_loss": train_loss, "loss": debiased,
                "step_seconds": dt, "tokens_per_second": tok_per_sec,
                "tokens": stage.total_batch, "total_tokens": total_train_tokens,
                "ga": grad_accum_steps, "peak_memory_bytes": _peak,
                "memory_status": "available" if _peak is not None else "unavailable",
                "remaining_seconds": max(0.0, args.max_train_seconds - (time.monotonic() - budget_started))
            }), flush=True)
        if rank == 0 and (step < 5 or step % 10 == 0):
            remaining_steps = args.num_steps - step - 1
            remaining_time = max(0.0, args.max_train_seconds - (time.monotonic() - budget_started))
            print(
                f"step {step:05d} | loss {debiased:.4f} | lrm {lrm:.3f} | "
                f"dt {dt:.2f}s | tok/s {tok_per_sec:,.0f} | stage {stage.name} "
                f"seq {stage.seq_len} | batch {stage.total_batch:,} | ga {grad_accum_steps} | "
                f"remaining_steps {remaining_steps} | remaining_time {remaining_time:.0f}s | "
                f"epoch {stream['state']['epoch']}",
                flush=True,
            )
        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        step += 1
        if int(control[1].item()) != 0:
            break
    checkpoint_path = Path(args.out_dir) / "final.pt"
    budget_elapsed_before_save = time.monotonic() - budget_started
    if rank == 0:
        save_checkpoint(checkpoint_path, orig_model, {
            "step": step,
            "total_train_tokens": total_train_tokens,
            "budget_elapsed_before_save": budget_elapsed_before_save,
            "world_size": world_size,
            "compiled": args.compile,
        })
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    budget_elapsed_after_save = time.monotonic() - budget_started
    public_eval = None
    causal = None
    if args.eval_public:
        if os.environ.get("NEURON_RT_STOCHASTIC_ROUNDING_EN") == "1":
            # stochastic rounding makes this process's device logits nondeterministic,
            # so run the causality contract on a deterministic fp32 CPU copy of the trained
            # weights (same function; the scorer's own fresh-process load is deterministic).
            causal = _causality_check_cpu(orig_model, tokenizer)
        else:
            causal = causality_check(orig_model, tokenizer, EVAL_DEVICE_BATCH_SIZE, EVAL_SEQ_LEN, device)
        public_eval = evaluate_bpb(
            orig_model,
            tokenizer,
            EVAL_DEVICE_BATCH_SIZE,
            EVAL_SEQ_LEN,
            device,
            split="public_val",
            max_tokens=args.eval_tokens,
            timeout_seconds=EVAL_TIMEOUT_SECONDS,
        )
    if rank == 0:
        print("---")
        print(f"checkpoint_path:    {checkpoint_path}")
        print(f"training_seconds:  {budget_elapsed_before_save:.1f}")
        print(f"budget_seconds:    {TRAIN_TIME_BUDGET_SECONDS}")
        print(f"target_steps:      {args.num_steps}")
        print(f"max_train_seconds: {args.max_train_seconds}")
        print(f"startup_allowance_est: {startup_allowance_est:.1f}")
        print(f"charged_seconds_est:   {budget_elapsed_after_save:.1f}")
        print(f"over_budget:       {budget_elapsed_after_save > TRAIN_TIME_BUDGET_SECONDS}")
        print(f"total_seconds:     {time.monotonic() - loop_started:.1f}")
        print(f"compiled:          {args.compile}")
        print(f"nki_relu2:         {args.nki_relu2}")
        print(f"num_steps:         {step}")
        print(f"total_tokens_M:    {total_train_tokens / 1e6:.1f}")
        print(f"world_size:        {world_size}")
        print(f"lnc:               {os.environ.get('NEURON_LOGICAL_NC_CONFIG', '')}")
        print(f"seq_len:           {LONG_SEQ_LEN}")
        print(f"num_params_M:      {num_params / 1e6:.1f}")
        if causal is not None:
            print(f"causality_passed:  {causal['passed']}")
            print(f"causality_max_abs: {causal['max_abs_diff']:.6f}")
        if public_eval is not None:
            print(f"public_val_bpb:    {public_eval['val_bpb']:.6f}")
            print(f"eval_seconds:      {public_eval['eval_seconds']:.1f}")
            print(f"eval_timeout:      {public_eval['eval_timeout']}")
            print(f"eval_over_timeout: {public_eval['eval_over_timeout']}")
    cleanup_runtime()

if __name__ == "__main__":
    main()

