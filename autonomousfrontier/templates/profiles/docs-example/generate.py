# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Try a trained model: continue a prompt with generated text.

    python generate.py RUN "prompt" [--tokens 200] [--temperature 0.8] [--top-k 40]

Loads runs/RUN/final.pt through that run's own train.py (its load_for_eval function), so
each run is rebuilt exactly as it was trained, and uses the tokenizer from prepare.py.
`af <node> generate` runs this on the execution node.
"""
import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import torch

from prepare import ensure_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("prompt", nargs="?", default="")
    ap.add_argument("--tokens", type=int, default=200, help="tokens to generate")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    a = ap.parse_args()

    folder = Path(os.environ.get("AF_RUNS", "runs")) / a.run  # af sets where runs live on this node
    checkpoint = folder / "final.pt"
    if not checkpoint.exists():
        sys.exit(f"no model saved for run {a.run} ({checkpoint} not found)")

    # The run's own train.py defines the model, the device choice and load_for_eval.
    spec = importlib.util.spec_from_file_location("trained", folder / "train.py")
    code = importlib.util.module_from_spec(spec)
    sys.modules["trained"] = code  # dataclasses in train.py need their module registered
    spec.loader.exec_module(code)
    device = torch.device(code.detect_device_type())
    model = code.load_for_eval(str(checkpoint), device)
    tokenizer = ensure_tokenizer()
    bos = tokenizer.get_bos_token_id()
    torch.manual_seed(0)

    # Fixed-shape decoding: every step feeds one window of SEQ_LEN tokens, padded on the
    # right, and reads the prediction at the last real token. Attention is causal, so the
    # padding never affects that prediction, and one shape means one compilation on
    # Trainium instead of one per length. Sampling happens on the CPU.
    window = code.SEQ_LEN
    seq = tokenizer.encode(a.prompt, prepend=bos)
    started = time.time()
    with torch.no_grad():
        for _ in range(a.tokens):
            ctx = seq[-window:]
            x = torch.full((1, window), bos, dtype=torch.int32)
            x[0, :len(ctx)] = torch.tensor(ctx, dtype=torch.int32)
            logits = model(x.to(device))[0, len(ctx) - 1].float().cpu() / a.temperature
            if a.top_k:
                kth = torch.topk(logits, a.top_k).values[-1]
                logits[logits < kth] = float("-inf")
            seq.append(int(torch.multinomial(torch.softmax(logits, dim=-1), 1)))
    print(tokenizer.decode(seq[1:]))
    print(f"\n[{a.tokens} tokens on {device.type} in {time.time() - started:.1f} s]", file=sys.stderr)


if __name__ == "__main__":
    main()
