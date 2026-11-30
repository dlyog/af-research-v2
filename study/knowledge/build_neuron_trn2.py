# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the neuron-trn2 Table of Knowledge with a recipe and the measured improvement path.

    python study/knowledge/build_neuron_trn2.py --history knowledge.db --submissions DIR \\
        --baseline-train AWS_TRAIN_PY --baseline-score 1.263187

Inputs are read only. --history is the distilled run history (af schema); --submissions holds one folder
per improvement step (train.py + result.json with public_val_bpb); --baseline-score is AWS's original
train.py measured with af for 30 minutes on the same machine. The table keeps statistics, plain-language
descriptions and numbers only: no code, run names or notes.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from autonomousfrontier import distill, source  # noqa: E402

OUT = REPO / "autonomousfrontier" / "knowledge" / "neuron-trn2"

# Steps of the path: (first, last, description). Effects are computed from the step results.
PATH = [
    ("baseline", "5", "Redesign of the AWS baseline into the first strong model: 5 layers of width 1,024 instead of 10 "
     "narrow ones, 16 sequences per device with no gradient accumulation, a 131k-token batch, a hashed-bigram "
     "embedding, Muon with paired Q/K updates, separately tuned AdamW groups, a warmdown schedule, torch.compile"),
    ("5", "9", "MLP width 4,096 to 10,240 in four steps"),
    ("10", "11", "Train on every token: stream all documents like the evaluation does, instead of packing whole "
     "documents and discarding about 39% of the tokens"),
    ("11", "13", "Refine the streaming loader (order and reshuffling)"),
    ("13", "14", "Output-layer (unembedding) learning rate 0.001 to 0.002"),
    ("18", "19", "Bigram table 131,072 to 262,144 rows"),
    ("19", "20", "Final learning rate 2% of peak instead of 0"),
    ("21", "28", "Initialization of Q/K and V/O weights tuned (nonzero V/O, QK multiplier about 0.55)"),
    ("33", "34", "ReLU-squared MLP kernel and a shorter end-of-run reserve (more training time)"),
    ("37", "38", "32 sequences per device instead of 16 (fewer, larger steps)"),
    ("38", "39", "Fused, chunked softcapped cross-entropy (faster loss head)"),
    ("40", "43", "Matrix weight decay 0.003 to 0.01"),
    ("47", "48", "Optimizer work split across ranks by measured cost (same maths, faster steps)"),
    ("52", "53", "bf16 stochastic rounding in training"),
    ("55", "57", "Custom flash-attention kernels with rope and Q/K normalization folded in (faster steps)"),
    ("57", "58", "Kernels for the cross-entropy gradient and the embedding backward (faster steps)"),
    ("62", "63", "Per-token, per-head attention output gate 2*sigmoid(Wx), W initialized to 0"),
    ("63", "64", "Learned attention sink per head"),
    ("64", "66", "Attention weight decay 0.01 and gate learning rate 0.001"),
]

RECIPE_SUMMARY = (
    "From AWS's baseline train.py (1.263 BPB in 30 minutes), the best model reached 0.953. About three quarters "
    "of that came from the redesign and the data loader below; the rest from many small refinements. Implement "
    "the components in this order; the settings are the exact values of the best model.")

COMPONENTS = [
    ("Train on every token", "Build training rows the way the evaluation builds validation rows: append every "
     "BOS-prefixed document to one token stream and cut rows of 1,025 tokens with stride 1,024, reading this rank's "
     "row groups in order and reshuffling document order on every pass after the first. The baseline's sampler packs "
     "whole documents best-fit and throws away about 39% of the tokens.", -0.0370, "high"),
    ("Model shape", "DEPTH 5, ASPECT_RATIO 180, HEAD_DIM 128: width DEPTH*ASPECT_RATIO rounded up to a multiple of "
     "128 = 1,024, so 8 heads; MLP width 10,240 with ReLU-squared; sequence length 1,024; about 277M parameters "
     "including the bigram table.", None, "high"),
    ("Batch and time", "16 to 32 sequences per device with no gradient accumulation (DEVICE_BATCH_SIZE 32 at the "
     "end), TOTAL_BATCH_SIZE 131,072 tokens (32 x 1,024 x 4 processes). Train on time, not steps: NUM_STEPS very "
     "large so the 1,800 s budget ends training (the baseline stops at 1,000 steps). Memory: 32 sequences per device fit "
     "only with the fused, chunked cross-entropy (Numerics and speed), which never builds the full logits; without it "
     "use 16 per device with 2-step gradient accumulation (same 131k batch), or the device runs out of memory.",
     None, "high"),
    ("Hashed-bigram embedding", "A second embedding table of 524,288 rows x 256 dimensions indexed by a hash of "
     "(previous token, current token), e.g. (36313*cur XOR 27191*prev) mod (rows-1), with a reserved row for the "
     "first position and a random +-1 sign per (cur XOR prev); its rows are added to the first 256 dimensions of the "
     "token embedding, scaled by a learned scalar initialized to 0.05.", -0.0026, "medium"),
    ("Blocks", "Pre-norm RMSNorm. Each block first mixes x = a*x + b*x0 with learned scalars, where x0 is the "
     "normalized embedding; attention uses rotary embeddings, RMSNorm on q and k after rotary, scale 1/sqrt(128); "
     "MLP is ReLU-squared. Output logits softcapped: 15*tanh(z/15).", None, "high"),
    ("Attention output gate and sink", "Multiply each head's attention output by 2*sigmoid(W x) per token (W "
     "initialized to zero, so the gate starts at 1), and add a learned per-head sink: an extra key with zero value "
     "whose logit is a learned scalar in the softmax.", -0.0013, "medium"),
    ("Initialization", "Nonzero V and output-projection init (std multiplier about 0.52) and Q/K init multiplier "
     "about 0.55; zero-initialized gate.", -0.0016, "medium"),
    ("Optimizer", "Muon (5 Newton-Schulz steps) for the 2-D weights: learning rate 0.05, weight decay 0.0125 "
     "(attention 0.01), momentum warming up from 0.80 to 0.89 over 350 steps, second-moment beta 0.89; Q and K "
     "updated as adjacent head pairs. AdamW (eps 1e-10) for the rest: token embedding LR 0.2, betas (0.8, 0.99), "
     "decay 0.001; output layer LR 0.002, betas (0.8, 0.96), decay 0.01; scalars LR 0.3, betas (0.9, 0.95), no "
     "decay; bigram table LR 0.5, betas (0.85, 0.95), decay 0.0035; gate LR 0.001; sink LR 0.01.", -0.0065, "high"),
    ("Schedule (and no recompiles)", "Linear warmup over 20 steps; constant; then a warmdown over the last 62.5% of "
     "the time budget down to 2.5% of peak. On Trainium, take the warmdown in 20 discrete steps that reuse the "
     "warmup's multipliers (k/20): every new learning-rate value otherwise compiles a new graph and steps slow from "
     "about 1.2 s to 3.5-5 s.", -0.0015, "high"),
    ("Numerics and speed", "bf16 compute with fp32 master weights; bf16 stochastic rounding in training "
     "(NEURON_RT_STOCHASTIC_ROUNDING_EN=1, a different seed per rank); torch.compile with the neuron backend "
     "(the reference turns it on by default; in your own script add --compile to the profile's launch arguments, "
     "profile.json \"launch\": {\"neuron\": \"--compile\"}); speed matters because about 0.0005 BPB is worth 1% throughput. Later gains came from "
     "custom kernels (ReLU-squared MLP, flash attention, cross-entropy, embedding backward).", -0.0066, "medium"),
]

NEW_LESSONS = [
    {"text": "Fastest route to the best known result on this workload: start from the reference implementation "
             "(af knowledge reference neuron-trn2 --to profiles/aws-baseline/train.py), check it with a 3-minute run, "
             "then train. On other hardware, check that it runs and adapt only what that hardware needs.",
     "evidence": "the reference is the best model's code", "confidence": "high", "status": "draft"},
    {"text": "Start from the recipe, not from tuning: in one 30-minute attempt from AWS's baseline, an agent that "
             "tuned settings and throughput reached 1.157 BPB; the best model's redesign reached 1.032 and its full "
             "recipe 0.953. Implement the recipe's components in order and verify each with a short run.",
     "evidence": "one-shot run and the improvement path", "confidence": "high", "status": "draft"},
    {"text": "The baseline's data sampler discards about 39% of the training tokens; streaming every token like the "
             "evaluation does was the largest single gain after the redesign (about 0.037 BPB).",
     "evidence": "the improvement path", "confidence": "high", "status": "draft"},
]


# The code of each recipe component: functions, classes or Class.method names in the reference.
COMPONENT_CODE = {
    "Train on every token": ["make_stream_dataloader"],
    "Hashed-bigram embedding": ["GPT.forward", "_EmbeddingIndexAdd"],
    "Blocks": ["norm", "apply_rotary_emb", "relu_squared", "Linear", "MLP", "CausalSelfAttention", "Block"],
    "Attention output gate and sink": ["CausalSelfAttention._gate", "CausalSelfAttention.__init__"],
    "Initialization": ["GPT.init_weights"],
    "Optimizer": ["GPT.setup_optimizer", "_polar_express_impl", "_muon_weight_update_impl", "_muon_fused_impl", "MuonAdamW"],
    "Schedule (and no recompiles)": ["lr_multiplier", "muon_momentum"],
    "Numerics and speed": ["_FusedSoftcapCrossEntropy"],
}
KERNELS = ("Trainium kernels (NKI)", "Custom NKI kernels used on Trainium only, each with an eager fallback elsewhere: "
           "fused ReLU-squared, flash attention with rotary and q/k RMSNorm folded in, the softcapped "
           "cross-entropy gradient, and the token and bigram embedding backward.",
           ["_relu_sq_fwd", "_relu_sq_bwd", "_MLPProjectionReluSquaredNKI", "_NormedFlashAttention", "_ropenorm_bwd",
            "_ce_grad", "_softcap_expsum", "_softcap_grad", "embed_scatter_bwd_inplace", "_EmbedPairNKI"])
BANNED = ("competition", "submission", "leaderboard", "champion")


def code_of(src: str, names: list[str]) -> str:
    """Source of top-level functions/classes and Class.method entries, in the order given."""
    tree, lines, out = ast.parse(src), src.splitlines(), []
    top = {}
    for n in ast.walk(tree):   # kernels live inside try/if blocks: search the whole tree, first definition wins
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name not in top:
            top[n.name] = n
    for name in names:
        cls, _, meth = name.partition(".")
        node = top.get(cls)
        if node is not None and meth:
            node = next((m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == meth), None)
        if node is None:
            print(f"  (no {name} in the reference)")
            continue
        start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
        out.append("\n".join(lines[start - 1:node.end_lineno]))
    return "\n\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", required=True)
    ap.add_argument("--submissions", required=True)
    ap.add_argument("--baseline-train", required=True)
    ap.add_argument("--baseline-score", type=float, required=True)
    ap.add_argument("--setting-notes", help="JSON of {setting: {description}} (plain-language meaning of each)")
    a = ap.parse_args()
    subs = Path(a.submissions)
    score = {"baseline": a.baseline_score}
    for d in subs.iterdir():
        if (d / "result.json").exists() and d.name.isdigit():
            score[d.name] = json.loads((d / "result.json").read_text())["public_val_bpb"]
    best = max((d for d in score if d.isdigit()), key=int)

    table = distill.distill(Path(a.history), platform="neuron", profile="climbmix-nki", noise=0.0005)
    old = json.loads((OUT / "table.json").read_text()) if (OUT / "table.json").exists() else {}
    table["context"] = old.get("context")
    table["recipe"] = {
        "summary": RECIPE_SUMMARY,
        "components": [{"name": n, "what": w, **({"effect": e} if e is not None else {}), "confidence": c}
                       for n, w, e, c in COMPONENTS],
        "settings": {k: v for k, v in source.settings((subs / best / "train.py").read_text()).items()
                     if not k.startswith("_") and k not in ("OPT_OWNERS_4",)},
    }
    ref = (OUT / "reference" / "train.py").read_text()
    for comp in table["recipe"]["components"]:
        if comp["name"] in COMPONENT_CODE:
            comp["code"] = code_of(ref, COMPONENT_CODE[comp["name"]])
    table["recipe"]["components"].append({"name": KERNELS[0], "what": KERNELS[1], "platform": "neuron",
                                          "effect": -0.0069, "confidence": "medium", "code": code_of(ref, KERNELS[2])})
    if a.setting_notes:
        notes = {k: v.get("description") if isinstance(v, dict) else str(v)
                 for k, v in json.loads(Path(a.setting_notes).read_text()).items()}
        table["recipe"]["setting_notes"] = {k: d for k, d in notes.items() if k in table["recipe"]["settings"]
                                            and d and not any(b in d.lower() for b in BANNED)}
    table["path"] = [{"step": f"{i + 1}", "change": text, "effect": round(score[b] - score[s], 4)}
                     for i, (s, b, text) in enumerate(PATH) if s in score and b in score]
    table["lessons"] = NEW_LESSONS + [x for x in old.get("lessons", []) if x["text"] not in
                                      {y["text"] for y in NEW_LESSONS}]
    distill.write(table, OUT, "Table of Knowledge: GPT pre-training on one Trainium2 chip")
    print(f"{len(table['recipe']['components'])} recipe components, {len(table['recipe']['settings'])} settings, "
          f"{len(table['path'])} path steps, {len(table['lessons'])} lessons, {len(table['settings'])} setting rows")
    for s in table["path"]:
        print(f"  {s['effect']:+.4f}  {s['change'][:90]}")


if __name__ == "__main__":
    main()
