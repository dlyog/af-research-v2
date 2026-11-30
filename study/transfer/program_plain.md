<!-- Derived from autoresearch/program.md of the AWS Neuron trainium-frontier starter kit (Apache-2.0).
     DLYog changes, for a like-for-like comparison: runs go through `af run` (instead of run.sh and git),
     results go to results.tsv, the time budget is 180 s, and the loop stops after 8 runs.
     Copyright 2026 DLYog Lab Research Services LLC for the changes. SPDX-License-Identifier: Apache-2.0 -->

# autoresearch

This is an experiment to have the LLM do its own research.

## Platform: AWS Trainium 2

This codebase runs on AWS Trainium 2 (trn2.3xlarge, LNC=2), not CUDA GPUs. Key platform differences:

- **Attention**: Uses `F.scaled_dot_product_attention` in eager mode (no torch.compile).
- **Device**: `torch.device("neuron")` with `torch.neuron.synchronize()` for timing.
- **Precision**: Model weights are bf16. Optimizer states are fp32.
- **Constraints**: First run compiles NEFF graphs (adds overhead). Changing tensor shapes triggers recompilation — avoid changing DEPTH/ASPECT_RATIO/batch size unless you accept the compile cost.
- Do NOT use `torch.cuda.*`, CUDA-specific libraries, or `torch.compile`.

## Setup

The training script is `profiles/<profile>/train.py` (the goal names the profile). Its `prepare.py`
(data, tokenizer, evaluation) is read-only. Read `train.py` for full context.

## Experimentation

The training script runs for a **fixed time budget of 180 seconds** (wall clock training time, excluding
startup/compilation). You launch it as: `af run --node aws-trn2 -m "what this run tests"`. It prints the
score (`public_val_bpb`) when it finishes.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only.
- Install new packages or add dependencies.
- Modify the evaluation harness. The evaluation in `prepare.py` is the ground truth metric.

**The goal is simple: get the lowest public_val_bpb.** Since the time budget is fixed, you don't need to worry about training time.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Removing something and getting equal or better results is a great outcome.

**The first run**: the baseline is already done (the goal gives its score).

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated), with a header row and 4 columns:

```
run	val_bpb	status	description
```

1. the run name `af run` printed (e.g. r002)
2. public_val_bpb achieved (e.g. 1.388065) — use 0.000000 for crashes
3. status: `keep`, `discard`, or `crash`
4. short text description of what this experiment tried

## The experiment loop

1. Tune `train.py` with an experimental idea by directly hacking the code.
2. Run the experiment: `af run --node aws-trn2 -m "..."` (in the foreground, with a 20-minute command timeout).
3. If it crashed, read the end of its log (`af log RUN`) and attempt a fix.
4. Record the results in the tsv.
5. If public_val_bpb improved (lower), you "advance", keeping the change.
6. If it is equal or worse, restore the best version: `af checkout best`.

**Budget**: stop after 8 runs (crashes count) and summarize what you tried and what worked.
