# Table of Knowledge: the neuron-trn2 recipe on one NVIDIA GB10

3 runs on cuda (gb10), None to None; metric `public_val_bpb` (lower is better). Effects are signed so that negative is better.

**Workload:** AWS's aws-baseline task (GPT on ClimbMix web text, 8,192-entry BPE, validation bits per byte) trained for 30 minutes on one NVIDIA GB10 (DGX, one process), starting from the neuron-trn2 recipe learned on Trainium2.

- **evidence:** one 30-minute run per test, each by a fresh agent session in a new workspace

## Recipe: the best known configuration (start here)

Start from the cuda-gb10 reference implementation: it is the neuron-trn2 reference with the changes below. The GB10 trains about 5.5 times fewer tokens than Trainium2 in 30 minutes, so it favours more, smaller steps.

- **Start from the neuron-trn2 recipe:** Data loader, model, embeddings, blocks, gate and sink, initialization, optimizer, schedule and numerics as in neuron-trn2 (af knowledge code-of NAME); its Trainium kernels are skipped automatically on CUDA.
- **CUDA attention:** Exact fused attention (F.scaled_dot_product_attention) with the learned sink as an extra key 0 with zero value, its logit carried in a padded head dimension, and a dummy query; 22% faster than the explicit softmax fallback, same maths.
- **Batch for this GPU:** TOTAL, EARLY and FULL_TOTAL_BATCH_SIZE 65,536 (2-step accumulation of 32 sequences): more optimizer steps in 30 minutes. 131,072 is untested here.
- **End-of-run reserve:** CHECKPOINT_RESERVE_SECONDS 10: with 3 the run overshot the 1,800 s budget by 5 s, mostly the checkpoint save.

## Path: measured steps from the baseline to the best

| Step | Change | Effect |
|---|---|---|
| 1 | First knowledge (no recipe): compile, 32 sequences per device, a background loader | -0.1294 |
| 2 | Recipe and measured path as text: the agent re-implemented the recipe without the kernels | -0.1925 |
| 3 | neuron-trn2 reference implementation, plus exact fused-SDPA attention and a 65,536-token batch | -0.2232 |

## Lessons

- On one NVIDIA GB10, start from this table's reference (the neuron-trn2 recipe adapted to CUDA): the Trainium kernels do not apply, but the recipe's data loader, model, optimizer and schedule transfer and gave the largest GPU gains. *Evidence: GB10 tests 1-3.* [draft]
- On NVIDIA GB10 (cuda, one GPU) the neuron-trn2 reference runs as-is but its CUDA attention fallback materializes the T x T softmax; replacing it with fused SDPA (sink = extra key 0 with zero value, its logit carried in a padded head dim, plus a dummy query 0) is exact and 22% faster (42.8k -> 52.4k tok/s). Even so GB10 trains about 5.5x fewer tokens than trn2 in 30 min (~94M). *Evidence: a recorded GB10 test.* [draft]
- GB10 30-min: neuron-trn2 recipe + fused SDPA attention + TOTAL batch 65,536 (EARLY/FULL_TOTAL_BATCH_SIZE) reached 1.0905 BPB (baseline 1.3137) in 1,312 steps / 86M tokens. Untested: whether 131,072 (the trn2 value, ~720 steps here) is better or worse. The script's charged-time estimate overshot 1800 s by 5 s at CHECKPOINT_RESERVE_SECONDS 3; use ~10 on this node. *Evidence: a recorded GB10 test.* [draft]

## Settings

| Setting | Isolated | Helped | Hurt | Median | Per doubling | Confidence | Finding |
|---|---|---|---|---|---|---|---|

## Code areas

| Area | Isolated | Helped | Hurt | Median | Confidence | Finding |
|---|---|---|---|---|---|---|
