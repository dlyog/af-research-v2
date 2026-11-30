# Table of Knowledge: GPT pre-training on one Trainium2 chip

431 runs on neuron (trn2), 2026-09-15 to 2026-10-01; metric `public_val_bpb` (lower is better). Effects are signed so that negative is better.

**Workload:** GPT-style language model (5 layers, width 1,024, MLP 10,240, 277M parameters, 8,192-entry BPE vocabulary) pre-trained on ClimbMix web text for 30 minutes on one trn2.3xlarge (Trainium2, 4 logical NeuronCores at LNC=2), Muon for matrices and AdamW for the rest, scored by validation bits per byte. Lessons transfer best to similar models and budgets.

- **evidence:** a change counts only when it was the single change against its parent run; changes made together with others are counted under 'bundled' as weak evidence
- **effect:** metric change against the parent run, signed so that negative is better
- **rerun_offset:** +0.0038: how much worse a plain rerun of a parent scores, because parents are mostly the best run so far and partly lucky (measured: SEED-only reruns, effects [0.003314, 0.003793, 0.00414])
- **helped:** beat its parent by more than 0.0005 (conservative: the parent had the luck)
- **hurt:** worse than a plain rerun would be (effect above +0.0043); in between: no better than a rerun, counted as neutral
- **effect_per_doubling:** least-squares slope of the effect on log2(new/old), numeric settings, 3+ changes
- **confidence:** high: 4+ isolated changes, 75%+ agreeing; medium: 2+, 66%+; else low

## Recipe: the best known configuration (start here)

From AWS's baseline train.py (1.263 BPB in 30 minutes), the best model reached 0.953. About three quarters of that came from the redesign and the data loader below; the rest from many small refinements. Implement the components in this order; the settings are the exact values of the best model.

- **Train on every token:** Build training rows the way the evaluation builds validation rows: append every BOS-prefixed document to one token stream and cut rows of 1,025 tokens with stride 1,024, reading this rank's row groups in order and reshuffling document order on every pass after the first. The baseline's sampler packs whole documents best-fit and throws away about 39% of the tokens.
- **Model shape:** DEPTH 5, ASPECT_RATIO 180, HEAD_DIM 128: width DEPTH*ASPECT_RATIO rounded up to a multiple of 128 = 1,024, so 8 heads; MLP width 10,240 with ReLU-squared; sequence length 1,024; about 277M parameters including the bigram table.
- **Batch and time:** 16 to 32 sequences per device with no gradient accumulation (DEVICE_BATCH_SIZE 32 at the end), TOTAL_BATCH_SIZE 131,072 tokens (32 x 1,024 x 4 processes). Train on time, not steps: NUM_STEPS very large so the 1,800 s budget ends training (the baseline stops at 1,000 steps). Memory: 32 sequences per device fit only with the fused, chunked cross-entropy (Numerics and speed), which never builds the full logits; without it use 16 per device with 2-step gradient accumulation (same 131k batch), or the device runs out of memory.
- **Hashed-bigram embedding:** A second embedding table of 524,288 rows x 256 dimensions indexed by a hash of (previous token, current token), e.g. (36313*cur XOR 27191*prev) mod (rows-1), with a reserved row for the first position and a random +-1 sign per (cur XOR prev); its rows are added to the first 256 dimensions of the token embedding, scaled by a learned scalar initialized to 0.05.
- **Blocks:** Pre-norm RMSNorm. Each block first mixes x = a*x + b*x0 with learned scalars, where x0 is the normalized embedding; attention uses rotary embeddings, RMSNorm on q and k after rotary, scale 1/sqrt(128); MLP is ReLU-squared. Output logits softcapped: 15*tanh(z/15).
- **Attention output gate and sink:** Multiply each head's attention output by 2*sigmoid(W x) per token (W initialized to zero, so the gate starts at 1), and add a learned per-head sink: an extra key with zero value whose logit is a learned scalar in the softmax.
- **Initialization:** Nonzero V and output-projection init (std multiplier about 0.52) and Q/K init multiplier about 0.55; zero-initialized gate.
- **Optimizer:** Muon (5 Newton-Schulz steps) for the 2-D weights: learning rate 0.05, weight decay 0.0125 (attention 0.01), momentum warming up from 0.80 to 0.89 over 350 steps, second-moment beta 0.89; Q and K updated as adjacent head pairs. AdamW (eps 1e-10) for the rest: token embedding LR 0.2, betas (0.8, 0.99), decay 0.001; output layer LR 0.002, betas (0.8, 0.96), decay 0.01; scalars LR 0.3, betas (0.9, 0.95), no decay; bigram table LR 0.5, betas (0.85, 0.95), decay 0.0035; gate LR 0.001; sink LR 0.01.
- **Schedule (and no recompiles):** Linear warmup over 20 steps; constant; then a warmdown over the last 62.5% of the time budget down to 2.5% of peak. On Trainium, take the warmdown in 20 discrete steps that reuse the warmup's multipliers (k/20): every new learning-rate value otherwise compiles a new graph and steps slow from about 1.2 s to 3.5-5 s.
- **Numerics and speed:** bf16 compute with fp32 master weights; bf16 stochastic rounding in training (NEURON_RT_STOCHASTIC_ROUNDING_EN=1, a different seed per rank); torch.compile with the neuron backend (the reference turns it on by default; in your own script add --compile to the profile's launch arguments, profile.json "launch": {"neuron": "--compile"}); speed matters because about 0.0005 BPB is worth 1% throughput. Later gains came from custom kernels (ReLU-squared MLP, flash attention, cross-entropy, embedding backward).
- **Trainium kernels (NKI):** Custom NKI kernels used on Trainium only, each with an eager fallback elsewhere: fused ReLU-squared, flash attention with rotary and q/k RMSNorm folded in, the softcapped cross-entropy gradient, and the token and bigram embedding backward.

## Path: measured steps from the baseline to the best

| Step | Change | Effect |
|---|---|---|
| 1 | Redesign of the AWS baseline into the first strong model: 5 layers of width 1,024 instead of 10 narrow ones, 16 sequences per device with no gradient accumulation, a 131k-token batch, a hashed-bigram embedding, Muon with paired Q/K updates, separately tuned AdamW groups, a warmdown schedule, torch.compile | -0.2313 |
| 2 | MLP width 4,096 to 10,240 in four steps | -0.0122 |
| 3 | Train on every token: stream all documents like the evaluation does, instead of packing whole documents and discarding about 39% of the tokens | -0.0310 |
| 4 | Refine the streaming loader (order and reshuffling) | -0.0060 |
| 5 | Output-layer (unembedding) learning rate 0.001 to 0.002 | -0.0045 |
| 6 | Bigram table 131,072 to 262,144 rows | -0.0026 |
| 7 | Final learning rate 2% of peak instead of 0 | -0.0010 |
| 8 | Initialization of Q/K and V/O weights tuned (nonzero V/O, QK multiplier about 0.55) | -0.0019 |
| 9 | ReLU-squared MLP kernel and a shorter end-of-run reserve (more training time) | -0.0024 |
| 10 | 32 sequences per device instead of 16 (fewer, larger steps) | -0.0008 |
| 11 | Fused, chunked softcapped cross-entropy (faster loss head) | -0.0013 |
| 12 | Matrix weight decay 0.003 to 0.01 | -0.0021 |
| 13 | Optimizer work split across ranks by measured cost (same maths, faster steps) | -0.0003 |
| 14 | bf16 stochastic rounding in training | -0.0001 |
| 15 | Custom flash-attention kernels with rope and Q/K normalization folded in (faster steps) | -0.0024 |
| 16 | Kernels for the cross-entropy gradient and the embedding backward (faster steps) | -0.0021 |
| 17 | Per-token, per-head attention output gate 2*sigmoid(Wx), W initialized to 0 | -0.0012 |
| 18 | Learned attention sink per head | -0.0001 |
| 19 | Attention weight decay 0.01 and gate learning rate 0.001 | -0.0007 |

## Lessons

- Fastest route to the best known result on this workload: start from the reference implementation (af knowledge reference neuron-trn2 --to profiles/aws-baseline/train.py), check it with a 3-minute run, then train. On other hardware, check that it runs and adapt only what that hardware needs. *Evidence: the reference is the best model's code.* [draft]
- Start from the recipe, not from tuning: in one 30-minute attempt from AWS's baseline, an agent that tuned settings and throughput reached 1.157 BPB; the best model's redesign reached 1.032 and its full recipe 0.953. Implement the recipe's components in order and verify each with a short run. *Evidence: one-shot run and the improvement path.* [draft]
- The baseline's data sampler discards about 39% of the training tokens; streaming every token like the evaluation does was the largest single gain after the redesign (about 0.037 BPB). *Evidence: the improvement path.* [draft]
- Single-setting tuning had plateaued: most of the 171 isolated setting changes were no better than a rerun of the best run. The gains came from numerics, throughput and kernels, not from one more knob. *Evidence: this table: 171 isolated setting changes against the rerun offset.* [draft]
- The best run so far is optimistic. Re-running it with three other seeds scored 0.0033 to 0.0041 worse, while one 30-minute run otherwise varies by about 0.0004 (up to 0.0015). Confirm a small win with a rerun or a longer evaluation before promoting it. *Evidence: three seed-only reruns; repeated-run measurements.* [draft]
- A 2M-token validation cannot rank changes smaller than about 0.001. A 16M-token evaluation tracked an independent held-out evaluation within +0.0003 to +0.0006 in four checks. *Evidence: four comparisons of 16M-token and independent held-out scores.* [draft]
- At a fixed time budget, speed is score: about 0.0005 BPB per 1% more tokens per second for this model. Take a change when its speed gain plus its quality change is net better. *Evidence: throughput experiments.* [draft]
- A step took about 450 ms: forward 142 ms and backward 256 ms in compiled graphs, plus about 50 ms of optimizer and collectives. Dense matmuls ran at 38-44 TF/s of a peak near 87; compiler-inserted transposes took about 35% of forward matrix-engine time. *Evidence: step profiles.* [draft]
- Making the Linear matmuls nearly free cut the step by 25%: faster matmul kernels are the largest speed opportunity left on this model. *Evidence: a ceiling experiment.* [draft]
- An all-reduce of the 277M bf16 gradients took 7.5-7.9 ms; reduce-scatter plus all-gather was slower (11 + 38 ms). *Evidence: collective timings.* [draft]
- Splitting Muon's MLP parameter groups across ranks, balanced by measured cost, cut the optimizer's critical path from 23 to about 19 ms and improved the score. *Evidence: optimizer timing and score.* [draft]
- bf16 stochastic rounding in training improved the 16M-token score by about 0.0003 and, with a fixed seed, is deterministic from run to run. *Evidence: paired runs.* [draft]
- Compiler option -O3 crashed. The nemo distribution strategy, a 1024 scratchpad, mixed-precision accumulation and model-type options gave no gain; --distribution-strategy=llm-training helped slightly. *Evidence: compiler-option runs.* [draft]
- At 5 layers and width 1,024, an MLP of 10,240 was best: 9,216 (+0.006) and 11,264 (+0.002 to +0.004) were worse. Batches of 164k or 197k tokens, 16 heads of 64, a tail EMA, and data filtering or reordering did not help. *Evidence: closed directions.* [draft]

## Settings

| Setting | Isolated | Helped | Hurt | Median | Per doubling | Confidence | Finding |
|---|---|---|---|---|---|---|---|
| ASPECT_RATIO | 2 | 0 | 2 | +0.0121 |  | medium | Already tuned near 180: raising it (1 of 1) and lowering it (1 of 1) were worse than a rerun. |
| WEIGHT_DECAY | 12 | 2 | 1 | +0.0001 | +0.0010 | low | Raising it helped (2 helped, 1 hurt of 8; median -0.0000); Lowering it made no measurable difference (0 helped, 0 hurt of 4; median +0.0002); best runs used 0.01–0.0125. |
| WARMDOWN_RATIO | 11 | 0 | 0 | +0.0001 | -0.0004 | low | No measurable effect: 11 changes, none beyond a rerun of the parent. Best runs used 0.55–0.65. |
| BIGRAM_WEIGHT_DECAY | 10 | 0 | 0 | +0.0006 | +0.0001 | low | No measurable effect: 10 changes, none beyond a rerun of the parent. Best runs used 0.003–0.0035. |
| MLP_DIM | 10 | 3 | 4 | +0.0039 | -0.0076 | low | Raising it helped (3 helped, 2 hurt of 6; median +0.0010); Lowering it hurt (0 helped, 2 hurt of 4; median +0.0050); best runs used 10240. |
| BIGRAM_LR | 9 | 2 | 0 | +0.0003 | +0.0003 | low | Raising it made no measurable difference (0 helped, 0 hurt of 4; median +0.0009); Lowering it helped (2 helped, 0 hurt of 5; median +0.0001); best runs used 0.5. |
| MATRIX_LR | 8 | 0 | 0 | +0.0011 | +0.0042 | low | No measurable effect: 8 changes, none beyond a rerun of the parent. Best runs used 0.049–0.05. |
| FINAL_LR_FRAC | 7 | 1 | 0 | +0.0000 | -0.0003 | low | Raising it helped (1 helped, 0 hurt of 4; median -0.0000); Lowering it made no measurable difference (0 helped, 0 hurt of 3; median +0.0003); best runs used 0.02–0.03. |
| UNEMBEDDING_LR | 7 | 1 | 1 | +0.0018 | +0.0004 | low | Raising it was mixed (1 helped, 1 hurt of 4; median +0.0012); Lowering it made no measurable difference (0 helped, 0 hurt of 3; median +0.0023); best runs used 0.002. |
| BIGRAM_VOCAB_SIZE | 6 | 1 | 0 | +0.0009 | -0.0001 | low | Raising it helped (1 helped, 0 hurt of 5; median +0.0004); Lowering it made no measurable difference (0 helped, 0 hurt of 1; median +0.0017); best runs used 524288. |
| EMBEDDING_BETAS_1 | 6 | 1 | 0 | +0.0015 | -0.1118 | low | Raising it made no measurable difference (0 helped, 0 hurt of 1; median +0.0013); Lowering it helped (1 helped, 0 hurt of 5; median +0.0017); best runs used 0.99. |
| EMBEDDING_WEIGHT_DECAY | 6 | 0 | 0 | +0.0010 | -0.0002 | low | No measurable effect: 6 changes, none beyond a rerun of the parent. Best runs used 0.001. |
| LOGIT_SOFTCAP | 6 | 0 | 0 | +0.0003 | +0.0009 | low | No measurable effect: 6 changes, none beyond a rerun of the parent. Best runs used 15. |
| MUON_MOMENTUM_END | 6 | 1 | 0 | +0.0001 | -0.0051 | low | Lowering it helped (1 helped, 0 hurt of 6; median +0.0001); best runs used 0.88–0.9. |
| MUON_MOMENTUM_START | 6 | 0 | 1 | +0.0009 | +0.0123 | low | Raising it hurt (0 helped, 1 hurt of 2; median +0.0031); Lowering it made no measurable difference (0 helped, 0 hurt of 4; median +0.0005); best runs used 0.75–0.85. |
| MUON_BETA2 | 5 | 0 | 0 | +0.0002 | -0.0143 | low | No measurable effect: 5 changes, none beyond a rerun of the parent. Best runs used 0.88–0.9. |
| EMBEDDING_LR | 4 | 1 | 0 | +0.0008 | -0.0014 | low | Raising it made no measurable difference (0 helped, 0 hurt of 1; median +0.0009); Lowering it helped (1 helped, 0 hurt of 3; median +0.0007); best runs used 0.2. |
| HEAD_BETAS_1 | 4 | 0 | 0 | +0.0012 | +0.0154 | low | No measurable effect: 4 changes, none beyond a rerun of the parent. Best runs used 0.96. |
| HEAD_WEIGHT_DECAY | 4 | 0 | 0 | +0.0001 | -0.0002 | low | No measurable effect: 4 changes, none beyond a rerun of the parent. Best runs used 0.01. |
| MUON_MOMENTUM_WARMUP | 4 | 0 | 0 | +0.0004 | -0.0036 | low | No measurable effect: 4 changes, none beyond a rerun of the parent. Best runs used 300–400. |
| MUON_NS_STEPS | 4 | 0 | 0 | +0.0009 | -0.0026 | low | No measurable effect: 4 changes, none beyond a rerun of the parent. Best runs used 5. |
| ADAM_EPS | 3 | 0 | 0 | +0.0010 | +0.0002 | low | No measurable effect: 3 changes, none beyond a rerun of the parent. Best runs used 1e-10. |
| BIGRAM_BETAS_0 | 3 | 0 | 0 | +0.0014 | +0.0025 | low | No measurable effect: 3 changes, none beyond a rerun of the parent. Best runs used 0.85. |
| BIGRAM_BETAS_1 | 3 | 0 | 0 | +0.0006 | +0.0182 | low | No measurable effect: 3 changes, none beyond a rerun of the parent. Best runs used 0.95. |
| EMBEDDING_BETAS_0 | 3 | 0 | 0 | +0.0020 | +0.0052 | low | No measurable effect: 3 changes, none beyond a rerun of the parent. Best runs used 0.8. |
| HEAD_BETAS_0 | 3 | 0 | 0 | +0.0016 | +0.0054 | low | No measurable effect: 3 changes, none beyond a rerun of the parent. Best runs used 0.8. |
| SCALAR_BETAS_1 | 3 | 0 | 0 | +0.0019 | -0.0008 | low | No measurable effect: 3 changes, none beyond a rerun of the parent. Best runs used 0.95. |
| BIGRAM_DIM | 2 | 0 | 1 | +0.0041 |  | low | Raising it hurt (0 helped, 1 hurt of 2; median +0.0041); best runs used 256. |
| SCALAR_BETAS_0 | 2 | 0 | 0 | +0.0032 |  | low | No measurable effect: 2 changes, none beyond a rerun of the parent. Best runs used 0.9. |
| SCALAR_LR | 2 | 0 | 0 | +0.0036 |  | low | No measurable effect: 2 changes, none beyond a rerun of the parent. Best runs used 0.3. |
| ATTN_GATE_LR | 1 | 0 | 0 | +0.0016 |  | low | No measurable effect: 1 changes, none beyond a rerun of the parent. Best runs used 0.001–0.004. |
| ATTN_WEIGHT_DECAY | 1 | 0 | 0 | +0.0004 |  | low | No measurable effect: 1 changes, none beyond a rerun of the parent. Best runs used 0.0075–0.01. |
| BIGRAM_INIT_LAMBDA | 1 | 0 | 0 | +0.0004 |  | low | No measurable effect: 1 changes, none beyond a rerun of the parent. Best runs used 0.05. |
| CHECKPOINT_RESERVE_SECONDS | 1 | 0 | 0 | -0.0001 |  | low | No measurable effect: 1 changes, none beyond a rerun of the parent. Best runs used 1–3. |
| LOSS_ROW_CHUNK | 1 | 0 | 0 | +0.0001 |  | low | No measurable effect: 1 changes, none beyond a rerun of the parent. Best runs used 16384–32768. |
| LOSS_VOCAB_CHUNK | 1 | 0 | 0 | +0.0031 |  | low | No measurable effect: 1 changes, none beyond a rerun of the parent. Best runs used 0. |
| TOKENIZER_THREADS | 1 | 0 | 0 | +0.0000 |  | low | No measurable effect: 1 changes, none beyond a rerun of the parent. Best runs used 4. |
| USE_SMEAR | 1 | 0 | 0 | +0.0034 |  | low | No measurable effect: 1 changes, none beyond a rerun of the parent. Best runs used 0. |
| USE_VALUE_RESIDUAL | 1 | 0 | 0 | +0.0040 |  | low | No measurable effect: 1 changes, none beyond a rerun of the parent. Best runs used 0. |
| VO_INIT_STD_MULT | 1 | 0 | 0 | +0.0021 |  | low | No measurable effect: 1 changes, none beyond a rerun of the parent. Best runs used 0.51718. |
| BATCH_GROW_PROGRESS | 0 |  |  |  |  | low | Only changed together with other things (1 runs): no isolated evidence. |
| DEPTH | 0 |  |  |  |  | low | Only changed together with other things (6 runs): no isolated evidence. |
| DEVICE_BATCH_SIZE | 0 |  |  |  |  | low | Only changed together with other things (4 runs): no isolated evidence. |
| EARLY_TOTAL_BATCH_SIZE | 0 |  |  |  |  | low | Only changed together with other things (3 runs): no isolated evidence. |
| FULL_TOTAL_BATCH_SIZE | 0 |  |  |  |  | low | Only changed together with other things (2 runs): no isolated evidence. |
| HEAD_DIM | 0 |  |  |  |  | low | Only changed together with other things (1 runs): no isolated evidence. |
| INIT_CFC_MULT | 0 |  |  |  |  | low | Only changed together with other things (39 runs): no isolated evidence. |
| INIT_HEAD_STD | 0 |  |  |  |  | low | Only changed together with other things (6 runs): no isolated evidence. |
| INIT_WTE_STD | 0 |  |  |  |  | low | Only changed together with other things (41 runs): no isolated evidence. |
| INIT_X0_LAMBDA | 0 |  |  |  |  | low | Only changed together with other things (37 runs): no isolated evidence. |
| LONG_DEVICE_BATCH_SIZE | 0 |  |  |  |  | low | Only changed together with other things (6 runs): no isolated evidence. |
| LONG_SEQ_LEN | 0 |  |  |  |  | low | Only changed together with other things (2 runs): no isolated evidence. |
| OPT_OWNERS_4_0 | 0 |  |  |  |  | low | Only changed together with other things (2 runs): no isolated evidence. |
| OPT_OWNERS_4_1 | 0 |  |  |  |  | low | Only changed together with other things (3 runs): no isolated evidence. |
| OPT_OWNERS_4_2 | 0 |  |  |  |  | low | Only changed together with other things (2 runs): no isolated evidence. |
| OPT_OWNERS_4_3 | 0 |  |  |  |  | low | Only changed together with other things (2 runs): no isolated evidence. |
| OPT_OWNERS_4_5 | 0 |  |  |  |  | low | Only changed together with other things (2 runs): no isolated evidence. |
| OPT_OWNERS_4_6 | 0 |  |  |  |  | low | Only changed together with other things (3 runs): no isolated evidence. |
| OPT_OWNERS_4_7 | 0 |  |  |  |  | low | Only changed together with other things (3 runs): no isolated evidence. |
| OPT_OWNERS_4_8 | 0 |  |  |  |  | low | Only changed together with other things (3 runs): no isolated evidence. |
| OPT_OWNERS_4_9 | 0 |  |  |  |  | low | Only changed together with other things (3 runs): no isolated evidence. |
| QK_INIT_MULT | 0 |  |  |  |  | low | Only changed together with other things (29 runs): no isolated evidence. |
| ROPE_BASE | 0 |  |  |  |  | low | Only changed together with other things (4 runs): no isolated evidence. |
| SEQ_LEN | 0 |  |  |  |  | low | Only changed together with other things (1 runs): no isolated evidence. |
| SHORT_DEVICE_BATCH_SIZE | 0 |  |  |  |  | low | Only changed together with other things (4 runs): no isolated evidence. |
| TOTAL_BATCH_SIZE | 0 |  |  |  |  | low | Only changed together with other things (2 runs): no isolated evidence. |
| WARMUP_STEPS | 0 |  |  |  |  | low | Only changed together with other things (4 runs): no isolated evidence. |

## Code areas

| Area | Isolated | Helped | Hurt | Median | Confidence | Finding |
|---|---|---|---|---|---|---|
| 05_architecture | 11 | 2 | 5 | +0.0031 | low | Changes here mostly hurt: 2 helped, 5 hurt, 4 neutral of 11 (median +0.0031, best -0.0013). |
| 03_nki_kernels | 7 | 0 | 0 | +0.0000 | low | Changes here made no measurable difference: 0 helped, 0 hurt, 7 neutral of 7 (median +0.0000, best +0.0000). |
| 01_imports_config | 3 | 0 | 0 | -0.0000 | low | Changes here made no measurable difference: 0 helped, 0 hurt, 3 neutral of 3 (median -0.0000, best -0.0001). |
| 06_optimizer | 3 | 0 | 0 | +0.0002 | low | Changes here made no measurable difference: 0 helped, 0 hurt, 3 neutral of 3 (median +0.0002, best +0.0000). |
| 08_data_sampler | 3 | 1 | 1 | -0.0001 | low | Changes here were mixed: 1 helped, 1 hurt, 1 neutral of 3 (median -0.0001, best -0.0038). |
| 11_train_loop | 3 | 0 | 0 | -0.0000 | low | Changes here made no measurable difference: 0 helped, 0 hurt, 3 neutral of 3 (median -0.0000, best -0.0002). |
| 04_loss_head | 2 | 0 | 0 | -0.0002 | low | Changes here made no measurable difference: 0 helped, 0 hurt, 2 neutral of 2 (median -0.0002, best -0.0003). |
| 09_schedule | 1 | 0 | 0 | +0.0000 | low | Changes here made no measurable difference: 0 helped, 0 hurt, 1 neutral of 1 (median +0.0000, best +0.0000). |
| 07_checkpoint_eval | 0 |  |  |  | low | Only changed together with other things (5 runs): no isolated evidence. |
