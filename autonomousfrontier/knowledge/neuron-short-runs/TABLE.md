# Table of Knowledge: short runs of a small model on new data, Trainium2

90 runs on neuron (trn2), 2026-10-04 to 2026-10-04; metric `public_val_bpb` (lower is better). Effects are signed so that negative is better.

**Workload:** The aws-baseline model (AWS Neuron starter-kit train.py: depth 10, width 640, batch 1 per device with gradient accumulation, eager mode) trained for 180 seconds per run on one trn2.3xlarge (Trainium2, LNC=2), on three new datasets: TinyStories, WikiText-103 and Python code. 90 runs by 12 Claude Code sessions, October 2026. Lessons transfer best to short runs of small models.

- **evidence:** a change counts only when it was the single change against its parent run; changes made together with others are counted under 'bundled' as weak evidence
- **effect:** metric change against the parent run, signed so that negative is better
- **rerun_offset:** +0.0000: how much worse a plain rerun of a parent scores, because parents are mostly the best run so far and partly lucky (given; no seed-only reruns in this history)
- **helped:** beat its parent by more than 0.002 (conservative: the parent had the luck)
- **hurt:** worse than a plain rerun would be (effect above +0.0020); in between: no better than a rerun, counted as neutral
- **effect_per_doubling:** least-squares slope of the effect on log2(new/old), numeric settings, 3+ changes
- **confidence:** high: 4+ isolated changes, 75%+ agreeing; medium: 2+, 66%+; else low

## Lessons

- On short runs, throughput and model size dominate: raising the per-device batch (1 to 4 to 16, without gradient accumulation) and lowering depth (10 to 8 or 6) gave the largest gains on all three datasets (WikiText 1.77 to 1.28, code 2.02 to 1.11, TinyStories 0.81 to 0.61 BPB). Learning-rate tuning alone gained far less. *Evidence: the best agent sessions on each dataset.* [draft]
- On Neuron, a learning rate that changes every step as a Python float makes the step recompile: step time rose from about 1.2 s to 3.5-5 s once a warmdown began. Keep the learning rate (and any per-step scalar) in a device tensor, and watch step time in af log for recompiles. *Evidence: found independently in four agent sessions and in a 30-minute run.* [draft]
- TOTAL_BATCH_SIZE must stay divisible by DEVICE_BATCH_SIZE x sequence length x world size (4 processes on trn2.3xlarge at LNC=2); larger per-device batches change tensor shapes and recompile once. *Evidence: failed and fixed runs in the sessions.* [draft]
- With one 180-second run, identical reruns of the baseline differed by at most 0.003 BPB: gains below that are not distinguishable from noise. *Evidence: two identical reruns per dataset.* [draft]
- Agents follow human feedback faithfully: in sessions told to avoid shape changes, they never tried the batch and depth changes that gave the largest gains. Guidance should name what matters, not rule out untested directions. *Evidence: the sessions with restrictive feedback vs those without.* [draft]

## Settings

| Setting | Isolated | Helped | Hurt | Median | Per doubling | Confidence | Finding |
|---|---|---|---|---|---|---|---|
| TOTAL_BATCH_SIZE | 9 | 7 | 2 | -0.0608 | +0.0825 | high | Lowering it helped (7 helped, 2 hurt of 9; median -0.0608); best runs used 16384–65536. |
| DEPTH | 6 | 5 | 1 | -0.0410 | +0.0820 | high | Lowering it helped (5 helped, 1 hurt of 6; median -0.0410); best runs used 6–10. |
| DEVICE_BATCH_SIZE | 6 | 6 | 0 | -0.1025 | -0.1066 | high | Raising it helped (6 helped, 0 hurt of 6; median -0.1025); best runs used 1–16. |
| UNEMBEDDING_LR | 3 | 1 | 2 | +0.0248 | +0.0195 | medium | Raising it hurt (1 helped, 2 hurt of 3; median +0.0248); best runs used 0.006. |
| MATRIX_LR | 13 | 8 | 4 | -0.0028 | +0.0281 | low | Raising it helped (8 helped, 4 hurt of 13; median -0.0028); best runs used 0.025–0.06. |
| WARMDOWN_FRAC | 3 | 1 | 1 | -0.0008 | +0.0014 | low | Raising it was mixed (1 helped, 1 hurt of 3; median -0.0008); best runs used 0.5–0.7. |
| WARMDOWN_RATIO | 1 | 0 | 1 | +0.1017 |  | low | Lowering it hurt (0 helped, 1 hurt of 1; median +0.1017). |
| ASPECT_RATIO | 0 |  |  |  |  | low | Only changed together with other things (2 runs): no isolated evidence. |
| EXPECTED_STEPS | 0 |  |  |  |  | low | Only changed together with other things (1 runs): no isolated evidence. |
| FINAL_LR_FRAC | 0 |  |  |  |  | low | Only changed together with other things (20 runs): no isolated evidence. |
| NUM_STEPS | 0 |  |  |  |  | low | Only changed together with other things (2 runs): no isolated evidence. |
| SCHEDULE_STEPS | 0 |  |  |  |  | low | Only changed together with other things (3 runs): no isolated evidence. |
| WARMDOWN_LEVELS | 0 |  |  |  |  | low | Only changed together with other things (2 runs): no isolated evidence. |
| WARMUP_STEPS | 0 |  |  |  |  | low | Only changed together with other things (3 runs): no isolated evidence. |

## Code areas

| Area | Isolated | Helped | Hurt | Median | Confidence | Finding |
|---|---|---|---|---|---|---|
| MuonAdamW | 0 |  |  |  | low | Only changed together with other things (2 runs): no isolated evidence. |
| MuonAdamW.__init__ | 0 |  |  |  | low | Only changed together with other things (5 runs): no isolated evidence. |
| MuonAdamW._adamw_step | 0 |  |  |  | low | Only changed together with other things (13 runs): no isolated evidence. |
| MuonAdamW._device_scalars | 0 |  |  |  | low | Only changed together with other things (1 runs): no isolated evidence. |
| MuonAdamW._lr_tensor | 0 |  |  |  | low | Only changed together with other things (1 runs): no isolated evidence. |
| MuonAdamW._muon_step | 0 |  |  |  | low | Only changed together with other things (13 runs): no isolated evidence. |
| MuonAdamW.set_lr_multiplier | 0 |  |  |  | low | Only changed together with other things (4 runs): no isolated evidence. |
| MuonAdamW.step | 0 |  |  |  | low | Only changed together with other things (3 runs): no isolated evidence. |
| _scalar | 0 |  |  |  | low | Only changed together with other things (1 runs): no isolated evidence. |
| lr_multiplier | 0 |  |  |  | low | Only changed together with other things (25 runs): no isolated evidence. |
| main | 0 |  |  |  | low | Only changed together with other things (23 runs): no isolated evidence. |
