<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# One-shot tests: one line per clean test

Each test: a new workspace (only the baseline r001 and the knowledge that ships with af), a fresh headless
Claude Code or Codex session, the prompt in one-shot-goal.md, up to two 3-minute checks and one 30-minute run.

| When (UTC) | Node | Workspace | Agent | af (knowledge + prompt) | Baseline | Full run | Runs |
|---|---|---|---|---|---|---|---|
| 2026-10-04 06:34 | aws-trn2 | af-full | claude | first knowledge: no recipe, table shown cut at 25 rows | 1.2632 | 1.1574 | 2 runs |
| 2026-10-04 07:11 | dgx-gb10 | af-full-dgx | claude | same | 1.3137 | 1.1843 | 2 runs |
| 2026-10-04 07:50 | dgx-gb10 | af-oneshot-dgx | claude | af 286f55e+ (recipe and path, no code) | 1.3137 | 1.1212 | 4 runs (agent stopped by a run-limit bug as its full run began; run completed and collected) |
| 2026-10-04 07:41 | aws-trn2 | af-oneshot-trn2 | claude | af 286f55e+ (recipe and path, no code) | 1.2632 | 1.0916 | 4 runs (1 OOM check; watchdog removed mid-session after a run-limit bug) |
| 2026-10-04 10:16 | dgx-gb10 | af-oneshot-dgx-v3 | claude | af 9bc1508 | 1.3137 | 1.0905 | 3 runs |
| 2026-10-04 10:39 | aws-trn2 | af-oneshot-trn2-v3 | claude | af 9bc1508 | 1.2632 | 0.9526 | 3 runs |
| 2026-10-04 11:20 | dgx-gb10 | af-oneshot-dgx-v4 | claude | af 7ac6fca | 1.3137 | 1.0910 | 2 runs |
| 2026-10-04 18:29 | aws-trn2 | af-xfer-tinystories | claude | af prior to handoff, H2 TinyStories | - | - | 0 agent runs; baseline upload failed (rsync exit 255), driver crashed formatting None |
| 2026-10-04 18:29 | aws-trn2 | af-control-tinystories | claude | queued H2 control, copied failed baseline | - | - | 0 agent runs; inherited failed baseline; never trained, driver crashed formatting None |
| 2026-10-04 19:01 | dgx-gb10 | af-control-dgx | claude (collected by codex) | af ab89580, CONTROL no knowledge, ClimbMix | 1.3137 | 1.1900 | 3 agent runs (2 checks + 1 full); full run completed; Claude terminated at user request, session summary incomplete; no seed reruns |
| 2026-10-04 19:08 | aws-trn2 | af-control-trn2-v2 | codex | af ba59d50, CONTROL, no knowledge, aws-baseline | 1.2632 | - | 0 runs; agent exit 2; no scored full run |
| 2026-10-04 19:21 | dgx-gb10 | af-nanogpt-gpu-v2 | none (GPU reference) | af d7c65c8, nanoGPT migration | - | - | 1 run; failed; as-written reference, no seed reruns |
| 2026-10-04 19:35 | dgx-gb10 | af-nanogpt-gpu-v3 | none (GPU reference) | af 287863f, nanoGPT migration | - | - | 1 failed check; no full reference; fresh retry required |
| 2026-10-04 19:46 | aws-trn2 | af-control-trn2-v3 | codex | af c26e639, CONTROL, no knowledge, aws-baseline | 1.2632 | 1.1991 | 3 runs; agent exit 0; one full run, no seed reruns |
| 2026-10-04 20:22 | dgx-gb10 | af-nanogpt-gpu-v4 | none (GPU reference) | af 40b2aec, nanoGPT migration | 1.4652 | - | 2 runs; done; nanoGPT, batch ownership corrected and dummy target dtype fixed; no seed reruns |
| 2026-10-04 20:59 | dgx-gb10 | af-codex-dgx-v1 | codex | af 32fa691, knowledge, aws-baseline | 1.3137 | 1.0897 | 2 runs; agent exit 0; one full run, no seed reruns |
| 2026-10-04 21:16 | aws-trn2 | af-xfer-tinystories-v2 | codex | af 6d84b9c, knowledge, docs-tinystories-full | 0.6164 | 0.4360 | 3 runs; agent exit 0; one full run, no seed reruns |
| 2026-10-04 21:39 | dgx-gb10 | af-control-dgx-v2 | codex | af 972075f, CONTROL, no knowledge, aws-baseline | 1.3137 | 1.3068 | 2 runs; agent exit 0; one full run, no seed reruns |
| 2026-10-04 22:02 | aws-trn2 | af-control-tinystories-v2 | codex | af 160679a, CONTROL, no knowledge, docs-tinystories-full | 0.6164 | 0.5631 | 3 runs; agent exit 0; one full run, no seed reruns |
| 2026-10-04 22:22 | dgx-gb10 | af-codex-dgx-v2 | codex | af 4b5f45d, knowledge, aws-baseline | 1.3137 | 1.0905 | 2 runs; agent exit 0; one full run, no seed reruns |
| 2026-10-04 22:55 | dgx-gb10 | af-seed-dgx-knowledge-43-v1 | codex | af 7b33fa7, initialization-seed rerun of af-codex-dgx-v2/r003, SEED=43, aws-baseline | 1.3137 | 1.0896 | 1 runs; agent exit 0; source verified: only initialization SEED changed |
| 2026-10-04 23:04 | aws-trn2 | af-nanogpt-port-v2 | codex | af 852bc09, nanoGPT migration | 1.4652 | 0.9439 | 3 runs; agent exit 0; one full run, no seed reruns |
