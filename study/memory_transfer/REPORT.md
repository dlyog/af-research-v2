<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# Generalized-memory pilot results

One fresh search per condition is a development pilot. Historical reference-reuse
scores are excluded. Compare memory/control within the same dataset and hardware.

| Node | Condition | Status | Recorded full BPB | Common evaluation BPB | Attempts | Remote wall, known | Agent tokens, input/cache/output |
|---|---|---|---:|---:|---:|---:|---|
| dgx | control | finished | 1.319247 | 1.319246 | 2 | 2065.0s | 4998933/4896640/6503 |
| dgx | memory | finished | 1.250435 | 1.250434 | 3 | 2314.0s | 5117179/5045248/9414 |
| trn2 | control | finished | 1.190748 | 1.190748 | 3 | 2286.0s | 3439762/3349248/8554 |
| trn2 | memory | finished | 1.082623 | 1.082623 | 3 | 2297.0s | 8807818/8708480/11374 |

Costs include all recorded attempts, including checks and failures. Known remote wall
totals are incomplete when evidence.csv reports missing durations. Input tokens include
the separately reported cached-input category; do not add those two categories together.
Usage is final session usage, not token cost at a threshold. Baseline measurement and
historical memory-construction cost are separate and not amortized by this pilot.

Common evaluation uses identical batch/context/token settings, declared before any
full pilot score was available (EVALUATION-AMENDMENT.md). It retains actual tokens,
bytes and nats. standard-thresholds.csv uses the re-scored original baseline, requires
matching source identity and token/byte totals, and records supplemental evaluation
cost separately. The baseline evaluation is shared; do not double-count it across arms.

Thresholds use full-run scores only: see thresholds.csv for 5%, 10% and 15% targets.
Short-check BPB is not compared with the full baseline. Unreached targets remain recorded.
Runs with a reported charged overrun are excluded from threshold hits; missing charge
verification remains explicitly unknown. Scores themselves are retained in the ledger.
Original pilot baseline timing is in baseline-measurements.json. A step cap can end a
baseline early; a baseline-relative threshold is not a time-matched causal contrast.
provenance.json retains attempt metrics, budgets, hashes, protocol and audit flags.

Local reference reads were OS-denied. Remote isolation is procedural; asset and command
screening do not prove an airtight boundary or semantic evaluator correctness. Review
audit flags before making claims. SOURCE-REVIEW.md records the controller source/tool
review and deviations. Exact backend model identity is unverified.

E2/E4 and independent-search replications remain required if absent from this snapshot.
This report does not establish SQL superiority or a statistically significant memory effect.

Audit flags, af-memory-dgx-control-v1: 36 log reads: foreground-wait instructions not followed consistently.

Audit flags, af-memory-dgx-v1: 17 log reads: foreground-wait instructions not followed consistently.

Audit flags, af-memory-trn2-control-v1: 31 log reads: foreground-wait instructions not followed consistently.

Audit flags, af-memory-trn2-v1: 32 log reads: foreground-wait instructions not followed consistently.
