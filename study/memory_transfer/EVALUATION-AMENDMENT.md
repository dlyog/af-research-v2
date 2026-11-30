<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# Common checkpoint evaluation, declared before full pilot scores

Declared October 5, 2026, 00:29 UTC, while the first two pilot full runs were
still active and neither had reported its full score. Knowledge and agent prompts
remain frozen. This adds a common measurement phase; it does not change searches.

Observed issue: baseline code couples evaluation batch size to a training setting.
The Trainium memory agent introduced a separate evaluation batch of one while
the DGX control used its smaller training microbatch for evaluation. The trusted
evaluator stops after a batch reaches its token limit; different batch sizes can
therefore evaluate different numbers of tokens. Preserve originally reported
scores and do not claim they used exactly identical evaluation inputs.

After training, re-score each original baseline checkpoint and both full candidate
checkpoints with the existing, unchanged trusted prepare.py eval-public entrypoint:
batch size 1, sequence length 1024, 2,097,152 requested validation tokens, public_val,
20-minute evaluator timeout, four native Neuron ranks or one CUDA rank. No training
is performed. Verify recorded source and trusted evaluator hashes before loading;
retain checkpoint hashes, actual evaluation tokens/bytes/nats and evaluation time.
Within each hardware pair, actual token and byte totals must agree before claiming
a common-input comparison. Tokens/bytes alone do not certify input content; trusted
data/tokenizer provenance and deterministic loader behavior are also required.

Report original full scores and these common scores separately. Standardized
relative thresholds use the corresponding re-scored original baseline and the
already declared 5%, 10%, 15% improvements. Count all search attempts and their
costs to each candidate. Report supplemental evaluation costs separately; they
are additional measurement cost, not free compute or another optimization attempt.
Retain unsuccessful/unknown re-evaluations and do not silently substitute a
different context length, token budget or evaluator when a candidate fails.

Only evaluate when that node is free. This phase is controller measurement,
outside the fresh agent's information boundary; the agent does not receive other
workspaces or supplementary outcomes. Do not modify the original source repositories
or historical training records. New evidence and local logs stay in this repo.

This remains a development pilot, with one search per condition, procedural
remote isolation and unverified backend model identity. Common evaluation does
not remedy those limitations or establish statistical significance.
