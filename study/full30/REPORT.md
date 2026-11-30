<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# Historical reference-reuse and migration report

These results follow the earlier reference-assisted protocol. They do **not**
establish Tarun’s clarified generalized-memory hypothesis. The new matched pilot
is in ../memory_transfer/REPORT.md and its protocol is ../memory_transfer/PROTOCOL.md.
Manual validation commands are in
[`README.md`](../memory_transfer/README.md).

## Protocol and evidence

Each actual test uses a new workspace, the original baseline record if a valid
matching baseline is available, and a fresh agent session. The agent may attempt
two short checks and one full run. New Codex sessions have a launch-time maximum
of three attempts and one run with `TIME_BUDGET >= 1800`; failed launches consume
an attempt. The earlier recipe-text tests exceeded this protocol because of a
driver bug, which remains visible in the ledger.

Freshness applies to the workspace and agent session. The existing execution
hosts, prepared data, services and compiler caches are reused; caches were not
cleared or systematically measured. These are not cold-host benchmarks. The
starter/reference scripts use the trusted evaluator's timing constants: five
startup steps, with a 900-second exclusion cap. Charged times are the scripts'
reported estimates; af separately records remote process wall time. Reported
token counts include script-accounted startup steps. The configured training
budget is not an independent hard runtime deadline.

All scores are validation bits per byte, lower is better. "Full" means the script
was configured with a 1,800-second training budget; it does not imply exactly
1,800 seconds of training or exactly 1,800 seconds elapsed. Compilation and
evaluation add wall time. In particular, the original Trainium baseline stopped
at its 1,000-step cap after 1,475.3 training seconds, using 65.5 million tokens.

Each initial fresh-agent condition has one scored full run. Held-source
different-initialization reruns are reported separately in `seed-summary.csv`;
The first verified rerun has completed on DGX: seeds 42 and 43 of the
corrected reference, with the control still at one execution. Two different knowledge versions on DGX are different conditions, not
replications of one condition. Carried-forward reference code, agent adaptation,
and independent discovery must remain distinct.

Profiles request 2,097,152 evaluation tokens using the same trusted byte-masked
scorer. It stops after a batch reaches the token threshold, so actual counts can
depend on evaluation batch size. These scripts print the scalar score without
preserving loss/byte aggregate totals in the captured metrics. They support
nominal-protocol comparisons, not a certificate of identical evaluation inputs.

The original ClimbMix model has **59.6M parameters**. Knowledge v3 uses a supplied
**276.9M-parameter** reference implementation. Changes in architecture, optimizer,
throughput and training tokens accompany the scores. These experiments assess
the complete knowledge-assisted workflow; they do not isolate SQL memory from
reference code, model capacity, compilation, or human prompt changes.

## Results by hypothesis

### H1: same task and hardware, Trainium ClimbMix

| Condition | Agent | Full-run bpb | Evidence |
|---|---|---:|---|
| Original baseline | Original script | 1.263187 | One run; 1,000-step cap |
| v1, statistics without recipe | Claude | 1.157448 | One fresh session |
| v2, recipe text without code | Claude | 1.091603 | One session; includes failed OOM check and protocol deviation |
| v3, recipe values/code/reference | Claude | 0.952625 | Supplied reference carried forward; one run |
| No-knowledge control | Codex | 1.199107 | One failed transfer, one scored short check, one full run; no seed reruns |

The v3 improvement over the original baseline is 0.310562 bpb (24.59%). It trained
4,480 steps and 587.2M tokens in 1,796.9 training seconds. The earlier campaign's
reported 0.9529 is historical context, not a matched independent control; 0.952625
is not evidence that this session discovered a better algorithm. Knowledge v3 is lower than the Codex control by 0.246482 bpb (20.56%).
A Claude knowledge result compared with a Codex control also contains an agent
confound; a fresh comparable Codex knowledge session remains useful.

### H2: TinyStories transfer on Trainium

| Condition | Full-run bpb | Evidence |
|---|---:|---|
| Original TinyStories baseline | 0.616353 | Fresh retry completed on AWS; one full-budget run |
| Knowledge-assisted TinyStories | 0.436024 | Fresh Codex session; supplied reference with startup predictor corrected |
| No-knowledge TinyStories control | 0.563052 | Fresh Codex session; two checks plus one full run; 1,000-step cap |

The original upload exited 255 after a dropped SSH connection, and the old driver
then crashed formatting a missing baseline score. Codex preserves partial
transfers, uploads the prepared data before the new test, and uses a fresh retry
workspace. The inherited failed baseline in the queued control is not a second
independent training failure. The first Codex knowledge check completed only five
startup steps and zero charged training seconds at 3.167238 bpb: compilation
durations polluted its steady-step predictor. The second check corrected that
estimate while retaining the trusted budget accounting and completed at
0.545575 bpb. These short-check scores are not the full-run comparison.

The full knowledge result is lower than baseline by 0.180329 bpb (29.26%). It
completed 4,493 steps and 588.9M tokens, reporting 1,796.9 training seconds,
1,797.4 charged seconds and 2,299 remote wall seconds. The source retains every
literal reference setting and changes only the main loop's steady-step predictor
to exclude startup samples. Data, tokenizer and trusted evaluator hashes match.
The baseline used 59.6M parameters and 65.5M tokens over 1,474.1 training seconds,
whereas the reference uses 276.9M parameters and more training tokens. This is a
positive transfer observation for the complete workflow, with no causal SQL
attribution. The matched Codex control completed at 0.563052 with 59.6M parameters,
1,000 steps / 65.5M tokens, 1,497.0 training seconds and 1,497.2 charged
seconds. Its device-tensor cosine schedule avoids scalar learning-rate
recompilation. Knowledge is lower by 0.127028 bpb (22.56%) than this
control. Both used fresh Codex sessions; capacity, optimizer, token counts
and the control's step cap remain confounds. No different-seed replications
have completed.

### H3: transfer to the DGX GB10

| Condition | Agent | Full-run bpb | Evidence |
|---|---|---:|---|
| Original baseline | Original script | 1.313652 | One run, 527 steps, 34.5M tokens |
| v1, initial statistics | Claude | 1.184256 | One fresh session |
| v2, recipe text | Claude | 1.121165 | One session; driver run-limit deviation |
| v3, reference adaptation | Claude | 1.090481 | Supplied knowledge carried forward/adapted; one run |
| v4, CUDA table/reference | Claude | 1.091047 | Different knowledge condition; one run |
| No-knowledge control | Claude | 1.189985 | Two checks plus one full run; collected by Codex |
| CUDA table/reference | Codex | 1.089744 | Fresh session; byte-identical scored script to Claude v4; same initialization seed |
| No-knowledge control | Codex | 1.306824 | One check plus one full run; original 59.6M architecture with throughput changes |
| Corrected shipped CUDA reference | Codex | 1.090510 | Fresh r8 session; byte-identical to current shipped reference; seed 42 |

The v3 improvement over baseline is 0.223171 bpb (16.99%). Compared with the
Claude control, v3 is lower by 0.099504 bpb (8.36%). This is a descriptive
comparison with matching recorded model (`claude-opus-5-5`), not a statistical conclusion.
The 0.000566 difference between v3 and v4 is not an established improvement or
regression without seed noise measurements.

Historical v3 reported 1,805.3 charged seconds, a **5.3-second overrun**. v4 used
a longer checkpoint reserve and reported 1,798.6 charged seconds. Preserve v3's
score as observed, with that qualification; v4 is the existing reference result
within the reported charged-time budget. The new Codex condition reads the
`cuda-gb10` table, built from earlier GB10 tests by
[`build_cuda_gb10.py`](../knowledge/build_cuda_gb10.py). It tests reuse of supplied
GPU-specific knowledge; it is not a blind transfer of Neuron-only knowledge to
a previously unseen chip.

The Codex result used recorded source `849a4e7a4e2cce59`, the same as Claude v4,
with SEED 42. It completed 1,312 steps / 86.0M tokens, with 1,788.9 reported
training seconds and 1,797.3 charged seconds. It is another execution of supplied
code, not a new adaptation or a different-initialization seed replication.
Time-budgeted runs can complete different step counts even with identical source.

A fresh session of the corrected shipped CUDA reference completed at 1.090510,
with captured source `8b5c41eebe777f66` matching the shipped file byte for byte.
It completed 1,309 steps / 85.8M tokens, reporting 1,788.8 training seconds
and 1,798.6 charged seconds (1,852 remote wall seconds). It retained 276.9M
parameters. This is a different reference version from the earlier 1.089744 source. Its
gap from the matched Codex control is 0.216314 bpb (16.55%). The first held-source
initialization rerun scored 1.089602 at SEED 43, with exact source verification
against the seed-42 anchor. Their mean is 1.090056 and sample standard deviation
0.000642 (n=2). Other explicit RNG constants remain fixed. The control remains
n=1; this small descriptive sample does not establish significance.

The matched Codex control completed 707 steps / 46.3M tokens with 59.6M
parameters, reporting 1,792.7 training seconds and 1,794.9 charged seconds. It
increased throughput over the original 527-step baseline, but its score improved
by only 0.006828 bpb (0.52%). The supplied-reference Codex condition is lower
than that control by 0.217080 bpb (16.61%). This same-client observation still
combines model capacity, optimizer, data loading, tokens and supplied code;
it does not isolate SQL. Each first-agent condition has one full scored run.

The control trained 1,053 steps and 69.0M tokens with the 59.6M-parameter model;
v3 trained 1,312 steps and 86.0M tokens with 276.9M parameters. The user requested
Claude termination while its detached full run was finishing. Codex collected
the complete scored run; the Claude session summary remains interrupted.

### H4: nanoGPT CUDA-to-Neuron migration on TinyStories

| Condition | Full-run bpb | Evidence |
|---|---:|---|
| nanoGPT as-written DGX reference | Failed | First backward: reused target buffer changed before gradient calculation |
| nanoGPT DGX reference, corrected adapters | 1.465221 | Fresh retry; batch clones and dummy-target dtype fix; model and loop unchanged |
| Codex Neuron port | 0.943926 | Full r003 completed; native four-worker runtime observed; parity skipped |
| Optional no-knowledge port | Not run | Lower priority if the core campaign fits the time window |

The fresh Codex port's first 180-second check scored 2.639682 after 65
optimizer steps / 31.9M tokens. This is not the full-run comparison. Its second
check passed at 2.424914 with float32 master parameters and bfloat16 compute.
The sole full-budget run completed at **0.943926**, with 648 steps / 318.5M tokens,
1,800.4 reported training seconds and 1,928 remote wall seconds. Its score and
training duration are recorded observations; the small reported training overrun
remains visible. At collection time, model.py and prepare.py hashes and all
literal training settings match the corrected GPU reference; stored source hashes
passed audit. This practical execution result is not generalized-memory E4. A read-only live observation at
22:53 UTC found four training workers with `libnrt.so.2.34.10.0` loaded and
`/dev/neuron0` open; see [`neuron-port-runtime.json`](neuron-port-runtime.json).
This supports native accelerator use, without signed execution attestation.

The corrected reference retains nanoGPT's original training defaults adapted to the af
profile. Its long warmup and cosine horizon may be unsuitable for a short budget;
that limitation is part of the as-written reference. The dataset uses the af
8,192-token vocabulary, so the original "GPT-2 124M" architecture label must not
be mistaken for an audited parameter count on this vocabulary. The failed launch reports 91.25M non-position parameters; the optimizer counts
92,031,744 total parameters including positions. The headless migration prompt skips
parity and budgets two checks plus one full run; this is a practical portability
test, not a numerical-equivalence certificate. The corrected reference completed
235 optimizer steps, 115.5M tokens and 1,804.5 training seconds (1,924 wall
seconds). Its 2,000-step warmup was still incomplete. Its score is worse than
the TinyStories starter baseline; this reference has not been tuned for the
30-minute budget.

## Earlier negative evidence

The earlier short-run A/B transfer study used weaker knowledge and restrictive
feedback, eight runs per session and two sessions per condition. Plain
autoresearch beat the knowledge-plus-feedback condition on all three datasets:

| Dataset | A1, plain | A2, plain | B1, old knowledge + feedback | B2, old knowledge + feedback |
|---|---:|---:|---:|---:|
| TinyStories | 0.6123 | 0.6872 | 0.7686 | 0.7074 |
| WikiText | 1.2814 | 1.2980 | 1.5345 | 1.6800 |
| Python code | 1.3050 | 1.1095 | 1.3230 | 1.5055 |

These session minima are copied from
[`study/transfer/results.md`](../transfer/results.md). Its different knowledge,
feedback, and short-run protocol prevent combining its scores with the full-run
campaign. It is negative evidence that motivated the stronger recipe/reference
representation, and must not be omitted from the paper.

## Failures and implementation changes

- TinyStories baseline upload failed before training. The queued control copied
  that failure. Both tests remain in the ledger.
- The first fresh Codex control (`af-control-trn2-v2`) exited before training
  because `--approve-for-me` and `--sandbox` are incompatible. The invocation was
  corrected, tested with the installed CLI, and retried in a new workspace.
- In `af-control-trn2-v3`, the first check launch failed in rsync before training.
  The second check succeeded at 1.872929 bpb. That short score is not comparable
  to the full baseline. The agent observed slower steps with continuously varying
  scalar learning rates and quantized the cooldown for its single full run,
  which completed at 1.199107 bpb.
- The as-written GPU reference failed because `make_dataloader` reuses its tensors
  and nanoGPT prefetches the next batch before backward. The corrected adapter
  clones both inputs and targets, preserving the model and loop in a new workspace.
  That check then exposed an int32 dummy-target error in the all-logits adapter;
  only the discarded internal loss targets are cast to long. Trusted `prepare.py`,
  actual validation targets, logits, token IDs, masking and scoring remain unchanged.
- Earlier v2 runs had driver-limit bugs; the ledger preserves them. New budgets
  are checked before `af` launches an extra run.
- Both drivers support fresh Codex sessions, verify the installed package against
  the repository, and reject reused workspaces. Results use the recorded time
  budget rather than guessing from the word "check" in the reason.
- The observed startup-predictor correction is now in both shipped reference
  implementations and their builders. Compilation outliers from the first five
  steps no longer predict steady-step time after the startup-clock reset. A
  regression executes the actual predictor AST for both references with cold
  compilation durations; all literal model/optimizer settings remain unchanged.
  The updated Neuron reference is executable-AST-equivalent to the scored
  TinyStories source. Historical scores continue to reference their original
  stored scripts. Fresh post-change tests use a newly installed environment.

## Artifacts and reproduction

[`iterations.md`](iterations.md) records every test, including failures. Its
historical timestamps are retained as originally entered; audit run times using
the UTC timestamps in the database-derived [`evidence.csv`](evidence.csv).
The snapshot contains source hashes, node/profile, run identity, agent, budget,
wall seconds, and evidence level. A copied baseline is not a new replication.
Where available it also preserves reported charged/startup seconds and computes
positive charged-time overruns. Scores are captured scalar outputs, not an
independent recomputation of logits or loss/byte aggregates.

[`source-audit.csv`](source-audit.csv) contains full SHA-256 hashes of the exact
scripts stored with each run, plus collection-time local evaluator, tokenizer,
and model hashes. `python3 study/full30/audit_sources.py` verifies stored script
hashes and compares evaluator/tokenizer assets with their trusted definitions.
These local observations do not attest remote execution or prove the runtime
evaluation inputs; recorded logs and source calls still require review.

[`captured-sources.csv`](captured-sources.csv) stores exact deduplicated training
scripts and collection-time model/evaluator/license companions as data,
keyed by full SHA-256. `archive_sources.read_archive(path)`
verifies and returns their original text without executing training. The CSV
container's Apache license preserves each payload's original attribution and
licensing. This makes adapted control/port code recoverable from the Git backup
without committing databases, datasets, model weights or session logs.

![Knowledge versions on ClimbMix](rounds.svg)

![Knowledge and controls, with missing results explicit](controls.svg)

![Dataset transfer and script migration](transfer-migration.svg)

Rebuild charts from the committed evidence without contacting any node:

```sh
python3 -m venv /tmp/af-report-env
/tmp/af-report-env/bin/pip install matplotlib==3.11.2
MPLCONFIGDIR=/tmp/af-report-mpl /tmp/af-report-env/bin/python study/full30/build_report.py
```

On the controller, add `--refresh` to take a new read-only snapshot of the study
databases before rendering. Missing cells are explicitly labeled and are never
plotted as successful zero scores. No raw documents, credentials, databases,
training logs, or models are committed.

[`summarize_seeds.py`](summarize_seeds.py) generates held-source initialization
statistics in `seed-summary.csv`, only after source verification. Empty groups
mean no verified different-initialization reruns have completed.
[`export_paper_evidence.py`](export_paper_evidence.py) creates a new versioned
paper evidence bundle and scoped claim additions without replacing frozen
history or publishing anything.

## Remaining work before readiness

H2 baseline, knowledge and control, and the nanoGPT GPU reference have been
collected. Collect the active fresh Neuron port and corrected CUDA reference. If time remains, prioritize comparable Codex knowledge runs
and meaningful seed reruns before claiming reproducibility. Update this report,
the evidence snapshot, charts and handoff after each collected result. Stop new
launches by 6:53 PM PDT, finish campaign training, verify node availability, and
leave the manual validation commands current. No unconditional readiness claim
has been made at this working-report stage.
