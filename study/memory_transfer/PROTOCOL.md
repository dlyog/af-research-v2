<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# Generalized experimental memory: development pilot v1

This supersedes the reference-reuse protocol for Tarun's clarified research question.
Old full30 results remain reference-reuse evidence and are not pooled here.

The treatment is a frozen table of conditional historical observations, without
executable code, component code, winning parameter values or a complete recipe.
The control has no imported historical lessons. Both agents start with the same
original baseline, the same general instructions, tools and allowed changes.
Both may change architecture, optimizer, schedule and the training loader. Data,
tokenizer, preparation and trusted evaluation are fixed. Only the original
baseline row, source, settings and metrics are imported from previous workspaces.

The source is the frozen original Trainium campaign, ending October 1, with its
SHA-256 embedded in knowledge-v1.json. Extraction reads it without mutation.
Numeric observations require one differing setting, no recorded structural change,
the same historical family, training times within 18 seconds (both at least 1500),
and three comparisons per setting/family. Additional sampler and capacity lessons
are curated from the success archive with source run IDs and measured outcomes.
Parent links are historical/inferred. Budget
variation, selective history and imperfect change labels remain confounds;
associations are not causal effects. Diagnostic lessons retain source IDs and
measurements and distinguish isolated timings from full-training evidence.

Freeze this knowledge and prompt before launching the pilot. Do not improve them
using a pilot outcome and then describe the revised version as the same treatment.
All previously inspected task combinations are development tasks. Future
confirmatory tests need reserved tasks and multiple independent agent searches.

Planned matrix:

| Cell | Dataset | Hardware | Immediate plan |
|---|---|---|---|
| E1 | ClimbMix | Trainium2 | One independent search per arm |
| E2 | TinyStories | Trainium2 | Subsequent complete matched pair if time permits |
| E3 | ClimbMix | DGX GB10 | One independent search per arm |
| E4 | TinyStories | DGX GB10 | Requires matched baseline and subsequent complete pair |

Predeclared order: Trainium memory then control; DGX control then memory.
This balances condition order across nodes, but cannot remove compiler-cache and
time-trend effects with one pair. Do not run concurrent training on the same node.
Use fresh agent threads and fresh local/remote workspace names for every search.
Retries require fresh names. Do not combine historical controls with this pilot.

Each search permits at most two 180-second checks then one 1800-second full run,
three attempts total including failed launches. Baselines are previously measured
and their setup cost must be reported separately. Thresholds are 5%, 10%, and 15%
lower BPB than the original baseline on the same dataset and hardware. Evaluate
threshold attainment using full runs only: short-run BPB is not comparable.
If a threshold is not reached, retain a censored/unsuccessful outcome. Record all
attempts, failed attempts, remote wall time, training/startup/evaluation metrics,
agent wall time and input/cached/output usage when actually reported. Missing
usage is unknown. This limited pilot estimates outcome at a small shared search
budget; one full run cannot establish a general time-to-threshold search curve.

The OS barrier denies local historical repositories, known other af workspaces, packaged
knowledge and prior agent sessions. Test denial of the packaged reference plus
permitted access to the current database before starting. The same barrier applies
to both arms. Remote files are restricted by protocol and require tool/source audit;
they are not OS-isolated. Network is available for authorized af transport; the
protocol prohibits web retrieval. This is not an airtight security boundary.

Before the first full scores were available, the controller declared common
checkpoint re-evaluation in EVALUATION-AMENDMENT.md to address batch-dependent
validation rounding. Preserve recorded scores and report common scores separately.
Additional evaluation work is counted separately; it does not change agent searches.

Both arms use the same Codex CLI and options with user configuration ignored.
Record its version. Exact backend model identity is unknown unless emitted by the
client; do not infer it from agent text. SQL superiority is not tested: that would
require another arm supplying identical lessons through a different interface.

Original campaign launch cutoff remains 2026-10-05 01:53 UTC; finish collecting
by 02:53 UTC. Only launch a complete next pair when both searches can finish.
No remote Git pushes while the user's GitHub preference is unresolved. Preserve
the user's deletion of .github. Local source checkpoints follow passing tests.

Local barrier versions: the initial E1/E3 pilots used version 1, a snapshot of
known denied paths at launch. All four paired workspaces already existed before
launch. An unscored TinyStories/GB10 baseline workspace was prepared later; v1
does not automatically deny that future sibling. Audit actual access attempts.
Future/manual searches use version 2, with a repo-wide deny and exceptions only
for their own workspace and active environment, tested against future siblings.
This infrastructure improvement does not change the frozen lesson table/prompt
or retroactively strengthen the running pilots' boundary.
