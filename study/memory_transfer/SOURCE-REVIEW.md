<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# Development pilot source review

Reviewed the recorded full-candidate diffs against the original baseline and
completed command events for the four ClimbMix searches on 2026-10-05 UTC.
This is a controller review of the available evidence, not an independent audit.

All four retained the original model architecture. Trainium memory implemented
a continuous training document stream that retains document tails, increased
microbatch size, tuned optimizer rates and used discrete schedule levels.
Trainium control changed total batch, optimizer rates, warmup and quantized
cooldown. DGX memory changed microbatch, compilation and time-based cooldown;
DGX control changed microbatch, total batch, compilation and cooldown. The
full-candidate source hashes are respectively `962b697a324280e3`,
`ca2af88e9022f43d`, `81277dea056a9ec0` and `7a159440327f2cce`.

The inspected diffs preserve checkpoint loading and the trusted public
evaluation call. Trainium memory explicitly sets evaluation batch to one;
the other candidates inherit their training microbatch during their original
evaluation. The separately declared common evaluation therefore remains
necessary before comparing their scores under matching aggregate counts.
The training stream change reads the training split, not the validation split.

The completed command events inspected so far contain baseline/profile reads,
generalized-table queries, local edits and framework run/monitoring commands.
No winning-reference retrieval, external download, ad hoc SSH transport or
explicit historical-source read was found. Many repeated log reads departed
from the foreground-wait instruction and inflated context usage; their usage
and monitoring time remain part of reported search costs. Trainium control
also made a temporary baseline copy at `/tmp/af-original-train.py`, outside
its workspace. This is a workspace-scope deviation; it was not a retrieval of
winning code. The controller verified that temporary copy's complete SHA-256
matched the original baseline and removed it after review. The controller made
no edits to other repositories. This cleanup occurred while its already-fixed
full candidate was training; a later agent diff command consequently found no
temporary copy. It did not alter the recorded training candidate, but is an
additional controller intervention retained in this pilot's limitations.

The original four agents used the version-one local read barrier. Later manual
tests use version two, which also denies future repository siblings. Do not
attribute that later protection to these pilots. Remote isolation was
procedural, and command review cannot prove that historical material was
inaccessible through every possible route. Fixed profile asset comparisons and
remote source/checkpoint verification are retained separately in the report.

These searches are development pilots, one search per condition and node,
with exact backend model identity unverified. A plausible code change or a
better score cannot establish which lesson caused an improvement. E2/E4,
independent replications and a matched alternative memory representation are
still needed for broader transfer and representation claims.

The historical Trainium original baseline hit its 1,000-step ceiling after
1,475.3 training seconds, although its requested budget was 1,800 seconds.
Both new Trainium conditions raised that ceiling and used nearly the full
budget. Baseline-relative target attainment can therefore include this extra
training time; interpret the matched memory/control contrast separately.
The original DGX baseline consumed 1,794.8 training seconds. Their complete
recorded baseline metrics are in baseline-measurements.json and are separate
from the new search costs.
