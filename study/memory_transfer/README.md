<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# Manually test generalized experimental memory

To inspect what was built before testing, open
`inspector.html` (open it in a browser; regenerate it with `python3 study/memory_transfer/view.py`).
It shows all 30 frozen lessons, structured historical evidence, the distillation
method, and actual lesson rows/schema from the four pilot databases. It is an
offline human snapshot, with imported memory separated from findings learned
during the pilot. It starts no training or server and changes no database.
Refresh the snapshot from existing databases with:

```sh
cd af-research-v2
python3 study/memory_transfer/view.py
```

The current importer stores general lesson text/confidence/status in SQL;
structured evidence is retained in knowledge-v1.json. The viewer matches exact
lesson text to show the evidence. Keep the human inspection artifact outside a
fresh agent's context; the repository read barrier already denies that file.

Read PROTOCOL.md first. Use these steps after campaign training has stopped.
The other repositories are read-only. New local state goes into Git-ignored
directories inside this repository; training uses dedicated remote directories.
Each test is a fresh agent and workspace. Never reuse an interrupted search.

Create an environment, configure a fresh original baseline and measure it:

```sh
cd af-research-v2
AF_MANUAL_REPO="$PWD"
AF_MANUAL_STAMP=$(date +%Y%m%d-%H%M%S)
AF_MANUAL_MACHINE=trn2                  # dgx for NVIDIA
AF_MANUAL_NODE=aws-trn2
if [ "$AF_MANUAL_MACHINE" = dgx ]; then AF_MANUAL_NODE=dgx-gb10; fi
AF_MANUAL_ENV="$PWD/.study-workspaces/af-manual-env-$AF_MANUAL_STAMP"
AF_MANUAL_BASE="$PWD/.study-workspaces/af-manual-$AF_MANUAL_MACHINE-baseline-$AF_MANUAL_STAMP"
python3 -m venv "$AF_MANUAL_ENV"
"$AF_MANUAL_ENV/bin/pip" install "$AF_MANUAL_REPO"
export AF_BIN_DIR="$AF_MANUAL_ENV/bin"
export PATH="$AF_BIN_DIR:$PATH"
python3 study/full30/run.py "$AF_MANUAL_MACHINE" --agent codex --control \
  --prepare-only --ws "$AF_MANUAL_BASE"
cd "$AF_MANUAL_BASE"
af status
af prepare "$AF_MANUAL_NODE"
af check "$AF_MANUAL_NODE"
# Proceed only when the configured node has no competing training.
af run --node "$AF_MANUAL_NODE" --name r001 -m 'fresh original baseline'
af q recent
cd "$AF_MANUAL_REPO"
```

The baseline must be done with a score. `af status` queries actual execution-node
activity; a process check over your normal SSH login provides a second check.
The baseline's cost is separate from the subsequent search costs. If it fails,
retain the failed record and use a new baseline workspace to retry.

Prepare both arms before starting either agent, so their OS barriers can deny
access to each other's workspace. These commands launch no training:

```sh
for AF_MANUAL_ARM in memory control; do
  python3 study/memory_transfer/run.py "$AF_MANUAL_MACHINE" \
    --condition "$AF_MANUAL_ARM" --prepare-only \
    --ws "$AF_MANUAL_REPO/.study-workspaces/af-manual-$AF_MANUAL_MACHINE-$AF_MANUAL_ARM-$AF_MANUAL_STAMP" \
    --baseline-from "$AF_MANUAL_BASE"
done
```

Run one arm in the foreground, then the other after it finishes and the node is
free. The example starts with memory; balance/reverse order across repetitions.
Codex CLI must be installed and authenticated. A macOS permission prompt for
`sandbox-exec` may require allowing the read barrier; do not disable it silently.

```sh
AF_MANUAL_ARM=memory
python3 study/memory_transfer/run.py "$AF_MANUAL_MACHINE" \
  --condition "$AF_MANUAL_ARM" --launch-prepared \
  --ws "$AF_MANUAL_REPO/.study-workspaces/af-manual-$AF_MANUAL_MACHINE-$AF_MANUAL_ARM-$AF_MANUAL_STAMP" \
  --baseline-from "$AF_MANUAL_BASE"
# After completion and checking that training is free, repeat with AF_MANUAL_ARM=control.
cd "$AF_MANUAL_REPO/.study-workspaces/af-manual-$AF_MANUAL_MACHINE-$AF_MANUAL_ARM-$AF_MANUAL_STAMP"
af q recent
af sessions
cat study-result.json
```

Each agent may make two short checks and one full run; failures consume attempts.
An unsuccessful result is valid evidence, not permission to reuse the workspace.
An interrupted `af run` can remain active remotely. Collect it with `af wait RUN`
before launching another search. Do not delete the record or start competing
training. Raw transcripts and databases stay local and uncommitted.

For E2/E4, use the same procedure with a separate original-model baseline on
TinyStories. During baseline preparation add these options to full30/run.py:

```sh
--profile docs-tinystories-full --profile-from "$HOME/af-data-tinystories" --data TinyStories
```

Add the same options to memory_transfer/run.py when preparing its two arms, and
`--profile docs-tinystories-full` when launching prepared arms. The helper copies
the prepared profile and its data into the new workspace; it does not modify the
source. Use `trn2` for E2, `dgx` for E4. Measure a scored baseline on that same
node/profile before importing it. The approximately 92M nanoGPT migration is a
different model and cannot serve as the original-model E4 baseline. Absolute BPB
across ClimbMix and TinyStories is not a comparable improvement measure.

Export a read-only pilot report after completing searches:

```sh
cd "$AF_MANUAL_REPO"
python3 study/memory_transfer/report.py --output study/memory_transfer/manual-results
```

The report contains scores, costs, metadata and audit flags, with no training
data, credentials or raw transcripts. Local artifacts may include other completed
pilot searches; use workspace names and condition labels to identify your pair.
Repeated independent fresh searches and reserved tasks are needed for stronger
claims. This pilot does not compare SQL with an equivalent Markdown treatment.

For the common checkpoint evaluation declared in EVALUATION-AMENDMENT.md,
run the controller helper only after the node is free. Evaluate the original
baseline and each completed full candidate, replacing r004 with its actual run
name from af q recent:

```sh
cd "$AF_MANUAL_REPO"
python3 study/memory_transfer/evaluate.py --workspace "$AF_MANUAL_BASE" --run r001
python3 study/memory_transfer/evaluate.py \
  --workspace "$AF_MANUAL_REPO/.study-workspaces/af-manual-$AF_MANUAL_MACHINE-memory-$AF_MANUAL_STAMP" --run r004
```

Repeat for the control's actual full run. The helper starts evaluation only,
checks source hashes, and retains actual token/byte/nat totals and checkpoint
hashes. Its results and added evaluation costs are separate from the recorded
training scores. Evaluation can take several minutes. Re-export the report after
all three succeed. If aggregate token/byte counts differ, common-score threshold
claims remain unverified. Existing evaluation records are never overwritten.
