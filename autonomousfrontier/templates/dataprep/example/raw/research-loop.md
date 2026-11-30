<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# How to run experiments in this project

You are improving `train.py` so that the metric in `task.json` (`public_val_bpb` in the
baseline, lower is better) gets better. Every run, with
its settings, its code changes, and its result, is in `af.db`. Treat the database as
your memory: ask it before you propose anything, and never edit it by hand.

## The loop

1. **Ask the database first.** Pick the questions you need:

   ```sh
   af q best                 # best runs so far
   af q recent               # what happened lately, with the change vs. each parent
   af q untried              # settings of the best run, fewest values tried first
   af q tried MATRIX_LR      # every value of a setting tried, with best and mean result
   af q block CausalSelfAttention   # runs that changed a code block, and whether it helped
   af q changes r014 --diff  # exactly what changed in one run
   af q failed               # crashes, with the end of their logs
   af sql "SELECT ..."       # anything else (af q schema shows the tables)
   ```

2. **Write one hypothesis**, small enough that the result will tell you something.

3. **Make the change.** For a setting, use `--set KEY=VALUE` and leave `train.py` alone.
   For a code change, edit `train.py`. Start from the best version with
   `af checkout best` if the file has drifted.

4. **Run it:**

   ```sh
   af run -m "what you expect and why" --by <your name>
   ```

   It runs on the default execution node (see `af nodes`); add `--node NAME` for another.
   The command blocks until the run finishes and prints the result. Start it as a
   background command so you are notified when it exits; do not poll it in a loop.
   If your session ends first, `af sync` collects finished runs later.

5. **Record what you learned:** `af note RUN "what this result means"`.

6. Go back to step 1.

## Rules

- Never edit `prepare.py` or `task.json`. They hold the data, the tokenizer and the metric.
- One idea per run. If you change two things, you will not know which one mattered.
- A difference smaller than run-to-run noise is not a result. To measure noise, run
  the same script again with another seed: `af checkout NAME`, then
  `af run --parent NAME --set SEED=2`.
- Failed runs are information too. Read `af q failed` before retrying an idea.
