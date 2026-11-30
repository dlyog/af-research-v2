<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# How to run experiments in this project

You are improving the `train.py` of the current training profile (`af profile` shows which;
it is `profiles/<name>/train.py`) so that the profile's metric, set in its `profile.json`
(`public_val_bpb` in the AWS baseline, lower is better), gets better. Every run, with
its settings, its code changes, and its result, is in `af.db`. Treat the database as
your memory: ask it before you propose anything, and never edit it by hand.

## The loop

0. **Read the human feedback:** `af feedback active`. Every active entry overrides your own
   plans; follow it. Inactive entries are history only.

1. **Read the knowledge for your platform** (neuron, cuda or mps; every earlier run on that
   hardware, imported history included): what each setting and code change did to the score.

   ```sh
   af knowledge table neuron         # the Table of Knowledge: recipe, measured path, lessons, findings
   af knowledge recipe               # the best known settings (value and meaning) and the recipe's components
   af knowledge code-of Optimizer    # the code of one component, to adapt
   af knowledge reference NAME --to profiles/<profile>/train.py   # the whole reference implementation
   af knowledge settings neuron      # which settings mattered: changes, helped, hurt, best effect
   af knowledge setting MATRIX_LR    # every value change of one setting, and its effect
   af knowledge code neuron --helped # code changes that helped, best first
   af knowledge notes neuron         # notes, kernel and numerical checks
   ```

2. **Ask the database about this task.** Pick the questions you need:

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

3. **Write one hypothesis**, small enough that the result will tell you something.

4. **Make the change.** For a setting, use `--set KEY=VALUE` and leave `train.py` alone.
   For a code change, edit `train.py`. Start from the best version with
   `af checkout best` if the file has drifted.

5. **Run it:**

   ```sh
   af run -m "what you expect and why" --by <your name>
   ```

   It runs on the default execution node (see `af nodes`); add `--node NAME` for another.
   The command blocks until the run finishes and prints the result. Start it as a
   background command so you are notified when it exits; do not poll it in a loop.
   If your session ends first, `af sync` collects finished runs later.

6. **Record what you learned:** `af note RUN "what this result means"` for a run, and
   `af lesson add "..." --platform neuron` for anything a later experiment should know (a pitfall, a fix,
   what dominated the score). Write lessons into af, not into your own memory: every agent and session
   (Claude Code or Codex) reads them in `af knowledge table`.

7. Go back to step 0.

## Rules

- Never edit `prepare.py`, or the data, tokenizer and metric in `profile.json`: they define the score.
  Change `profile.json`'s `platforms` or `launch` only when your goal asks for it (e.g. `af migrate`).
- One idea per run. If you change two things, you will not know which one mattered.
- A difference smaller than run-to-run noise is not a result. To measure noise, run
  the same script again with another seed: `af checkout NAME`, then
  `af run --parent NAME --set SEED=2`.
- Failed runs are information too. Read `af q failed` before retrying an idea.
