<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

You are doing machine-learning research with af, the AutonomousFrontier CLI. af records every run (its
settings, its code changes against the parent run, its log and its score) in af.db; ask that database
instead of reading old logs.

How to use af (from this folder):
  af feedback active                     human guidance you must follow
  af q best | af q recent | af sql "SELECT ..."     ask the database
  af run 3min --node aws-trn2 -m "why"   a short check run
  af run --node aws-trn2 -m "why"        a full run: TIME_BUDGET is 1800 s (30 minutes)
  af log RUN                             the end of a run's log
  af note RUN "what it taught"           record what you learned

Goal: lower public_val_bpb (lower is better) of the aws-baseline profile on the Trainium node aws-trn2
with ONE full 30-minute run. profiles/aws-baseline/train.py is AWS's original baseline; r001 is its
30-minute score (af q best shows it).

1. Read the feedback and profiles/aws-baseline/train.py, and decide what to change, using your own
   knowledge of training language models on this hardware.
2. Write your best version of train.py in one go. Do not change prepare.py, the data or the evaluation.
   Correctness first: a crash or a recompiling step wastes the run.
3. Make up to two 3-minute check runs to catch errors and recompiles (watch the step time in af log); they do
   not count.
4. Make exactly one full 30-minute run. Start it as a background command and wait for its notification
   instead of polling (in a headless session, run it in the foreground with a 60-minute timeout).
5. Report its score against r001, and note what you changed and why.
