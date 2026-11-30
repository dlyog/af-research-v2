<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

You are doing machine-learning research with af, the AutonomousFrontier CLI. af records every run (its
settings, its code changes against the parent run, its log and its score) in af.db; ask that database
instead of reading old logs.

How to use af (from this folder):
  af feedback active                     human guidance you must follow
  af knowledge table neuron --all        the Table of Knowledge: recipe, measured path, lessons
  af knowledge recipe                    best known settings (value, meaning) and components
  af knowledge code-of COMPONENT         the code of one component
  af knowledge reference NAME --to FILE  the whole reference implementation
  af q best | af q recent | af sql "SELECT ..."     ask the database
  af run 3min --node aws-trn2 -m "why"   a short check run
  af run --node aws-trn2 -m "why"        a full run: TIME_BUDGET is 1800 s (30 minutes)
  af log RUN                             the end of a run's log
  af note RUN "what it taught"           record what you learned

Goal: lower public_val_bpb (lower is better) of the aws-baseline profile on the Trainium node aws-trn2
with ONE full 30-minute run. profiles/aws-baseline/train.py is AWS's original baseline; r001 is its
30-minute score (af q best shows it).

1. Read the feedback and the whole Table of Knowledge (af knowledge table neuron --all). Its RECIPE is the
   best known configuration for this task and hardware, with exact settings; its PATH shows what each step was
   worth. It comes from a month of experiments on this same task, data and hardware.
2. Build your train.py from the knowledge. If it offers a reference implementation (af knowledge recipe lists
   them, with the hardware each was learned on), start from the one for your hardware, or the closest:
   af knowledge reference NAME --to profiles/aws-baseline/train.py. Otherwise implement the recipe's
   components, largest gains first, using af knowledge code-of COMPONENT. Change anything else only for a
   reason the knowledge gives (for example, what this hardware needs). Do not change prepare.py, the data or
   the evaluation. Correctness first: a crash or a recompiling step wastes the run.
3. Make up to two 3-minute check runs to catch errors and recompiles (watch the step time in af log); they do
   not count.
4. Make exactly one full 30-minute run. Start it as a background command and wait for its notification
   instead of polling (in a headless session, run it in the foreground with a 60-minute timeout).
5. Report its score against r001, and note what you changed and why.
