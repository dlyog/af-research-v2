<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# AutonomousFrontier

A framework that gives a coding agent (Claude Code, Codex, or you) a memory of every training
experiment it has run. Each run's settings, code changes, log, score and model are recorded
in one SQLite database. Before choosing the next experiment, the agent asks the database a
question ("which learning rates have we tried, and how did each do?") and gets a short table
back instead of rereading old logs and notes.

Created by Tarun Kumar Chawdhury (DLYog Lab Research Services LLC), from a month of
continuous language-model training on AWS Trainium2.

## What is in this folder

```
af, af.sh                 the command (both names work); needs only Python 3.9+
af.json                   your machines: copy from configs/af.json.original
task.json                 what is learned and how it is scored: data, tokenizer, evaluation, metric
train.py                  the baseline model and training loop; the agent edits this
prepare.py                data, tokenizer and evaluation; never edited by the agent
generate.py               inference: continue a prompt with a trained model
AGENTS.md, CLAUDE.md      the research loop for Codex and Claude Code
autonomousfrontier/       the framework itself (runs on the controller)
configs/                  af.json.original and one example per kind of machine
tokenizers/               the 8,192-entry BPE tokenizer
third_party/              license, notice and list of changes for the baseline's origin
docs/                     help.html (guide) and cli-reference.html (all commands)
tests/                    framework tests; run with python3 -m unittest discover -s tests
```

## The baseline

`train.py`, `prepare.py` and the tokenizer come from the AWS Neuron trainium-frontier starter
kit (Apache 2.0; see `third_party/aws-trainium-frontier/`). It trains a GPT-style model on
ClimbMix web text with an 8,192-entry BPE tokenizer, the Muon and AdamW optimizers, and a
fixed time budget, and reports `public_val_bpb`: bits per byte on held-out validation text,
lower is better. It runs on AWS Trainium, NVIDIA GPUs and Apple silicon. Change `train.py`
for your model and `task.json` for your data.

## Two kinds of machine

- **Controller:** your laptop. It holds the database and runs the agent.
- **Execution node:** where training happens: a GPU server, a Trainium VM, or the laptop
  itself. It needs bash, an existing Python environment with PyTorch, and SSH (unless it is
  the laptop).

```sh
cp configs/af.json.original af.json      # then replace every <...> with your values
./af.sh check                            # is each node ready?
```

| `af.json` field | Meaning |
|---|---|
| `type`, `subtype` | `cuda`, `neuron` or `mps`; the exact hardware (`gb10`, `trn2`, `m2`) |
| `ssh` | `user@host` or an alias from `~/.ssh/config`; leave it out for the laptop itself |
| `path` | folder on the node where `af` keeps runs, logs and models |
| `activate` | command that activates the node's Python environment |
| `command` | how a run starts, e.g. `torchrun --standalone --nproc_per_node=4 {script}` |
| `settings` | defaults for every run, e.g. `{"TIME_BUDGET": 1800}` |

Examples for each kind of machine are in `configs/`.

## A first run

```sh
./af.sh dgx prepare                      # download the data on the node (once)
./af.sh dgx train 5min -m "first run"    # train for 5 minutes
./af.sh dgx tail                         # follow the log live
./af.sh status                           # record the result
./af.sh dgx generate "The history of"    # try the model
./af.sh dgx get model best               # copy it to the laptop
./af.sh q tried MATRIX_LR                # every value of a setting tried, with scores
```

The node can be named by any part of its name, type or subtype: `dgx`, `gb10`, `trn2`,
`neuron`, `mac`. The full list of commands is in `docs/cli-reference.html`.

## Your data

`task.json` sets the dataset (a Hugging Face repository of parquet shards, which shards to
train on, which shard to hold out for validation), the tokenizer and the evaluation size. Data
is downloaded on the execution node and stays there; the database never stores training text.

## With a coding agent

`AGENTS.md` (read by Codex) and `CLAUDE.md` (read by Claude Code) give the agent the loop:
ask the database, form one hypothesis, run it, record what was learned. Start the agent in
this folder and give it a goal, such as "lower public_val_bpb on the DGX".

## Guides

Open `docs/help.html` in a browser: getting started, the database, PyTorch and transformer
basics, number formats, kernels, and guides for NVIDIA, AWS Trainium and Apple silicon.

## License

Apache 2.0. See `LICENSE` and `NOTICE`. The baseline's origin and our changes to it are listed
in `third_party/aws-trainium-frontier/`.
