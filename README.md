<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# AutonomousFrontier

Let Claude Code or Codex run your machine-learning experiments, with a memory of every run
and your guidance in force, on NVIDIA GPUs, AWS Trainium and Apple silicon.

You give the agent a goal ("lower the validation loss on the DGX"). It works in the usual
Claude Code or Codex way, but every experiment goes through `af`: each run's settings, code
changes, log, score and model are recorded in one SQLite database. Before choosing the next
experiment the agent asks that database ("which learning rates have we tried, and how did each
do?") and gets a short table back instead of rereading old logs. Your feedback ("keep the batch
size fixed") is shown to every agent until you switch it off. Because the record is the same
whichever agent or agent version did the work, experiments stay comparable as the agents improve.

Created by Tarun Kumar Chawdhury (DLYog Lab Research Services LLC), from a month of
continuous language-model training on AWS Trainium2.

**Watch the demo:** https://youtu.be/IFIL-WXEPYE<br>
**Our experiments in detail:** https://youtu.be/gtcJSlZ42v0<br>
**Read the paper:** [DLYOG-TR-2026-008](https://www.dlyog.com/papers/AutonomousFrontierSQLMemory)

> **Human Conceptualized, AI Assisted.** The idea, the experiments and the research direction
> are human. AI tools helped write the code, run the experiments, analyse the results and make
> the demo video. AI can make mistakes: validate any result independently before relying on it.

## Install

Needs Python 3.9+ on a Mac (the controller), and Claude Code or Codex for agent sessions.

```sh
pipx install git+https://github.com/dlyog/af-research-v2      # or: pip install git+https://...
af --help
```

From a clone, for development: `pip install -e .`, or run `./af.sh` without installing.

## First session

```sh
af init ~/af-work && cd ~/af-work     # a workspace: af.json, training profiles, database
af                                    # the af shell
```

```
af aws-baseline> feedback add Keep the batch size fixed; tune the learning-rate schedule first
af aws-baseline> claude dgx
Paste or type the goal. Finish with a line containing only '.' (or Ctrl-D):
Lower public_val_bpb as far as you can in 10 runs of 5 minutes.
.
session 1: starting Claude Code in /Users/you/af-work (exit it to come back to af)
```

Claude Code (or `codex`) starts in the workspace with a short briefing: the goal, the profile
and its metric, the node, your active feedback, and where memory stands. It follows `AGENTS.md`:
read feedback, read knowledge, ask the database, run one hypothesis with `af run`, note what it
learned, repeat. When it exits you are back at the `af` prompt with a summary of the session.

The same without the shell: `af claude --goal "..." --node dgx` (or `--goal-file goal.md`).
Options after `--` go to the agent unchanged: `af claude --goal "..." -- --model opus`.

## Machines

- **Controller:** your Mac. It holds the database, the shell and the Control Center.
- **Execution nodes:** where training happens. Each needs bash, an existing Python
  environment with PyTorch, and SSH (unless it is the Mac itself).

| Node | `type` | Tested on |
|---|---|---|
| NVIDIA GPU | `cuda` | DGX with NVIDIA GB10 |
| AWS Trainium | `neuron` | trn2.3xlarge (torch-neuronx, 4 logical NeuronCores) |
| Apple silicon | `mps` | MacBook Air M2 |
| Any Linux or Mac | `cpu` | |

`af init` sets up the Mac itself as a node. Add the others to `af.json`; `configs/` in the
workspace has one example per kind of machine.

| `af.json` field | Meaning |
|---|---|
| `type`, `subtype` | `cuda`, `neuron`, `mps` or `cpu`; the exact hardware (`gb10`, `trn2`, `m2`) |
| `ssh` | `user@host` or an alias from `~/.ssh/config`; leave it out for the Mac itself |
| `path` | folder on the node where `af` keeps runs, logs and models |
| `activate` | command that activates the node's Python environment |
| `command` | how a run starts, e.g. `torchrun --standalone --nproc_per_node=4 {script}` |
| `settings` | defaults for every run, e.g. `{"TIME_BUDGET": 1800}` |

```sh
af check                     # is each node ready?
af dgx prepare               # download the data on the node (once)
af dgx train 5min -m "first run"
af dgx tail                  # follow the log
af q tried MATRIX_LR         # every value of a setting tried, with scores
```

A node can be named by any part of its name, type or subtype: `dgx`, `gb10`, `trn2`, `neuron`, `mac`.

## Memory, feedback and sessions

Everything lives in `af.db`, a SQLite file anyone can open with `sqlite3`.

```sh
af q best | recent | untried | failed       # named questions;  af sql "SELECT ..." for anything else
af feedback add "Try FP8 matmuls" --node trn2
af feedback                                 # all entries;  af feedback off 2 keeps one as history only
af knowledge settings neuron                # which settings mattered on this hardware, and how
af knowledge code neuron --helped           # code changes that helped
af sessions                                 # every agent session: agent and version, goal, runs, best
af sessions 3                               # one session in detail
af trace                                    # every read of memory: who asked what
```

Every run and every memory read carries the session that made it, so you can ask, for example,
which agent version reached the best score, or how many queries a session made per run.

## Observability

The **Control Center** on the Mac shows every node live (training or idle, accelerator and host
metrics, the active run's step, loss and tokens/s), every run with its diff against its parent,
the memory (read-only SQL), knowledge, and human feedback. It observes; runs start from `af`.

```sh
af ui start                  # http://127.0.0.1:8770  (also: stop | restart | status | log | open)
af agent apply               # install the small metrics agent on every node in af.json
af metrics --watch           # the same live numbers in the terminal; --json for scripts
```

The node agents listen only on the node's localhost; the Mac reaches them through SSH tunnels.

## From CUDA to Trainium

```sh
af migrate scan                      # CUDA-only code in train.py: blockers, changes, checks, each with the Neuron way
af migrate start claude --node trn2  # copy the profile to <name>-neuron and let an agent port it
af migrate parity dgx trn2 10min     # same script and settings on both, side by side
af compare r012 r013                 # any runs side by side: score, hardware, time, every metric
```

The Neuron patterns come from the `aws-baseline` profile, which runs from one `train.py` on
CUDA, Neuron, Apple silicon and CPU.

## From Claude Desktop or the Codex app (MCP)

`af mcp` serves a workspace as an MCP server over stdio: memory questions, read-only SQL, the
Table of Knowledge, human feedback, reading and editing `train.py`, starting runs and waiting for
them, notes and comparisons. Each connection is a recorded session named after the app. Use full
paths: desktop apps do not get your shell's `PATH`.

```json
// Claude Desktop: ~/Library/Application Support/Claude/claude_desktop_config.json
{"mcpServers": {"autonomousfrontier": {"command": "/Users/you/.local/bin/af",
                                       "args": ["mcp", "--workspace", "/Users/you/af-work"]}}}
```

```toml
# Codex: ~/.codex/config.toml
[mcp_servers.autonomousfrontier]
command = "/Users/you/.local/bin/af"
args = ["mcp", "--workspace", "/Users/you/af-work"]
```

Runs can take longer than an app will wait for one tool call, so `start_run` returns at once and
`wait_run` waits a few minutes at a time; in Claude Code, `af run` in the background is woken by
a notification instead.

## Sharing knowledge: a knowledge server

A Table of Knowledge travels without the experiments behind it. `af knowledge serve` publishes a
folder of tables over HTTP, as an MCP server (connect an agent by URL) and as plain JSON:

```sh
af knowledge serve --dir knowledge --port 8787 --token "$AF_KNOWLEDGE_TOKEN"   # host it
af knowledge pull neuron-trn2 --url http://host:8787                           # use it in a workspace
af knowledge share mine --to http://host:8787     # offer yours: it waits in _submissions/ for review
```

Tools for agents: `list_tables` (with the workload each table was learned on), `get_lessons`,
`search`, `submit_table`. Shared tables hold statistics and lessons only: no code, diffs, run
names or notes.

## The original month of experiments

This framework grew out of a month of agent-driven training on AWS Trainium2, where a SQLite
database of every run was the loop's memory. That history ships here, so you can study it or
start your own agents from it:

| File | What |
|---|---|
| `knowledge/chip-history/original-experiments.db` | the original database, byte-identical: 415 full runs, short runs, lineage, per-block code changes, diagnostics |
| `knowledge/chip-history/knowledge.db` | the same history plus each run's training code and untested transfer hypotheses for NVIDIA DGX and Apple silicon |
| `knowledge/chip-history/provenance.json` | hashes and how `knowledge.db` was built |
| `study/` | the study code, protocols, reports and evidence |

```sh
af history sql "SELECT run, family, val_bpb FROM experiments WHERE chip='neuron' ORDER BY val_bpb LIMIT 10"
af history serve                 # browse it at http://127.0.0.1:8781, read-only
af sql --database knowledge/chip-history/original-experiments.db "SELECT COUNT(*) FROM experiments"
```

Both databases open read-only; nothing in `af` writes to them. Transfer hypotheses are marked
`inferred` and are untested until you run them.

## Training profiles and your data

A training profile is one thing you train and score: `profiles/<name>/` holds its baseline
`train.py` (the agent edits it), `prepare.py` (data, tokenizer, evaluation), `generate.py` and
`profile.json` (data source, metric and goal, platforms, launch arguments, default settings).

| Profile | What |
|---|---|
| `aws-baseline` | the AWS Neuron starter kit's GPT on ClimbMix web text, 8,192-entry BPE tokenizer, Muon and AdamW, fixed time budget, scored by `public_val_bpb` (lower is better); see `third_party/aws-trainium-frontier/` |
| `docs-example` | the same model trained on `dataprep/example` |

```sh
af profile                                   # profiles, runs and best score each
af profile new mine --from aws-baseline      # a copy to change freely
af dataset build mydocs                      # dataprep/mydocs/raw/* -> a dataset and a docs-mydocs profile
```

Training data is downloaded on the execution node and stays there; the database never stores it.

## Development

```sh
git clone https://github.com/dlyog/af-research-v2 && cd af-research-v2
pip install -e .
python3 -m unittest discover -s tests -v     # no torch needed: tests use a fake training script
```

`AGENTS.md` here is for working on the framework; the research loop agents follow inside a
workspace is `autonomousfrontier/templates/AGENTS.md`. See `CONTRIBUTING.md`.

## How to cite

If AutonomousFrontier helps your research, please cite it. GitHub's **Cite this repository**
button reads `CITATION.cff`; the same entry in BibTeX:

```bibtex
@software{chawdhury2026autonomousfrontier,
  author       = {Chawdhury, Tarun Kumar},
  title        = {{AutonomousFrontier: Persistent SQL Memory for Autonomous
                   Machine Learning Research}},
  organization = {DLYog Lab Research Services LLC},
  year         = {2026},
  version      = {0.4.0},
  url          = {https://github.com/dlyog/af-research-v2},
  license      = {Apache-2.0}
}
```

## License

Apache 2.0. See `LICENSE` and `NOTICE`. The baseline's origin and our changes to it are listed
in `third_party/aws-trainium-frontier/`.
