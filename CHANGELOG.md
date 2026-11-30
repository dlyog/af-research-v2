<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# Changelog

## 0.4.0 (2026-11-29)

First public release.

- The original Trainium experiment history ships with the framework:
  `knowledge/chip-history/original-experiments.db` (415 runs, byte-identical to the
  original) and `knowledge.db` (the same history with its training code and transfer
  hypotheses for DGX and Apple silicon).
- `af history sql | serve | build`: query or browse that history read-only, without a
  workspace. `af sql --database FILE` queries any historical SQLite file read-only.
- The study code and evidence behind the research (`study/`). The demo video is on
  YouTube: https://youtu.be/IFIL-WXEPYE

## 0.3.0 (2026-10-03)

Internal release.

- Installable `af` command (`pipx install git+https://github.com/dlyog/af-research-v2`);
  `af init` creates a workspace.
- `af` shell: `claude` and `codex` start a coding agent on a pasted goal with a briefing from
  memory and human feedback; agent sessions are recorded and every run and memory read carries
  its session (`af sessions`).
- CUDA to Neuron: `af migrate scan | start | parity`, and `af compare` for runs side by side.
- Control Center (`af ui start`) is observability only: live nodes, runs, memory, knowledge,
  feedback.

## 0.2.0

Training profiles, platform knowledge, human feedback, node agents and the Control Center.
