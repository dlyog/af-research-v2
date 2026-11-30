<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# Contributing

Thank you for helping. Issues and pull requests are welcome at
https://github.com/dlyog/af-research-v2.

## Set up

```sh
git clone https://github.com/dlyog/af-research-v2 && cd af-research-v2
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python -m unittest discover -s tests -v
```

The tests use a fake training script and a fake coding agent, so they need neither PyTorch
nor an accelerator nor Claude Code or Codex.

## Guidelines

- The `af` command uses only the Python standard library; keep it that way. Flask and Waitress
  are for the Control Center (`autonomousfrontier/ui/`) only.
- One change per pull request, with a test when behaviour changes.
- Start every new file with the two header lines used throughout:
  `Copyright 2026 DLYog Lab Research Services LLC` and `SPDX-License-Identifier: Apache-2.0`.
- Never commit `af.json`, `af.db`, runs, models, logs, hostnames or credentials.
- Hardware support (a new node `type`, telemetry, migration rules): include what you tested on.

By contributing you agree that your contribution is licensed under the Apache License 2.0.
