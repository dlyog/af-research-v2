<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# Working on AutonomousFrontier itself

This is the framework's source. The research loop agents follow inside a workspace is
`autonomousfrontier/templates/AGENTS.md`; `af init` copies it into each new workspace.

- Layout: `autonomousfrontier/` is the package (CLI, database, nodes, shell, migration);
  `node_agent/` is copied to execution nodes; `ui/` is the Control Center (observability only);
  `templates/` is what `af init` copies into a workspace; `knowledge/` holds importable histories.
- The CLI uses only the Python standard library. Flask and Waitress are used only by `ui/`.
- Every file starts with the Apache-2.0 SPDX header and "Copyright 2026 DLYog Lab Research Services LLC".
- Test: `python3 -m unittest discover -s tests -v`. Tests use a fake training script; no torch needed.
- Never commit `af.json`, `af.db`, runs, models, logs or credentials (see `.gitignore`).
