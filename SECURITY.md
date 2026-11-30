<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# Security

Please report vulnerabilities privately through GitHub's **Report a vulnerability** button
(Security tab of https://github.com/dlyog/af-research-v2), not in a public issue.

## What af does on your machines

- The controller runs `ssh` to the execution nodes named in your `af.json`, with your own SSH
  configuration and keys. af stores no credentials.
- Commands in `af.json` (`activate`, `command`) run as shell commands on the nodes: treat
  `af.json` like a script you run.
- The Control Center listens on 127.0.0.1 only. Node agents listen on each node's 127.0.0.1;
  the controller reaches them through SSH tunnels, so no network port is opened.
- Coding agents started by `af` run with the permissions you give Claude Code or Codex.
