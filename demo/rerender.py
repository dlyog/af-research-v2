# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Re-render the agent lines of a recorded cast from its raw stream (.jsonl) with the current
renderer, keeping every event's recorded time. Used when the renderer changes after recording.

    python demo/rerender.py demo/recordings/09_claude_dgx OLD_RENDERER_MODULE
"""
import importlib.util
import json
import sys
from pathlib import Path

import record   # the current renderer

base, old_path = Path(sys.argv[1]), sys.argv[2]
spec = importlib.util.spec_from_file_location("old_record", old_path)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
lines = base.with_suffix(".cast").read_text().splitlines()
header, events = lines[0], [json.loads(x) for x in lines[1:]]
out, i = [], 0
for raw in base.with_suffix(".jsonl").read_text().splitlines():
    ev = json.loads(raw)
    was = [x + "\r\n" for x in old.agent_lines(ev)]
    if not was:
        continue
    j = i
    while j < len(events) and events[j][2] != was[0]:   # af's own lines in between stay as recorded
        j += 1
    if j == len(events):
        sys.exit(f"could not find a rendered event: {was[0][:60]!r}")
    out += events[i:j]
    at = events[j][0]
    out += [[at, "o", x + "\r\n"] for x in record.agent_lines(ev)]
    i = j + len(was)
out += events[i:]
base.with_suffix(".cast").write_text("\n".join([header] + [json.dumps(e) for e in out]) + "\n")
print(f"re-rendered {base.with_suffix('.cast')}: {len(events)} -> {len(out)} events")
