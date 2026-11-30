# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Build the cuda-gb10 Table of Knowledge: what an NVIDIA GB10 needs on top of the neuron-trn2 recipe.

    python study/knowledge/build_cuda_gb10.py --workspace ~/af-oneshot-dgx-v3 --run r004 \\
        --path-from ~/af-full-dgx ~/af-oneshot-dgx ~/af-oneshot-dgx-v3

Everything comes from af workspaces of earlier GB10 tests: the best run's source with checkpoint-reserve
and startup-predictor corrections, its settings, what changed against the neuron-trn2 reference, the
lessons the agents recorded with af lesson, and the score of each test (the path).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from autonomousfrontier import distill, source  # noqa: E402
from study.knowledge.build_reference import fix_startup_predictor  # noqa: E402

KNOW = REPO / "autonomousfrontier" / "knowledge"
OUT = KNOW / "cuda-gb10"
HEADER = ('# Reference implementation of the cuda-gb10 Table of Knowledge: the neuron-trn2 reference adapted to one\n'
          '# NVIDIA GB10 (exact fused-SDPA attention with the sink, a 65,536-token batch, a 10 s end-of-run reserve).\n'
          '# af knowledge reference cuda-gb10 --to profiles/aws-baseline/train.py\n')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--path-from", nargs="+", required=True, help="workspaces of the GB10 tests, oldest first")
    a = ap.parse_args()
    ws = Path(a.workspace).expanduser()
    con = sqlite3.connect(f"file:{ws / 'af.db'}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    run = con.execute("SELECT * FROM runs WHERE name=?", (a.run,)).fetchone()
    text = con.execute("SELECT text FROM sources WHERE sha=?", (run["source_sha"],)).fetchone()[0]
    text = text.replace("CHECKPOINT_RESERVE_SECONDS = 3.0", "CHECKPOINT_RESERVE_SECONDS = 10.0", 1)
    text = fix_startup_predictor(text)
    if not text.startswith("# Copyright 2026 DLYog Lab Research Services LLC\n"):
        text = "# Copyright 2026 DLYog Lab Research Services LLC\n" + text
    lines = text.splitlines(keepends=True)
    keep = 0
    while keep < len(lines) and lines[keep].startswith("#"):   # keep the copyright lines, add what this is
        keep += 1
    text = "".join(lines[:keep]) + HEADER + "".join(lines[keep:])
    (OUT / "reference").mkdir(parents=True, exist_ok=True)
    (OUT / "reference" / "train.py").write_text(text)

    base = (KNOW / "neuron-trn2" / "reference" / "train.py").read_text()
    changes = source.code_changes(base, text)
    base_settings, settings = source.settings(base), source.settings(text)
    changed = {k: v for k, v in settings.items() if base_settings.get(k) != v}
    attention = next((d for b, kind, d in changes if b == "CausalSelfAttention.forward"), None)
    notes = json.loads((KNOW / "neuron-trn2" / "table.json").read_text())["recipe"].get("setting_notes", {})

    path, prev = [], None
    for i, w in enumerate(a.path_from, 1):
        db = sqlite3.connect(f"file:{Path(w).expanduser() / 'af.db'}?mode=ro", uri=True)
        best = db.execute("SELECT MIN(metric) FROM runs WHERE name != 'r001' AND status='done' AND why NOT LIKE 'check%'"
                          ).fetchone()[0]
        basev = db.execute("SELECT metric FROM runs WHERE name='r001'").fetchone()[0]
        path.append({"step": str(i), "best": best, "base": basev})
    descriptions = ["First knowledge (no recipe): compile, 32 sequences per device, a background loader",
                    "Recipe and measured path as text: the agent re-implemented the recipe without the kernels",
                    "neuron-trn2 reference implementation, plus exact fused-SDPA attention and a 65,536-token batch"]
    steps = []
    for (s, d) in zip(path, descriptions):
        steps.append({"step": s["step"], "change": d, "effect": round(s["best"] - s["base"], 4)})

    lessons = []
    local = ws / "knowledge" / "local" / "table.json"
    if local.exists():
        lessons = [{"text": x["text"], "evidence": "a recorded GB10 test", "confidence": "medium", "status": "draft",
                    "platform": "cuda"} for x in json.loads(local.read_text()).get("lessons", [])]
    lessons.insert(0, {"text": "On one NVIDIA GB10, start from this table's reference (the neuron-trn2 recipe adapted to "
                               "CUDA): the Trainium kernels do not apply, but the recipe's data loader, model, optimizer "
                               "and schedule transfer and gave the largest GPU gains.",
                       "evidence": "GB10 tests 1-3", "confidence": "high", "status": "draft", "platform": "cuda"})

    table = {"format": "autonomousfrontier-table-of-knowledge/1", "title": "Table of Knowledge: the neuron-trn2 recipe on one NVIDIA GB10",
             "context": ("AWS's aws-baseline task (GPT on ClimbMix web text, 8,192-entry BPE, validation bits per byte) "
                         "trained for 30 minutes on one NVIDIA GB10 (DGX, one process), starting from the neuron-trn2 "
                         "recipe learned on Trainium2."),
             "source": {"runs": len(path), "platform": "cuda", "profile": "aws-baseline", "hardware": ["gb10"],
                        "metric": "public_val_bpb", "goal": "min", "period": [None, None]},
             "method": {"evidence": "one 30-minute run per test, each by a fresh agent session in a new workspace"},
             "settings": [], "code": [],
             "recipe": {
                 "summary": ("Start from the cuda-gb10 reference implementation: it is the neuron-trn2 reference with "
                             "the changes below. The GB10 trains about 5.5 times fewer tokens than Trainium2 in 30 "
                             "minutes, so it favours more, smaller steps."),
                 "components": [
                     {"name": "Start from the neuron-trn2 recipe", "what": "Data loader, model, embeddings, blocks, gate "
                      "and sink, initialization, optimizer, schedule and numerics as in neuron-trn2 (af knowledge "
                      "code-of NAME); its Trainium kernels are skipped automatically on CUDA.", "confidence": "high"},
                     {"name": "CUDA attention", "what": "Exact fused attention (F.scaled_dot_product_attention) with the "
                      "learned sink as an extra key 0 with zero value, its logit carried in a padded head dimension, and a "
                      "dummy query; 22% faster than the explicit softmax fallback, same maths.", "platform": "cuda",
                      "effect": None, "confidence": "high", "code": attention or ""},
                     {"name": "Batch for this GPU", "what": "TOTAL, EARLY and FULL_TOTAL_BATCH_SIZE 65,536 (2-step "
                      "accumulation of 32 sequences): more optimizer steps in 30 minutes. 131,072 is untested here.",
                      "confidence": "medium"},
                     {"name": "End-of-run reserve", "what": "CHECKPOINT_RESERVE_SECONDS 10: with 3 the run overshot the "
                      "1,800 s budget by 5 s, mostly the checkpoint save.", "confidence": "high"},
                 ],
                 "settings": settings,
                 "setting_notes": {k: notes[k] for k in settings if k in notes},
             },
             "path": steps, "lessons": lessons,
             "changed_from": {"reference": "neuron-trn2", "settings": changed,
                              "code": [f"{b} ({kind})" for b, kind, _ in changes]}}
    distill.write(table, OUT, table["title"])
    (OUT / "about.json").write_text(json.dumps({"platform": "cuda", "hardware": "gb10", "description": table["context"],
                                                "table": "table.json", "reference": "reference/train.py"}, indent=2) + "\n")
    print(f"cuda-gb10: {len(changed)} settings and {len(changes)} code blocks changed vs neuron-trn2; "
          f"{len(steps)} path steps; {len(lessons)} lessons")


if __name__ == "__main__":
    main()
