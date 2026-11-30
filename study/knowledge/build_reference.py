# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Make the reference implementation of the neuron-trn2 recipe from the best training script.

    python study/knowledge/build_reference.py BEST_TRAIN_PY

Writes autonomousfrontier/knowledge/neuron-trn2/reference/train.py: the same code, adapted to af (time
budget as the TIME_BUDGET setting, af's environment names and run folder, compile and the ReLU-squared
kernel on by default) and with experiment identifiers removed from comments. Refuses to write if any
identifier is left or the result is not valid Python.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "autonomousfrontier" / "knowledge" / "neuron-trn2" / "reference" / "train.py"

HEADER = '''# Copyright 2026 DLYog Lab Research Services LLC
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by DLYog Lab Research Services LLC, 2026: the reference implementation of the neuron-trn2
# Table of Knowledge recipe (a GPT-style model trained for 30 minutes on one Trainium2 chip). It runs in
# af's aws-baseline profile: af knowledge reference neuron-trn2 --to profiles/aws-baseline/train.py
'''

LEFTOVER = re.compile(r"\boa\d{3}|champion|submission|[Cc]ompetition|leaderboard|NEURON_COMPETITION", re.I)


def fix_startup_predictor(text: str) -> str:
    """Compilation outliers must not predict steady-step time after the startup clock reset."""
    old = "        recent_step_times.append(dt)\n"
    new = ("        # Compilation is excluded startup, not a prediction of steady-state cost.\n"
           "        if step >= TRAIN_STARTUP_STEPS_EXCLUDED:\n"
           "            recent_step_times.append(dt)\n")
    old_max, new_max = "max(recent_step_times[-20:])", "max(recent_step_times[-20:], default=0.0)"
    if new in text and new_max in text:
        return text
    if text.count(old) != 1 or text.count(old_max) != 1:
        raise ValueError("reference startup predictor changed; inspect it before applying the correction")
    return text.replace(old, new, 1).replace(old_max, new_max, 1)


def clean_comment(text: str) -> str:
    """Experiment identifiers out of a comment or docstring; the explanation stays."""
    text = re.sub(r"\(?\b(oa\d{3}[a-z0-9_]*)(\s*(\+|/|=|,|and|vs\.?)\s*oa\d{3}[a-z0-9_]*)*\)?:?\s*", "", text)
    text = re.sub(r"\b[Cc]hampion\s*\d*\s*(\([^)]*\))?\s*", "the best model ", text)
    text = re.sub(r"\b[Ss]ubmission\s*\d+", "the best model", text)
    text = text.replace("Competition scorer alignment", "Scorer alignment").replace("competition", "task")
    text = re.sub(r"Submission hyperparameters", "Hyperparameters", text)
    text = re.sub(r"COMPETITION-ALIGNED PIVOT V1", "Settings of the reference configuration", text)
    return re.sub(r"(?<=\S)  +", " ", text)   # never the indentation


def main() -> None:
    src = Path(sys.argv[1]).read_text()
    lines = src.splitlines()
    while lines and lines[0].startswith("#"):          # the old header: which experiment this was
        lines.pop(0)
    out = []
    for line in lines:
        code, sep, comment = line.partition("#") if not line.lstrip().startswith(("'", '"')) else (line, "", "")
        if sep and ("'" in code or '"' in code) and code.count('"') % 2 == 1:
            code, sep, comment = line, "", ""          # a '#' inside a string, not a comment
        if sep:
            comment = clean_comment(comment).rstrip()
            line = (code + sep + comment) if comment.strip() else code.rstrip()
        out.append(line)
    text = "\n".join(out) + "\n"
    text = clean_docstrings(text)
    # af conventions: the time budget is a setting, af's environment names, compile and the kernel on
    text = text.replace("MAX_TRAIN_SECONDS = TRAIN_TIME_BUDGET_SECONDS",
                        "TIME_BUDGET = 1800   # seconds of training (a plain value, so af run 3min can set it)\n"
                        "MAX_TRAIN_SECONDS = TIME_BUDGET")
    text = text.replace('"NEURON_COMPETITION_R1_OUT_DIR", "out"', '"AF_RUN_DIR", "out"')
    text = text.replace('os.environ.get("NEURON_COMPETITION_R1_COMPILE", "0")', 'os.environ.get("AF_COMPILE", "1")')
    text = text.replace('os.environ.get("NEURON_COMPETITION_R1_NKI_RELU2", "0")', 'os.environ.get("AF_NKI_RELU2", "1")')
    text = text.replace("NEURON_COMPETITION_R1_", "AF_")
    # the optimizer's compiled steps: the neuron backend on Trainium, Inductor elsewhere (same maths)
    first = text.index('_compiled_muon_weight_update = torch.compile(')
    text = (text[:first] + "try:\n    import torch_neuronx  # noqa: F401\n    _OPT_BACKEND = \"neuron\"\n"
            "except ImportError:\n    _OPT_BACKEND = \"inductor\"   # CUDA or CPU: the same optimizer maths through Inductor\n"
            + text[first:])
    n = text.count('backend="neuron", dynamic=False)')
    assert n == 4, n
    text = text.replace('backend="neuron", dynamic=False)', 'backend=_OPT_BACKEND, dynamic=False)')
    text = text.replace('ArgumentParser(description="Neuron Competition R1 baseline")',
                        'ArgumentParser(description="AutonomousFrontier reference (neuron-trn2 recipe)")')
    text = HEADER + fix_startup_predictor(text)
    left = [f"{i}: {l.strip()[:100]}" for i, l in enumerate(text.splitlines(), 1) if LEFTOVER.search(l)]
    if left:
        sys.exit("identifiers left:\n" + "\n".join(left[:20]))
    ast.parse(text)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text.splitlines())} lines)")


def clean_docstrings(text: str) -> str:
    tree = ast.parse(text)
    lines = text.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and ast.get_docstring(node):
            d = node.body[0]
            for i in range(d.lineno - 1, d.end_lineno):
                lines[i] = clean_comment(lines[i])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
