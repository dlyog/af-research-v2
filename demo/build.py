# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Build demo/video/scenes.js from demo/script.json, the recordings and the narration timing.

Scene length follows its narration: audio/<id>.json (written by narrate.py, with per-sentence
times from ElevenLabs) when present, otherwise an estimate from the word count (for previews).
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIDEO = HERE / "video"
PAD = 0.9            # seconds of silence after each scene's narration
WPM = 150


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


# Display-only masking: public host names of cloud machines are not shown in the video.
MASKS = [(re.compile(r"ec2-[0-9-]+\.[a-z0-9-]+\.compute\.amazonaws\.com"), "<trn2-vm>.compute.amazonaws.com")]


def mask(text: str) -> str:
    for pattern, repl in MASKS:
        text = pattern.sub(repl, text)
    return text


def load_cast(name: str) -> dict:
    lines = (HERE / "recordings" / f"{name}.cast").read_text().splitlines()
    events = [json.loads(x) for x in lines[1:]]
    return {"header": json.loads(lines[0]), "events": [[e[0], e[1], mask(e[2])] for e in events]}


def main() -> None:
    script = json.loads((HERE / "script.json").read_text())
    (VIDEO / "img").mkdir(parents=True, exist_ok=True)
    t, scenes = 0.0, []
    for i, s in enumerate(script):
        timing = HERE / "audio" / f"{s['id']}.json"
        if timing.exists():
            info = json.loads(timing.read_text())
            dur, caps = info["duration"], info["captions"]
        else:  # estimate: words at WPM, captions split by sentence length
            parts = sentences(s["text"])
            dur = max(3.0, len(s["text"].split()) / WPM * 60)
            total, caps, at = sum(len(p) for p in parts) or 1, [], 0.0
            for p in parts:
                d = dur * len(p) / total
                caps.append({"start": round(at, 2), "end": round(at + d, 2), "text": p})
                at += d
        scene = {k: v for k, v in s.items() if k not in ("text", "casts", "image")}
        scene.update(start=round(t, 2), dur=round(dur + PAD + s.get("hold", 0), 2), captions=caps)
        if s.get("casts"):
            scene["casts"] = [load_cast(c) for c in s["casts"]]
        if s.get("image"):
            src = HERE / "shots" / s["image"]
            shutil.copy(src, VIDEO / "img" / src.name)
            scene["image"] = f"img/{src.name}"
        scenes.append(scene)
        t += scene["dur"]
    (VIDEO / "scenes.js").write_text("window.SCENES = " + json.dumps({"total": round(t, 2), "scenes": scenes}) + ";\n")
    print(f"{len(scenes)} scenes, {t / 60:.1f} min -> {VIDEO / 'scenes.js'}")


if __name__ == "__main__":
    main()
