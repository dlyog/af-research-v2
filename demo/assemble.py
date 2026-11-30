# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Join the rendered frames and the narration into the video.

    python demo/assemble.py [--fps 24] [--out demo/af-demo.mp4]

Each scene's narration (audio/<scene>.mp3) starts at its scene's start time (from video/scenes.js).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--out", default=str(HERE / "af-demo.mp4"))
    a = ap.parse_args()
    data = json.loads((HERE / "video" / "scenes.js").read_text().split("=", 1)[1].rstrip(";\n"))
    inputs, filters = [], []
    for s in data["scenes"]:
        mp3 = HERE / "audio" / f"{s['id']}.mp3"
        if not mp3.exists():
            raise SystemExit(f"no narration for {s['id']}: run demo/narrate.py")
        k = len(inputs) // 2
        inputs += ["-i", str(mp3)]
        ms = int(s["start"] * 1000) + 300          # a breath after the scene appears
        filters.append(f"[{k + 1}:a]adelay={ms}|{ms}[a{k}]")
    n = len(filters)
    mix = "".join(f"[a{k}]" for k in range(n)) + f"amix=inputs={n}:normalize=0:duration=longest," \
          f"apad=whole_dur={data['total']:.2f},loudnorm=I=-16:TP=-1.5:LRA=11[aout]"   # web loudness
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps),
           "-i", str(HERE / "video" / "frames" / "%06d.png"), *inputs,
           "-filter_complex", ";".join(filters) + ";" + mix,
           "-map", "0:v", "-map", "[aout]", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", a.out]
    subprocess.run(cmd, check=True)
    # captions as a separate file (not burned into the picture): each sentence at its spoken time
    def stamp(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    cues = [(s["start"] + 0.3 + c["start"], s["start"] + 0.3 + c["end"], c["text"])
            for s in data["scenes"] for c in s.get("captions", [])]
    Path(a.out).with_suffix(".srt").write_text("".join(f"{i}\n{stamp(b)} --> {stamp(e)}\n{x}\n\n"
                                                       for i, (b, e, x) in enumerate(cues, 1)))
    print(a.out)


if __name__ == "__main__":
    main()
