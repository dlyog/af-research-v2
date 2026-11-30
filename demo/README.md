<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->

# Demo video

A narrated walkthrough of AutonomousFrontier built from a live session on real hardware:
an NVIDIA DGX (GB10) and an AWS trn2.3xlarge (Trainium2), controlled from a Mac.

## What is real

- Every terminal scene replays a recording of the real command (`recordings/*.cast`, asciinema v2,
  with a plain-text `.txt` copy). Output, numbers and timing are as recorded.
- Agent scenes are real Claude Code sessions started by `af claude` / `af migrate start`. They ran
  headless (`claude -p --output-format stream-json`) so they could be recorded; the raw event
  stream is kept as `recordings/*.jsonl`, and the scene shows each tool call the way Claude Code
  displays it. The agent could run only `af` commands and read and edit files.
- Control Center scenes are screenshots of the running service (`shots/`).

## What the video changes

- Long waits (training runs) are shortened; a badge such as "3 min later" marks each cut.
- Replays may be sped up evenly to fit the narration.
- Public host names of cloud machines are masked in the video (display only; recordings are unchanged).
- `05_feedback`: the typed command was re-rendered with its quotes from the real argv
  (the command ran once, unchanged).

## Build

```sh
python demo/record.py demo/recordings/NAME --cwd ~/af-demo -- af ...     # record a step
python demo/shot.py NAME /experiments                                    # screenshot a page
python demo/narrate.py              # ElevenLabs narration per scene (key from .secret or ELEVENLABS_API_KEY)
python demo/build.py                # scenes.js from script.json, recordings and narration timing
python demo/frame.py preview 30 90  # look at frames;  python demo/frame.py all  for the video
```

Then `ffmpeg` joins `video/frames/` and `audio/narration.mp3` into `af-demo.mp4`.
