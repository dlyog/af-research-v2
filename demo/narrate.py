# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Narrate demo/script.json with ElevenLabs: audio/<scene>.mp3 plus audio/<scene>.json (duration and
per-sentence caption times from the character alignment ElevenLabs returns).

    python demo/narrate.py                 # every scene whose text changed since last time
    python demo/narrate.py --voice Liam    # pick the voice by name (default: a young American male)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import eleven

HERE = Path(__file__).resolve().parent
AUDIO = HERE / "audio"
MODEL = "eleven_multilingual_v2"


# ElevenLabs default voices, for keys without the voices_read permission (young American male first)
DEFAULT_VOICES = {"Liam": "TX3LPaxmHKxFdv7VOQHJ", "Will": "bIHbv24MWmeRgasZH58o"}


def pick_voice(name: str | None) -> dict:
    try:
        voices = eleven.voices()
    except urllib.error.HTTPError:                  # a key limited to text-to-speech
        name = name or "Liam"
        if name not in DEFAULT_VOICES:
            raise SystemExit(f"this key cannot list voices; choose one of {', '.join(DEFAULT_VOICES)}")
        return {"name": name, "voice_id": DEFAULT_VOICES[name], "labels": {"from": "ElevenLabs default voices"}}
    if name:
        for v in voices:
            if v["name"].lower().startswith(name.lower()):
                return v
        raise SystemExit(f"no voice named {name!r}")

    def score(v):
        lab = {k.lower(): str(x).lower() for k, x in (v.get("labels") or {}).items()}
        return ((lab.get("gender") == "male") * 4 + ("american" in lab.get("accent", "")) * 3
                + ("young" in lab.get("age", "")) * 2
                + any(w in lab.get("use_case", lab.get("use case", "")) for w in ("narrat", "inform", "convers")))
    return max(voices, key=score)


def speak(text: str, voice_id: str) -> tuple[bytes, dict]:
    body = json.dumps({"text": text, "model_id": MODEL,
                       "voice_settings": {"stability": 0.5, "similarity_boost": 0.75, "style": 0.15,
                                          "use_speaker_boost": True}}).encode()
    req = urllib.request.Request(f"{eleven.API}/text-to-speech/{voice_id}/with-timestamps"
                                 "?output_format=mp3_44100_128", data=body,
                                 headers={"xi-api-key": eleven.key(), "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return base64.b64decode(d["audio_base64"]), d["alignment"]


def captions(text: str, align: dict) -> list[dict]:
    """Sentence-level caption times from character times."""
    chars, starts, ends = align["characters"], align["character_start_times_seconds"], align["character_end_times_seconds"]
    spoken = "".join(chars)
    out, pos = [], 0
    for sentence in [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]:
        i = spoken.find(sentence[:12], pos)
        if i < 0:
            i = pos
        j = min(len(chars) - 1, i + len(sentence) - 1)
        out.append({"start": round(starts[i], 2), "end": round(ends[j] + 0.25, 2), "text": sentence})
        pos = j + 1
    return out


def duration(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", help="voice name (default: best young American male in your voice library)")
    a = ap.parse_args()
    AUDIO.mkdir(exist_ok=True)
    voice = pick_voice(a.voice)
    labels = voice.get("labels") or {}
    print(f"voice: {voice['name']} ({', '.join(f'{k} {v}' for k, v in labels.items())})")
    for s in json.loads((HERE / "script.json").read_text()):
        stamp = hashlib.sha256(f"{voice['voice_id']}|{MODEL}|{s['text']}".encode()).hexdigest()[:16]
        meta = AUDIO / f"{s['id']}.json"
        if meta.exists() and json.loads(meta.read_text()).get("stamp") == stamp:
            continue  # unchanged: keep the audio already made (and the credits)
        audio, align = speak(s["text"], voice["voice_id"])
        mp3 = AUDIO / f"{s['id']}.mp3"
        mp3.write_bytes(audio)
        info = {"stamp": stamp, "voice": voice["name"], "duration": round(duration(mp3), 2),
                "captions": captions(s["text"], align)}
        meta.write_text(json.dumps(info, indent=1) + "\n")
        print(f"{s['id']}: {info['duration']} s")


if __name__ == "__main__":
    main()
