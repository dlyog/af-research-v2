# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""ElevenLabs access for the demo narration. The API key is read from the environment
(ELEVENLABS_API_KEY) or from the git-ignored .secret file at the repository root, and is never
printed or written anywhere else."""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.elevenlabs.io/v1"
SECRET = Path(__file__).resolve().parents[1] / ".secret"


def _candidates() -> list[str]:
    found = []
    if os.environ.get("ELEVENLABS_API_KEY"):
        found.append(os.environ["ELEVENLABS_API_KEY"].strip())
    if SECRET.exists():
        text = SECRET.read_text()
        found += re.findall(r"\bsk_[A-Za-z0-9]{20,}\b", text)                       # current key format
        found += [m.strip().strip("'\"") for m in
                  re.findall(r"(?:ELEVENLABS_API_KEY|XI_API_KEY|apiKey|TTS_KEY)\s*[:=]\s*['\"]?([^'\"\s,]+)", text)]
    return list(dict.fromkeys(k for k in found if len(k) >= 20))


def _get(path: str, key: str):
    req = urllib.request.Request(f"{API}{path}", headers={"xi-api-key": key})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


_KEY: str | None = None


def key() -> str:
    """The API key: ELEVENLABS_API_KEY, else the first key-like value in .secret (sk_ keys first)."""
    global _KEY
    if _KEY:
        return _KEY
    found = _candidates()
    if not found:
        raise SystemExit("no ElevenLabs key: set ELEVENLABS_API_KEY or put it in .secret")
    _KEY = next((k for k in found if k.startswith("sk_")), found[0])
    return _KEY


def voices() -> list[dict]:
    return _get("/voices", key())["voices"]


def tts(text: str, voice_id: str, out: Path, model: str = "eleven_multilingual_v2",
        stability: float = 0.5, similarity: float = 0.75, style: float = 0.15) -> None:
    body = json.dumps({"text": text, "model_id": model,
                       "voice_settings": {"stability": stability, "similarity_boost": similarity,
                                          "style": style, "use_speaker_boost": True}}).encode()
    req = urllib.request.Request(f"{API}/text-to-speech/{voice_id}?output_format=mp3_44100_128", data=body,
                                 headers={"xi-api-key": key(), "Content-Type": "application/json",
                                          "Accept": "audio/mpeg"})
    with urllib.request.urlopen(req, timeout=300) as r:
        out.write_bytes(r.read())


if __name__ == "__main__":
    for v in voices():
        labels = v.get("labels") or {}
        print(f"{v['voice_id']}  {v['name'][:28]:28} {labels.get('gender', ''):7} {labels.get('age', ''):12} "
              f"{labels.get('accent', ''):12} {labels.get('use_case', labels.get('use case', '')):22} "
              f"{v.get('category', '')}")
