# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Render frames of demo/video/index.html with headless Chrome.

    python demo/frame.py preview 12.5 40 80       # a few PNGs to look at (demo/video/preview/)
    python demo/frame.py all --fps 24              # every frame for the video (demo/video/frames/)
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

VIDEO = Path(__file__).resolve().parent / "video"


def serve() -> int:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(VIDEO))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd.server_address[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["preview", "all"])
    ap.add_argument("times", nargs="*", type=float)
    ap.add_argument("--fps", type=int, default=24)
    a = ap.parse_args()
    port = serve()
    total = json.loads((VIDEO / "scenes.js").read_text().split("=", 1)[1].rstrip(";\n"))["total"]
    out = VIDEO / ("preview" if a.mode == "preview" else "frames")
    out.mkdir(exist_ok=True)
    times = a.times if a.mode == "preview" else [i / a.fps for i in range(int(total * a.fps) + 1)]
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.goto(f"http://127.0.0.1:{port}/index.html")
        page.wait_for_function("document.fonts.status === 'loaded'")
        page.wait_for_timeout(800)
        for i, t in enumerate(times):
            page.evaluate(f"setTime({t})")
            name = f"t{t:07.2f}.png" if a.mode == "preview" else f"{i:06d}.png"
            page.screenshot(path=str(out / name))
            if a.mode == "all" and i % 500 == 0:
                print(f"frame {i}/{len(times)}", flush=True)
        browser.close()
    print(f"{len(times)} frame(s) in {out}")


if __name__ == "__main__":
    main()
