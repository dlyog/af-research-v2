# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Screenshot Control Center pages: python demo/shot.py NAME PATH [WAIT_SECONDS] [JS] (port from AF_UI_PORT)."""
import os
import sys
import time

from playwright.sync_api import sync_playwright

name, path = sys.argv[1], sys.argv[2]
wait = float(sys.argv[3]) if len(sys.argv) > 3 else 4
port = os.environ.get("AF_UI_PORT", "8770")
out = os.path.join(os.path.dirname(__file__), "shots", f"{name}.png")
with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1)
    page.goto(f"http://127.0.0.1:{port}{path}")
    time.sleep(wait)
    if len(sys.argv) > 4:                     # e.g. open one run: "document.querySelector('[data-run=r002]').click()"
        page.evaluate(sys.argv[4])
        time.sleep(2)
    # public host names of cloud machines are not shown (display only)
    page.evaluate(r"""() => { const re = /ec2-[0-9-]+\.[a-z0-9-]+\.compute\.amazonaws\.com/g;
        const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        while (w.nextNode()) w.currentNode.nodeValue = w.currentNode.nodeValue.replace(re, "<trn2-vm>.compute.amazonaws.com"); }""")
    page.screenshot(path=out)
    b.close()
print(out)
