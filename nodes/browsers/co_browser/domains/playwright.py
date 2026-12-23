"""Co-browser playwright domain — headed by construction.

The human is watching; there is no silent variant. Top-level names
(playwright, browser, context, page, json, urllib) are the runtime's
pre-loaded objects; the model drives them via exec.
"""

import json
import tempfile
import time
import urllib.parse
from pathlib import Path

from playwright.sync_api import sync_playwright

playwright = sync_playwright().start()
# Maximized, and with **no pinned viewport**: the content follows the window.
#
# Playwright's default is a 1280x720 viewport that ignores the window size, and
# that default quietly fights the human — resizing or splitting the window leaves
# the page at 1280x720, which reads as "the thing is just small". The human owns
# the window here; the model pins a viewport explicitly (`page.set_viewport_size`)
# only when it needs a deterministic frame for a measurement.
browser = playwright.chromium.launch(headless=False, args=["--start-maximized"])
context = browser.new_context(no_viewport=True)
# Short default waits: the runtime is a serial loop, so a locator waiting for a
# missing element would hold every later call behind it. Pin a longer timeout on
# one call only when it really has to wait that long.
context.set_default_timeout(5000)
context.set_default_navigation_timeout(15000)
page = context.new_page()


def screenshot(path=None, *, full_page=False):
    """Capture the current page to a PNG under TMP; returns the file path."""
    if path is None:
        path = str(Path(tempfile.gettempdir()) / f"co-browser-shot-{int(time.time() * 1000)}.png")
    page.screenshot(path=path, full_page=full_page)
    return path
