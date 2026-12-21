"""Headless click-through of the os/shell web surface.

Run:  python nodes/os/shell/tests/ui_headless_check.py
Needs playwright (python package) + a chromium build.  Uses FakePty from
test_shell so no /dev/ptmx is needed; asserts layout, session selection,
focus, pause/resume, human input and approval-card accept, then saves a
screenshot under <worktree>/.playground/.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_NODE = _HERE.parent
_ROOT = _HERE.parents[3]  # .../wt-interactive-shell
sys.path.insert(0, str(_NODE / "src"))
sys.path.insert(0, str(_HERE))

import ghoshell_shell.core as core_mod  # noqa: E402
from ghoshell_shell.core import ShellCore  # noqa: E402
from ghoshell_shell.surface import ShellSurface  # noqa: E402
from test_shell import FakePty  # noqa: E402

ART = _ROOT / ".playground"
ART.mkdir(exist_ok=True)


def wait_until(cond, timeout=5.0, msg="condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {msg}")


def main() -> None:
    core_mod.PtySession = FakePty
    holder: dict = {}
    ready = threading.Event()

    def serve() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        core = ShellCore(
            project_home=_ROOT, runtime_dir=_ROOT / ".playground" / "ui-rt",
            signaler=lambda sig: None,
        )
        surface = ShellSurface(core, host="127.0.0.1", port=0, html_path=_NODE / "index.html")
        core.broadcast = surface.broadcast
        loop.run_until_complete(surface.start())
        holder.update(loop=loop, core=core, surface=surface)
        ready.set()
        loop.run_forever()

    threading.Thread(target=serve, daemon=True).start()
    assert ready.wait(5)
    loop, core, surface = holder["loop"], holder["core"], holder["surface"]

    def run(coro):
        return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=5)

    # two sessions: dev (ready) and ops (waiting on a command result)
    run(core.open_request("dev", "bash", cwd=str(_ROOT)))
    run(core.approve("dev", accept=True))
    run(core.open_request("ops", "ssh prod", cwd=str(_ROOT)))
    run(core.approve("ops", accept=True))
    wait_until(lambda: core.sessions["dev"].state == "ready", msg="dev ready")
    run(core.send("dev", "ls -la"))
    run(core.send("ops", "uptime"))

    from playwright.sync_api import sync_playwright

    results: list[str] = []
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception:
            # cached browser build may differ from the playwright package's pinned one
            import glob
            import os
            candidates = sorted(glob.glob(os.path.expanduser(
                "~/Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac-arm64/chrome-headless-shell")))
            if not candidates:
                raise
            browser = p.chromium.launch(executable_path=candidates[-1])
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

        page.goto(surface.url)
        page.wait_for_selector(".session")
        wait_until(lambda: page.locator(".session").count() == 2, msg="2 session cards")
        names = page.locator(".session .s-name").all_inner_texts()
        assert names == ["dev", "ops"], names
        results.append(f"sidebar lists 2 sessions: {names}")

        # layout: sidebar left of the main pane
        aside = page.locator("aside").bounding_box()
        main_box = page.locator("main").bounding_box()
        assert aside and main_box and aside["x"] + aside["width"] <= main_box["x"] + 1, (aside, main_box)
        assert aside["width"] >= 200, aside
        results.append(f"layout: aside x={aside['x']:.0f} w={aside['width']:.0f}, main x={main_box['x']:.0f}")

        # initial focus = first session, click ops to switch
        wait_until(lambda: "dev" in page.locator("#t-name").inner_text(), msg="dev focused")
        assert "ls -la" in page.locator("#out").inner_text()
        page.locator('.session[data-name="ops"]').click()
        wait_until(lambda: core._focus == "ops", msg="server focus ops")
        wait_until(lambda: "ops" in page.locator("#t-name").inner_text(), msg="ops header")
        assert "uptime" in page.locator("#out").inner_text()
        assert "focused" in page.locator('.session[data-name="ops"]').get_attribute("class")
        results.append("click session ops -> focused header + ops raw output")

        # pause / resume buttons
        page.locator('#t-controls button[data-act="pause"]').click()
        wait_until(lambda: core.sessions["ops"].paused_by == "human", msg="paused by human")
        wait_until(lambda: page.locator("#b-paused").is_visible(), msg="paused banner")
        assert page.locator("#in-main").is_disabled()
        page.locator('#t-controls button[data-act="resume"]').click()
        wait_until(lambda: core.sessions["ops"].paused_by is None, msg="resumed")
        wait_until(lambda: not page.locator("#in-main").is_disabled(), msg="input enabled")
        results.append("pause -> paused_by=human + banner + inputs disabled; resume -> cleared")

        # human input box
        page.locator("#in-main").fill("echo from_ui")
        page.locator("#btn-send").click()
        wait_until(lambda: any(ex.source == "human" and ex.input == "echo from_ui"
                               for ex in core.sessions["ops"].exchanges), msg="human input recorded")
        wait_until(lambda: "from_ui" in page.locator("#out").inner_text(), msg="human input in output")
        results.append("human input box sends and renders in the focused stream")

        # approval card accept for a third session
        run(core.open_request("third", "bash", cwd=str(_ROOT)))
        page.wait_for_selector(".approval")
        page.locator('.approval[data-name="third"] button[data-act="accept"]').click()
        wait_until(lambda: core.sessions["third"].state == "ready", msg="third ready")
        wait_until(lambda: page.locator(".session").count() == 3, msg="3 session cards")
        page.locator('.session[data-name="third"]').click()
        wait_until(lambda: core._focus == "third", msg="server focus third")
        results.append("approval card accept -> third session ready and listed")
        # back to ops so the screenshot shows output + ledger + controls
        page.locator('.session[data-name="ops"]').click()
        wait_until(lambda: core._focus == "ops", msg="server focus ops again")
        wait_until(lambda: "from_ui" in page.locator("#out").inner_text(), msg="ops output visible")

        # exchange blocks: gutter source labels + state badges
        wait_until(lambda: page.locator("#out .ex .gutter.human").count() == 1, msg="human gutter")
        assert page.locator("#out .ex .gutter.model").count() >= 1
        assert page.locator("#out .ex .exst.complete").count() >= 2
        results.append("stream blocks: model/human gutters + complete state badges")

        # ledger side panel toggle
        assert not page.locator("#ledger-panel").is_visible()
        page.locator("#btn-ledger").click()
        wait_until(lambda: page.locator("#ledger-panel").is_visible(), msg="ledger panel open")
        wait_until(lambda: page.locator("#ledger .lrow").count() >= 2, msg="ledger rows")
        results.append("ledger panel toggles open with exchange rows")

        # search highlight
        page.locator("#search").fill("from_ui")
        wait_until(lambda: page.locator("#out mark.sr").count() >= 1, msg="search mark")
        assert "/" in page.locator("#search-count").inner_text()
        results.append(f"search highlights {page.locator('#out mark.sr').count()} match(es)")
        page.locator("#search").fill("")

        # ANSI renderer handles SGR colors (unit check in browser)
        color = page.evaluate("ansiToHtml('\\x1b[31mred\\x1b[0m plain')")
        assert "color:" in color and "red" in color and "plain" in color, color
        results.append("ANSI SGR converted to colored span")

        # secret prompt: banner + masked input attention + secret never in page/raw
        run(core._on_secret_prompt("ops", "Password:"))
        wait_until(lambda: core.sessions["ops"].state == "waiting_secret", msg="waiting_secret")
        wait_until(lambda: page.locator("#b-secret").is_visible(), msg="secret banner")
        assert "attention" in page.locator("#in-secret").get_attribute("class")
        page.locator("#in-secret").fill("UI_TOP_SECRET")
        page.locator("#in-secret").press("Enter")
        wait_until(lambda: core.sessions["ops"].state == "ready", msg="secret accepted")
        assert "UI_TOP_SECRET" not in core.sessions["ops"].pty._raw
        assert "UI_TOP_SECRET" not in page.locator("#out").inner_text()
        assert "UI_TOP_SECRET" not in page.content()
        results.append("waiting_secret banner + auto attention; secret never rendered or stored raw")

        assert not errors, errors
        shot = ART / "shell-ui-headless.png"
        page.screenshot(path=str(shot), full_page=True)
        results.append(f"screenshot: {shot}")
        browser.close()

    for line in results:
        print("PASS:", line)


if __name__ == "__main__":
    main()
