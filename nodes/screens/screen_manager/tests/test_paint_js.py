"""Regression tests for the veil paint script (web/js/veil.js ``veilPaint``).

The paint block is pure JavaScript in the page; its contract is what the
channel docstring promises: the script receives ``(ctx, box, t, dpr)`` with
``box = {x, y, w, h}`` of the target item (or the whole stage when no item).

The bug this guards: veilPaint computed the box from an undefined ``reg``, so
every paint draw threw a ReferenceError before the user script ran — the page
showed "script error: reg is not defined" and nothing was drawn.

The tests pull the real ``veilPaint`` function out of web/js/veil.js and run it
under node with a tiny stub of the page around it — no browser needed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

_VEIL_JS = Path(__file__).resolve().parents[1] / "web" / "js" / "veil.js"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="the JS paint tests need node"
)


def _extract_function(src: str, name: str) -> str:
    """Pull one top-level JS function out of the page by balanced braces."""
    start = src.index(f"function {name}(")
    i = src.index("{", start)
    depth = 0
    for j in range(i, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[start : j + 1]
    raise AssertionError(f"unterminated function {name}")


_NODE = r"""
const fs = require('fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const blocks = new Map();
function addBlock(id, draw, durMs) { blocks.set(id, { draw, durMs }); }
function geometry() { return { '3': { x: 10, y: 20, w: 300, h: 200 } }; }
function veilColor() { return '#fff'; }
const compilePaint = (src) => new Function('ctx', 'box', 't', 'dpr', src);
const viewW = 800, viewH = 600, devicePixelRatio = 2;
const painted = [];
const fakeCtx = {
  globalAlpha: 1, fillStyle: '', strokeStyle: '', font: '',
  fillText(t) { painted.push(t); },
};
const make = new Function(
  'addBlock', 'geometry', 'veilColor', 'compilePaint', 'viewW', 'viewH',
  'devicePixelRatio',
  input.src + '\nreturn veilPaint;'
);
const veilPaint = make(addBlock, geometry, veilColor, compilePaint,
  viewW, viewH, devicePixelRatio);
veilPaint(1, input.script, input.item, 10000, '');
for (const [, b] of blocks) b.draw(fakeCtx, 1, 0);
console.log(JSON.stringify({ box: globalThis.__box || null, painted }));
"""


def _paint(script: str, item: str = "") -> dict:
    fn = _extract_function(_VEIL_JS.read_text(encoding="utf-8"), "veilPaint")
    proc = subprocess.run(
        ["node", "-e", _NODE],
        input=json.dumps({"src": fn, "script": script, "item": item}),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_paint_box_is_the_target_item_rect():
    out = _paint("globalThis.__box = box;", item="3")
    assert out["box"] == {"x": 10, "y": 20, "w": 300, "h": 200}


def test_paint_box_is_the_whole_stage_without_item():
    out = _paint("globalThis.__box = box;", item="")
    assert out["box"] == {"x": 0, "y": 0, "w": 800, "h": 600}


def test_a_throwing_script_paints_its_error():
    out = _paint("throw new Error('boom');")
    assert any("paint error: boom" in t for t in out["painted"]), out
