"""Capture the gallery programs and animate their stdout. Requires Pillow only for drawing."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
RECORD = ROOT / "verification/demos.json"
NAMES = ("agent", "stream", "joins", "patch", "batch", "budget", "sync", "languages", "window")
BG, TOP, EDGE = "#0e141c", "#192330", "#2c3a4b"
TEXT, SOFT, GOLD, GREEN, RED = "#f3f6fc", "#b2c1d2", "#ffb735", "#73e5bb", "#ff9484"
SCALE = 2


def capture():
    output = {}
    for name in NAMES:
        run = subprocess.run(
            [sys.executable, "benchmarks/demos.py", name],
            cwd=ROOT,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        lines = run.stdout.splitlines()
        if not lines[-1].startswith("PASS  "):
            raise RuntimeError(f"Incomplete output for {name}")
        output[name] = lines
    payload = {
        "tokensplice": version("tokensplice"),
        "tiktoken": version("tiktoken"),
        "python": platform.python_version(),
        "command": "python benchmarks/demos.py <name>",
        "output": output,
    }
    RECORD.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@lru_cache
def font(style, size):
    path = {
        "mono": "truetype/dejavu/DejaVuSansMono.ttf",
        "bold": "truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "hi": "truetype/noto/NotoSansDevanagari-Regular.ttf",
        "zh": "opentype/noto/NotoSansCJK-Regular.ttc",
    }[style]
    return ImageFont.truetype(str(Path("/usr/share/fonts") / path), size * SCALE)


class Terminal:
    def __init__(self, name, width, height):
        self.size = width, height
        self.image = Image.new("RGB", (width * SCALE, height * SCALE), BG)
        self.d = ImageDraw.Draw(self.image)
        self.rect(0, 0, width, 74, TOP)
        self.rect(0, 74, width, 1, EDGE)
        self.text(31, 37, "$", "bold", 28, GOLD)
        x = self.text(65, 37, "python ", "bold", 26, TEXT)
        x = self.text(x, 37, "benchmarks/demos.py ", "mono", 26, SOFT)
        self.text(x, 37, name, "bold", 26, GOLD)

    def rect(self, x, y, w, h, fill, r=0):
        self.d.rounded_rectangle(
            (x * SCALE, y * SCALE, (x + w) * SCALE, (y + h) * SCALE), r * SCALE, fill=fill
        )

    def text(self, x, y, value, style="mono", size=27, color=TEXT):
        face = font(style, size)
        right = x + self.d.textlength(value, font=face) / SCALE
        if right > self.size[0] - 16:
            raise ValueError(f"Line too long: {value}")
        self.d.text((x * SCALE, y * SCALE), value, font=face, fill=color, anchor="lm")
        return right

    def finish(self, last, done):
        w, h = self.size
        self.rect(30, h - 76, w - 60, 1, EDGE)
        if done:
            self.rect(32, h - 49, 14, 14, GREEN, 7)
            self.text(62, h - 42, last, "bold", 25, GREEN)
        else:
            self.rect(33, h - 52, 12, 23, GOLD)
        return self.image.resize(self.size, Image.Resampling.LANCZOS)


def card(name, lines, shown):
    t = Terminal(name, 772, 454)
    for i, line in enumerate(lines[:-1][:shown]):
        y = 119 + i * (44 if len(lines) > 6 else 52)
        color = TEXT if not i else SOFT
        if line.startswith(("Re-encoded", "  Re-encoded", "Patch ", "Last IDs", "Rename ")):
            color = GOLD
        if name == "budget" and i > 1:
            color = RED if "-" in line else GREEN
        if name == "sync" and i in (1, 2):
            color = RED if i == 1 else GREEN
        if name == "stream":
            color = TEXT if not i else (GOLD if i == 4 else SOFT)
        if name == "languages" and i:
            phrase, old, new = line.rsplit(maxsplit=2)
            style = {"न": "hi", "你": "zh"}.get(phrase[0], "mono")
            t.text(32, y, phrase, style, 28, TEXT)
            t.text(32 + 19 * 27 * 0.602, y, f"{old:>5} {new:>8}", "bold", 27, GOLD)
        else:
            t.text(32, y, line, "mono", 27, color)
    return t.finish(lines[-1], shown == len(lines) - 1)


def agent(lines, shown):
    t = Terminal("agent", 1376, 554)
    t.text(32, 118, lines[0], "bold", 23, TEXT)
    t.text(32, 180, lines[1], "mono", 24, SOFT)
    t.rect(32, 207, 730, 1, EDGE)
    t.rect(806, 165, 1, 284, EDGE)
    samples = [1, 10, 20, 30, 40, 46]
    points = [list(map(int, line.replace(",", "").split())) for line in lines[2:-1]]
    if [row[0] for row in points] != list(range(1, 47)):
        raise ValueError("unexpected agent trace")
    for i, turn in enumerate(samples):
        if turn <= shown:
            t.text(
                32,
                238 + i * 42,
                lines[turn + 1],
                "bold" if turn == shown else "mono",
                24,
                GOLD if turn == shown else TEXT,
            )
    for y in (243, 309, 375, 441):
        t.rect(850, y, 486, 1, EDGE)
    for x, caption, color in [(850, "Total", SOFT), (1030, "Re-encoded", GOLD)]:
        t.rect(x, 174, 14, 14, color, 4)
        t.text(x + 25, 180, caption, "bold", 22, color)
    peak = max(row[1] for row in points)
    for i, (_, chars, _, work) in enumerate(points[:shown]):
        x = 850 + i * 10.6
        for amount, color in [(chars, SOFT), (work, GOLD)]:
            h = max(2, round(208 * amount / peak))
            t.rect(x, 441 - h, 7, h, color, 1)
    t.text(850, 118, "Characters per turn", "bold", 26, TEXT)
    return t.finish(lines[-1], shown == 46)


def save(name, lines):
    if name == "agent":
        frames = [agent(lines, n) for n in (1, 10, 20, 30, 40, 46)]
        durations = [1100, 720, 720, 720, 720, 5400]
    else:
        frames = [card(name, lines, n) for n in range(1, len(lines))]
        durations = [950] + [500] * (len(frames) - 2) + [5300]
    palette = frames[-1].quantize(192, method=Image.Quantize.MEDIANCUT)
    indexed = [fr.quantize(palette=palette, dither=Image.Dither.NONE) for fr in frames]
    target = ASSETS / f"{name}.gif"
    indexed[0].save(
        target,
        save_all=True,
        append_images=indexed[1:],
        duration=durations,
        loop=0,
        disposal=1,
        optimize=True,
    )
    print(name, len(frames), "frames", target.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="run all programs before rendering")
    if parser.parse_args().capture:
        capture()
    report = json.loads(RECORD.read_text(encoding="utf-8"))
    for name in NAMES:
        save(name, report["output"][name])
