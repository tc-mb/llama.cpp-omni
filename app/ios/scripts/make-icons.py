#!/usr/bin/env python3
"""Draw the app icon from the brand mark.

The mark is the two-track waveform from the design repo: you on the upper track, the model on
the lower one, on a single time axis. Ten square-ended bars, no gradients, no glow.

    python3 app/ios/scripts/make-icons.py

Writes `LComni/Assets.xcassets/AppIcon.appiconset/AppIcon-1024.png`. Re-run after changing the
coordinates or colours below, and keep them in sync with `BrandMark.swift`.
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "LComni" / "Assets.xcassets" / "AppIcon.appiconset" / "AppIcon-1024.png"

# Same geometry as BrandMark.swift, in a 24x24 coordinate space.
UPPER = [(4.0, 9.0), (8.0, 6.0), (12.0, 3.5), (16.0, 7.5), (20.0, 9.5)]
LOWER = [(4.0, 15.0), (8.0, 16.5), (12.0, 16.0), (16.0, 20.5), (20.0, 17.0)]
UPPER_BASE, LOWER_BASE = 10.5, 13.5
BAR_WIDTH = 2.0

# Design tokens: the paper grey of the light theme, ink for you, celadon for the model.
PAPER = (0xE7, 0xEA, 0xE4)
INK = (0x2C, 0x38, 0x33)
CELADON = (0x12, 0xA3, 0x83)

SIZE = 1024
# Fraction of the canvas left empty on every side.
MARGIN = 0.16


def main() -> None:
    # Bounding box of the strokes, including half a bar of width.
    xs = [x for x, _ in UPPER + LOWER]
    ys = [y for _, y in UPPER + LOWER] + [UPPER_BASE, LOWER_BASE]
    left, right = min(xs) - BAR_WIDTH / 2, max(xs) + BAR_WIDTH / 2
    top, bottom = min(ys) - BAR_WIDTH / 2, max(ys) + BAR_WIDTH / 2

    usable = SIZE * (1 - MARGIN * 2)
    scale = usable / max(right - left, bottom - top)

    # Centre the bounding box, then map design units into pixels.
    offset_x = (SIZE - (right - left) * scale) / 2 - left * scale
    offset_y = (SIZE - (bottom - top) * scale) / 2 - top * scale

    image = Image.new("RGB", (SIZE, SIZE), PAPER)
    pixels = image.load()
    width = max(3, round(BAR_WIDTH * scale))

    def bar(x: float, y0: float, y1: float, colour) -> None:
        centre = offset_x + x * scale
        x0 = int(round(centre - width / 2))
        y_start = int(round(offset_y + min(y0, y1) * scale))
        y_end = int(round(offset_y + max(y0, y1) * scale))
        for py in range(y_start, y_end + 1):
            if not 0 <= py < SIZE:
                continue
            for px in range(x0, x0 + width):
                if 0 <= px < SIZE:
                    pixels[px, py] = colour

    for x, y in UPPER:
        bar(x, UPPER_BASE, y, INK)
    for x, y in LOWER:
        bar(x, LOWER_BASE, y, CELADON)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT, format="PNG")
    print(f"{OUT}  {image.width}x{image.height}  bar={width}px")


if __name__ == "__main__":
    main()
