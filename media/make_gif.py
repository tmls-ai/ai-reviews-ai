"""Draw media/ai-reviews-ai.gif from replay/outcomes.csv.

Run from the repository root with Pillow and ffmpeg installed:
python media/make_gif.py
Each dot is one of the 648 first answers. Where it lands is what happened.
"""
import csv
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = sys.argv[1] if len(sys.argv) > 1 else "/System/Library/Fonts/SFNS.ttf"
W, H, SCALE, FPS = 1100, 640, 2, 20
START, STREAM, LEG, HOLD = 0.7, 5.6, 0.8, 4.5
BACK, PANEL, LINE = "#0B1626", "#111F35", "#4B74AE"
BLUE, WHITE, GRAY = "#5D9BEF", "#FFFFFF", "#9DB2CE"
DIM_BLUE, DIM_WHITE = "#33598F", "#71829B"
LANES = (("Blind", "The checker solves the task alone.", "s2_match", 72, "1 in 13"),
         ("Review", "The checker sees the answer first.", "r1_match", 356, "1 in 8"))


def font(size, weight="Regular"):
    face = ImageFont.truetype(FONT, size * SCALE)
    try:
        face.set_variation_by_name(weight)
    except (OSError, ValueError):
        pass
    return face


SMALL, BODY = font(18), font(20)
HEAD, BIG, HUGE = font(27, "Bold"), font(40, "Bold"), font(62, "Bold")


def ease(t):
    t = min(max(t, 0), 1)
    return t * t * (3 - 2 * t)


def plan():
    """Give every dot a start time, a start place, a gate place and an end place."""
    with (ROOT / "replay/outcomes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    order = list(range(len(rows)))
    random.Random(7).shuffle(order)
    lanes = []
    for _, _, field, top, _ in LANES:
        dots, count = [], {"right": 0, "wrong": 0, "out": 0}
        for place, index in enumerate(order):
            row = rows[index]
            correct = row["s1_correct"] == "1"
            kind = ("right" if correct else "wrong") if row[field] == "1" else "out"
            n = count[kind]
            count[kind] += 1
            column, line = divmod(place, 18)
            # The queue empties from the side next to the gate.
            begin = (50 + (35 - column) * 7.6, top + 92 + line * 7.6)
            gate = (424, top + 96 + (index * 37 % 11) * 6)
            if kind == "right":
                end = (560 + n // 17 * 9.6, top + 80 + n % 17 * 9.6)
            elif kind == "wrong":
                end = (880 + n % 12 * 15, top + 86 + n // 12 * 17)
            else:
                end = (332 + n % 34 * 5.6, top + 187 + n // 34 * 5.6)
            dots.append((START + STREAM * place / len(rows), begin, gate, end, kind, correct))
        lanes.append(dots)
    return lanes


def draw(lanes, now):
    image = Image.new("RGB", (W * SCALE, H * SCALE), BACK)
    pen = ImageDraw.Draw(image)

    def text(x, y, words, face, fill, anchor="ls"):
        pen.text((x * SCALE, y * SCALE), words, font=face, fill=fill, anchor=anchor)

    def dot(x, y, correct, r, dim=False):
        box = [(x - r) * SCALE, (y - r) * SCALE, (x + r) * SCALE, (y + r) * SCALE]
        if correct:
            pen.ellipse(box, fill=DIM_BLUE if dim else BLUE)
        else:
            pen.rectangle(box, fill=DIM_WHITE if dim else WHITE)

    text(32, 42, "648 real answers. Each one is checked twice.", HEAD, WHITE)
    dot(858, 35, True, 6)
    text(872, 42, "right", BODY, GRAY)
    dot(946, 35, False, 6)
    text(960, 42, "wrong", BODY, GRAY)
    for (name, note, _, top, odds), dots in zip(LANES, lanes):
        pen.rounded_rectangle([20 * SCALE, top * SCALE, (W - 20) * SCALE, (top + 268) * SCALE],
                              14 * SCALE, fill=PANEL)
        text(40, top + 38, name, HEAD, WHITE)
        text(40, top + 66, note, SMALL, GRAY)
        pen.line([424 * SCALE, (top + 82) * SCALE, 424 * SCALE, (top + 170) * SCALE],
                 fill=LINE, width=5 * SCALE)
        done = {"right": 0, "wrong": 0, "out": 0}
        moving = []
        for begin_at, begin, gate, end, kind, correct in dots:
            age = now - begin_at
            size = 3.9 if kind == "right" else 5.2 if kind == "wrong" else 2.2
            if age <= 0:
                dot(*begin, correct, 2.8)
            elif age >= 2 * LEG:
                done[kind] += 1
                dot(*end, correct, size, kind == "out")
            else:
                a, b, t = (begin, gate, age / LEG) if age < LEG else (gate, end, age / LEG - 1)
                t = ease(t)
                r = 3.4 if age < LEG else 3.4 + (size - 3.4) * t
                moving.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, correct, r))
        for item in moving:
            dot(*item)
        text(424, top + 252, f"{done['out']} turned away", SMALL, GRAY, "ms")
        for x, kind, color in ((556, "right", BLUE), (874, "wrong", WHITE)):
            number = str(done[kind])
            text(x, top + 52, number, BIG, color)
            text(x + BIG.getlength(number) / SCALE + 9, top + 52, f"{kind}, accepted", SMALL, GRAY)
        if now >= START + STREAM + 2 * LEG:
            text(40, top + 160, odds, HUGE, WHITE)
            text(40, top + 192, "accepted answers is wrong", SMALL, GRAY)
    return image.resize((W, H), Image.LANCZOS)


def main():
    lanes = plan()
    moving = int((START + STREAM + 2 * LEG + 0.1) * FPS)
    with tempfile.TemporaryDirectory() as folder:
        for n in range(moving + int(HOLD * FPS)):
            if n <= moving:
                image = draw(lanes, n / FPS)
            image.save(f"{folder}/{n:04}.png", compress_level=1)
        image.save(ROOT / "media/ai-reviews-ai.png", optimize=True)
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", f"{folder}/%04d.png",
            "-filter_complex", "split[a][b];[a]palettegen=max_colors=48:stats_mode=full[p];"
            "[b][p]paletteuse=dither=none:diff_mode=rectangle",
            str(ROOT / "media/ai-reviews-ai.gif")], check=True)


if __name__ == "__main__":
    main()
