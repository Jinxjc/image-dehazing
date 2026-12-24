"""Generate report figures aligned with the AURA paper structure."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
INPUT = ROOT / "data" / "input"
DCP_DIR = ROOT / "results" / "batch" / "dcp"
FR_DIR = ROOT / "results" / "batch" / "fr_dcp"
OPT_DIR = ROOT / "results" / "batch" / "dl_select"
CAND_DIR = ROOT / "results" / "candidates"
CLAHE_DIR = ROOT / "results" / "batch" / "clahe"
MSR_DIR = ROOT / "results" / "batch" / "msr"
AOD_DIR = ROOT / "results" / "batch" / "aodnet"
CASE_DIR = ROOT / "results" / "cases"

FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_ENB = r"C:\Windows\Fonts\timesbd.ttf"

PAPER = (247, 245, 242)
INK = (36, 42, 48)
MUTED = (96, 104, 114)
LINE = (198, 204, 210)
TEAL = (28, 122, 108)
TEAL_SOFT = (226, 242, 236)
SLATE_SOFT = (234, 238, 242)
AMBER_SOFT = (252, 243, 226)
WHITE = (255, 255, 255)

SCENES = {
    "foggy_bench": "长椅 foggy_bench",
    "Haze": "城市 Haze",
    "foggyHouse": "房屋 foggyHouse",
    "marin-headlands-bridge": "金门桥 marin",
    "tiananmen1": "天安门",
    "fishers": "渔船 fishers",
    "foggy-forest": "林地 foggy-forest",
    "foggy-school-morning": "校园 morning",
    "Foggy_Day_in_Brussels_by_BenHeine": "布鲁塞尔",
    "FoggyKiss": "FoggyKiss",
    "foggy_morning_bills": "广告牌 bills",
    "trees": "树林 trees",
}

INPUT_NAME = {
    "foggy_bench": "foggy_bench.jpg",
    "Haze": "Haze.jpg",
    "foggyHouse": "foggyHouse.jpg",
    "marin-headlands-bridge": "marin-headlands-bridge.jpg",
    "tiananmen1": "tiananmen1.png",
    "fishers": "fishers.jpg",
    "foggy-school-morning": "foggy-school-morning.jpg",
    "foggy-forest": "foggy-forest.jpg",
    "Foggy_Day_in_Brussels_by_BenHeine": "Foggy_Day_in_Brussels_by_BenHeine.jpg",
    "FoggyKiss": "FoggyKiss.jpg",
    "foggy_morning_bills": "foggy_morning_bills.jpg",
    "foggy_oaks": "foggy_oaks.jpg",
    "meadows-foggy-smokey-sunbeams": "meadows-foggy-smokey-sunbeams.jpg",
    "trees": "trees.png",
    "trees_foggy": "trees_foggy.jpg",
    "wolf": "wolf.jpg",
    "pikachu": "pikachu.png",
}

DATASET = [
    ("foggy_bench", "长椅", "林地"),
    ("foggy-forest", "林地", "林地"),
    ("trees", "树林", "林地"),
    ("trees_foggy", "雾林", "林地"),
    ("foggy-school-morning", "校园", "林地"),
    ("foggy_oaks", "橡树", "林地"),
    ("FoggyKiss", "林间人物", "林地"),
    ("wolf", "动物", "林地"),
    ("Haze", "城市", "建筑"),
    ("foggyHouse", "房屋", "建筑"),
    ("tiananmen1", "天安门", "建筑"),
    ("Foggy_Day_in_Brussels_by_BenHeine", "街景", "建筑"),
    ("marin-headlands-bridge", "金门桥", "天空"),
    ("meadows-foggy-smokey-sunbeams", "草甸光束", "天空"),
    ("fishers", "渔船", "浓雾"),
    ("foggy_morning_bills", "广告牌", "浓雾"),
    ("pikachu", "卡通", "其他"),
]

GROUP_COLOR = {
    "林地": (46, 122, 92),
    "建筑": (62, 98, 148),
    "天空": (176, 132, 64),
    "浓雾": (120, 108, 96),
    "其他": (126, 104, 154),
}

LETTERBOX = {
    "marin-headlands-bridge": (26, 26, 990, 646),
    "FoggyKiss": (29, 29, 1210, 816),
    "foggy_oaks": (8, 13, 512, 349),
}

# 案例图若仍带着相框，按该图自己的内容区裁切。候选图已在提取时裁过。
CASE_CROP = {
    ("FoggyKiss", "DehazeFormer"): (12, 12, 516, 347),
    ("foggy_oaks", "DehazeFormer"): (9, 0, 511, 336),
    ("marin-headlands-bridge", "DehazeFormer"): (13, 1, 514, 316),
}


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def find_input(stem: str) -> Path:
    path = INPUT / INPUT_NAME[stem]
    if path.exists():
        return path
    for cand in INPUT.iterdir():
        if cand.stem == stem:
            return cand
    raise FileNotFoundError(stem)


def trim_letterbox(stem: str, im: Image.Image) -> Image.Image:
    box = LETTERBOX.get(stem)
    if box is None:
        return im
    original = load_rgb(find_input(stem))
    sx, sy = im.width / original.width, im.height / original.height
    x0, y0, x1, y1 = box
    return im.crop((
        int(round(x0 * sx)), int(round(y0 * sy)),
        int(round(x1 * sx)), int(round(y1 * sy)),
    ))


LABELS = {
    "Original": "原图",
    "CLAHE": "CLAHE",
    "MSR": "MSR",
    "DCP": "DCP",
    "FR-DCP": "FR-DCP · 机器学习",
    "AOD-Net": "AOD-Net",
    "DehazeFormer": "DehazeFormer",
    "IPC-Dehaze": "IPC-Dehaze",
    "HazeFlow": "HazeFlow",
    "IPC-T4": "IPC-T4",
    "DL-Select": "AURA · 本组",
}


def method_image(stem: str, method: str) -> Image.Image:
    if method == "Original":
        im = load_rgb(find_input(stem))
    elif method == "DCP":
        im = load_rgb(DCP_DIR / f"{stem}_dcp.png")
    elif method == "DL-Select":
        return load_rgb(OPT_DIR / f"{stem}_dl_select.png")
    elif method == "FR-DCP":
        im = load_rgb(FR_DIR / f"{stem}_fr_dcp.png")
    elif method == "CLAHE":
        im = load_rgb(CLAHE_DIR / f"{stem}_clahe.png")
    elif method == "MSR":
        im = load_rgb(MSR_DIR / f"{stem}_msr.png")
    elif method == "AOD-Net":
        im = load_rgb(AOD_DIR / f"{stem}_aodnet.png")
    elif method == "DehazeFormer":
        im = load_rgb(CASE_DIR / stem / "dehazeformer.png")
        box = CASE_CROP.get((stem, "DehazeFormer"))
        if box is None:
            return im
        x0, y0, x1, y1 = box
        return im.crop((max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1)))
    elif method == "IPC-Dehaze":
        return load_rgb(CASE_DIR / stem / "ipc_dehaze.png")
    elif method == "HazeFlow":
        return load_rgb(CASE_DIR / stem / "hazeflow.png")
    elif method == "IPC-T4":
        return load_rgb(CAND_DIR / stem / "IPC-T4.png")
    else:
        raise KeyError(method)
    return trim_letterbox(stem, im)


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def draw_centered(draw, xy, text, fnt, fill=INK) -> None:
    x0, y0, x1, y1 = xy
    tw, th = text_size(draw, text, fnt)
    draw.text((x0 + (x1 - x0 - tw) / 2, y0 + (y1 - y0 - th) / 2 - 1), text, font=fnt, fill=fill)


def rounded(draw, xy, fill, outline=None, width=1, radius=10) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw, start, end, fill=TEAL, width=3) -> None:
    draw.line([start, end], fill=fill, width=width)
    x0, y0 = start
    x1, y1 = end
    ang = np.arctan2(y1 - y0, x1 - x0)
    size = 11
    left = (x1 - size * np.cos(ang - 0.45), y1 - size * np.sin(ang - 0.45))
    right = (x1 - size * np.cos(ang + 0.45), y1 - size * np.sin(ang + 0.45))
    draw.polygon([end, left, right], fill=fill)


def fit_cell(im: Image.Image, cell_w: int, cell_h: int, bg=WHITE) -> Image.Image:
    canvas = Image.new("RGB", (cell_w, cell_h), bg)
    scale = min(cell_w / im.width, cell_h / im.height)
    nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas.paste(resized, ((cell_w - nw) // 2, (cell_h - nh) // 2))
    return canvas


def header_bar(draw, x, y, w, h, name, highlight=False) -> None:
    fill = TEAL_SOFT if highlight else SLATE_SOFT
    ink = TEAL if highlight else INK
    rounded(draw, (x, y, x + w, y + h), fill, radius=8)
    label = LABELS.get(name, name)
    size = 18 if len(label) > 12 else 20
    fnt = font(FONT_BOLD, size)
    draw_centered(draw, (x, y, x + w, y + h), label, fnt, ink)


def paste_panel(canvas, draw, im, x, y, w, h, highlight=False) -> None:
    cell = fit_cell(im, w, h)
    canvas.paste(cell, (x, y))
    outline = TEAL if highlight else LINE
    draw.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=6, outline=outline, width=3 if highlight else 1)


def callout(draw, tip, label, origin) -> None:
    fnt = font(FONT_BOLD, 18)
    tw, th = text_size(draw, label, fnt)
    x, y = origin
    box = (x, y, x + tw + 16, y + th + 10)
    rounded(draw, box, AMBER_SOFT, outline=(214, 176, 112), radius=8)
    draw.text((x + 8, y + 3), label, font=fnt, fill=(120, 78, 28))
    mid_y = y + (th + 10) / 2
    start = (box[0], mid_y) if tip[0] < (box[0] + box[2]) / 2 else (box[2], mid_y)
    arrow(draw, start, tip, fill=(176, 122, 48), width=3)


def compose_grid(rows, out_path: Path, cell_w=420, annotate=None) -> None:
    gap, title_h, header_h = 12, 38, 40
    ncols = max(len(items) for _, items in rows)
    heights = []
    for _, items in rows:
        aspects = [im.height / im.width for _, im in items]
        heights.append(int(round(cell_w * float(np.median(aspects)))))
    width = gap + ncols * cell_w + (ncols - 1) * gap + gap
    height = gap + sum(title_h + header_h + h + gap + 8 for h in heights)
    canvas = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(canvas)
    row_font = font(FONT_BOLD, 24)
    y = gap
    for (row_label, items), cell_h in zip(rows, heights):
        draw.text((gap, y + 4), row_label, font=row_font, fill=INK)
        y += title_h
        for c, (name, _) in enumerate(items):
            x = gap + c * (cell_w + gap)
            header_bar(draw, x, y, cell_w, header_h - 6, name, highlight=(name == "DL-Select"))
        y += header_h
        for c, (name, im) in enumerate(items):
            x = gap + c * (cell_w + gap)
            paste_panel(canvas, draw, im, x, y, cell_w, cell_h, highlight=(name == "DL-Select"))
            if annotate:
                annotate(draw, name, x, y, cell_w, cell_h, row_label)
        y += cell_h + gap + 8
    canvas.save(out_path, dpi=(300, 300))
    print(f"wrote {out_path.name} {canvas.size}")


def compose_blocks(scenes, blocks, out_path: Path, cell_w=330) -> None:
    gap, header_h, group_h, label_w, scene_gap = 12, 38, 34, 168, 18
    ncols = max(len(methods) for _, methods in blocks)
    prepared = []
    for stem in scenes:
        groups = []
        for group_name, methods in blocks:
            items = [(m, method_image(stem, m)) for m in methods]
            cell_h = int(round(cell_w * float(np.median([im.height / im.width for _, im in items]))))
            groups.append((group_name, items, cell_h))
        prepared.append((stem, groups))
    width = label_w + gap + ncols * cell_w + (ncols - 1) * gap + gap
    height = gap
    for _, groups in prepared:
        height += group_h + sum(header_h + cell_h + gap for _, _, cell_h in groups) + scene_gap
    canvas = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(canvas)
    group_font = font(FONT_BOLD, 23)
    row_font = font(FONT_BOLD, 20)
    y = gap
    for stem, groups in prepared:
        draw.text((gap, y + 2), SCENES[stem], font=group_font, fill=INK)
        y += group_h
        for group_name, items, cell_h in groups:
            row_w = len(items) * cell_w + (len(items) - 1) * gap
            full_w = ncols * cell_w + (ncols - 1) * gap
            x_shift = (full_w - row_w) // 2
            for c, (name, _) in enumerate(items):
                x = label_w + gap + x_shift + c * (cell_w + gap)
                header_bar(draw, x, y, cell_w, header_h - 6, name, highlight=(name == "DL-Select"))
            y += header_h
            draw_centered(draw, (4, y, label_w, y + cell_h), group_name, row_font, MUTED)
            for c, (name, im) in enumerate(items):
                x = label_w + gap + x_shift + c * (cell_w + gap)
                paste_panel(canvas, draw, im, x, y, cell_w, cell_h, highlight=(name == "DL-Select"))
            y += cell_h + gap
        y += scene_gap
    canvas.save(out_path, dpi=(300, 300))
    print(f"wrote {out_path.name} {canvas.size}")


def icon_image(draw, cx, cy, color=TEAL) -> None:
    draw.rounded_rectangle((cx - 20, cy - 15, cx + 20, cy + 15), radius=4, outline=color, width=2)
    draw.polygon(
        [(cx - 14, cy + 8), (cx - 4, cy - 4), (cx + 4, cy + 3), (cx + 12, cy - 7), (cx + 16, cy + 8)],
        fill=(214, 232, 226),
        outline=color,
    )
    draw.ellipse((cx + 8, cy - 11, cx + 14, cy - 5), outline=color, width=2)


def icon_grid(draw, cx, cy, color=TEAL) -> None:
    shades = [36, 58, 92, 48, 28, 70, 110, 64, 40, 52, 86, 44, 32, 60, 78, 50]
    for i in range(4):
        for j in range(4):
            x, y = cx - 20 + i * 10, cy - 20 + j * 10
            shade = shades[j * 4 + i]
            draw.rectangle((x, y, x + 8, y + 8), fill=(shade, shade + 4, shade + 2), outline=color)


def icon_sun(draw, cx, cy, color=TEAL) -> None:
    draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill=(255, 244, 214), outline=color, width=2)
    for ang in range(0, 360, 45):
        rad = np.deg2rad(ang)
        draw.line(
            (cx + 12 * np.cos(rad), cy + 12 * np.sin(rad), cx + 18 * np.cos(rad), cy + 18 * np.sin(rad)),
            fill=color,
            width=2,
        )


def icon_trans(draw, cx, cy, color=TEAL) -> None:
    for i, alpha in enumerate((40, 90, 140, 190, 230)):
        x = cx - 22 + i * 9
        draw.rectangle((x, cy - 12, x + 8, cy + 12), fill=(alpha, alpha, alpha), outline=color)
    draw.line((cx - 24, cy + 18, cx + 24, cy + 18), fill=color, width=2)
    draw.polygon([(cx + 24, cy + 18), (cx + 18, cy + 14), (cx + 18, cy + 22)], fill=color)


def icon_restore(draw, cx, cy, color=TEAL) -> None:
    icon_image(draw, cx - 4, cy, color)
    arrow(draw, (cx + 10, cy + 16), (cx + 22, cy - 14), color, 2)


def icon_denoise(draw, cx, cy, color=TEAL) -> None:
    rng = np.random.default_rng(3)
    for _ in range(14):
        px = cx - 20 + int(rng.integers(0, 16))
        py = cy - 12 + int(rng.integers(0, 24))
        draw.ellipse((px, py, px + 3, py + 3), fill=color)
    draw.line((cx - 2, cy, cx + 8, cy), fill=color, width=2)
    draw.polygon([(cx + 8, cy), (cx + 3, cy - 4), (cx + 3, cy + 4)], fill=color)
    draw.arc((cx + 8, cy - 12, cx + 24, cy + 12), 280, 80, fill=color, width=2)


def icon_bright(draw, cx, cy, color=TEAL) -> None:
    icon_sun(draw, cx, cy + 2, color)
    arrow(draw, (cx, cy + 16), (cx, cy - 18), color, 2)


def icon_sat(draw, cx, cy, color=TEAL) -> None:
    draw.ellipse((cx - 16, cy - 14, cx + 16, cy + 14), outline=color, width=2)
    for dx, dy, fill in ((-7, -3, (196, 92, 78)), (6, -4, (72, 132, 96)), (0, 6, (70, 110, 168))):
        draw.ellipse((cx + dx - 4, cy + dy - 4, cx + dx + 4, cy + dy + 4), fill=fill)


def icon_chroma(draw, cx, cy, color=TEAL) -> None:
    pts_a, pts_b = [], []
    for i in range(18):
        x = cx - 20 + i * 2.3
        pts_a.append((x, cy - 4 + 7 * np.sin(i / 2.2)))
        pts_b.append((x, cy + 6 + 5 * np.sin(i / 2.2 + 1.2)))
    draw.line(pts_a, fill=(196, 110, 96), width=2)
    draw.line(pts_b, fill=(70, 120, 168), width=2)


def make_pipeline() -> None:
    w, h = 1760, 860
    canvas = Image.new("RGB", (w, h), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.text((36, 22), "AURA 架构", font=font(FONT_BOLD, 36), fill=INK)
    draw.text(
        (36, 70),
        "有雾图像先得到三种复现结果和本组增强结果，再按场景一致性为该图保留一张输出。",
        font=font(FONT_REG, 22),
        fill=MUTED,
    )

    stages = [
        ("有雾输入", False),
        ("三种复现", True),
        ("本组增强", True),
        ("场景一致性", True),
        ("AURA 输出", True),
    ]
    box_w, box_h, gap = 250, 108, 62
    total = len(stages) * box_w + (len(stages) - 1) * gap
    x = (w - total) // 2
    y = 132
    boxes = []
    for i, (label, hot) in enumerate(stages):
        fill = TEAL_SOFT if hot else WHITE
        outline = TEAL if hot else LINE
        rounded(draw, (x, y, x + box_w, y + box_h), fill, outline, width=3 if hot else 2, radius=18)
        draw_centered(draw, (x, y, x + box_w, y + box_h), label, font(FONT_BOLD, 26), TEAL if hot else INK)
        boxes.append((x, y, x + box_w, y + box_h))
        if i:
            prev = boxes[i - 1]
            arrow(draw, (prev[2] + 8, y + box_h // 2), (x - 8, y + box_h // 2))
        x += box_w + gap

    restore_notes = [
        (boxes[1], "DehazeFormer", "IPC-Dehaze", "HazeFlow"),
        (boxes[2], "颜色校正", "透射率融合", "亮度保护"),
    ]
    note_y = 268
    for box, *lines in restore_notes:
        nx0, nx1 = box[0] - 18, box[2] + 18
        rounded(draw, (nx0, note_y, nx1, note_y + 118), WHITE, LINE, width=2, radius=14)
        for i, line in enumerate(lines):
            draw_centered(draw, (nx0, note_y + 8 + i * 36, nx1, note_y + 42 + i * 36), line, font(FONT_REG, 20), INK)
        draw.line([((box[0] + box[2]) // 2, box[3] + 4), ((box[0] + box[2]) // 2, note_y - 2)], fill=TEAL, width=3)

    constraints = [("背景残雾", "远景雾是否下降"), ("前景外观", "亮度与颜色是否自然"), ("伪影抑制", "有无偏色、噪声或过处理")]
    eval_box = boxes[3]
    eval_cx = (eval_box[0] + eval_box[2]) // 2
    draw.line([(eval_cx, eval_box[3] + 4), (eval_cx, 430)], fill=TEAL, width=3)

    chip_w, chip_h, chip_gap = 360, 124, 48
    chip_total = len(constraints) * chip_w + (len(constraints) - 1) * chip_gap
    chip_x = (w - chip_total) // 2
    chip_y = 460
    chips = []
    for title, hint in constraints:
        rounded(draw, (chip_x, chip_y, chip_x + chip_w, chip_y + chip_h), WHITE, TEAL, width=2, radius=16)
        draw_centered(draw, (chip_x, chip_y + 16, chip_x + chip_w, chip_y + 62), title, font(FONT_BOLD, 26), TEAL)
        draw_centered(draw, (chip_x, chip_y + 60, chip_x + chip_w, chip_y + 108), hint, font(FONT_REG, 20), MUTED)
        chips.append((chip_x, chip_y, chip_x + chip_w, chip_y + chip_h))
        chip_x += chip_w + chip_gap

    left_cx = (chips[0][0] + chips[0][2]) // 2
    right_cx = (chips[-1][0] + chips[-1][2]) // 2
    draw.line([(left_cx, 430), (right_cx, 430)], fill=TEAL, width=3)
    for chip in chips:
        cx = (chip[0] + chip[2]) // 2
        arrow(draw, (cx, 430), (cx, chip[1] - 6))

    draw.text(
        (36, h - 52),
        "浅青模块是 AURA 的核心步骤。复现原版和增强版都进入评估，输出该场景保留的一张结果。",
        font=font(FONT_REG, 20),
        fill=MUTED,
    )
    canvas.save(OUT / "fig_pipeline.png", dpi=(140, 140))
    print("wrote fig_pipeline.png", canvas.size)


def make_dataset() -> None:
    cols, cell_w, cell_h, gap = 4, 340, 214, 14
    label_h = 46
    width = 28 + cols * cell_w + (cols - 1) * gap + 28
    rows = (len(DATASET) + cols - 1) // cols
    height = 86 + rows * (cell_h + label_h + gap)
    canvas = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 22), "17 张测试图像", font=font(FONT_BOLD, 30), fill=INK)
    draw.text((28, 60), "按林地、建筑、天空、浓雾和其他分组。指定样例为左上角长椅图。", font=font(FONT_REG, 20), fill=MUTED)
    for i, (stem, short, group) in enumerate(DATASET):
        r, c = divmod(i, cols)
        x = 28 + c * (cell_w + gap)
        y = 96 + r * (cell_h + label_h + gap)
        im = trim_letterbox(stem, load_rgb(find_input(stem)))
        paste_panel(canvas, draw, im, x, y, cell_w, cell_h, highlight=(stem == "foggy_bench"))
        color = GROUP_COLOR[group]
        rounded(draw, (x, y + cell_h + 8, x + 78, y + cell_h + 36), (*color, ), radius=8)
        # rounded fill needs RGB; redraw chip
        draw.rounded_rectangle((x, y + cell_h + 8, x + 78, y + cell_h + 36), radius=8, fill=color)
        draw_centered(draw, (x, y + cell_h + 8, x + 78, y + cell_h + 36), group, font(FONT_BOLD, 16), WHITE)
        draw.text((x + 88, y + cell_h + 10), short, font=font(FONT_BOLD, 18), fill=INK)
    canvas.save(OUT / "fig_dataset.png", dpi=(300, 300))
    print("wrote fig_dataset.png", canvas.size)


def annotate_bench(draw, name, x, y, w, h, row_label) -> None:
    if name != "Original":
        return
    callout(draw, (x + int(w * 0.58), y + int(h * 0.30)), "背景雾", (x + w - 108, y + 12))
    callout(draw, (x + int(w * 0.46), y + int(h * 0.68)), "前景长椅", (x + w - 128, y + h - 44))


def make_failures() -> None:
    scenes = [
        ("fishers", "渔船 fishers", "残雾与色斑", (0.50, 0.42)),
        ("trees", "树林 trees", "道路中央残雾", (0.48, 0.46)),
        ("marin-headlands-bridge", "金门桥 marin", "亮部接近过曝", (0.62, 0.28)),
        ("foggy_morning_bills", "广告牌 bills", "远景雾未去净", (0.78, 0.42)),
    ]
    cols, cell_w, gap = 2, 520, 16
    header_h, caption_h, title_h = 42, 40, 78
    cell_h = int(round(cell_w * 0.68))
    width = 28 + cols * cell_w + (cols - 1) * gap + 28
    rows = 2
    height = title_h + rows * (header_h + cell_h + caption_h + gap) + 16
    canvas = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.text((28, 18), "AURA 仍有不足的结果", font=font(FONT_BOLD, 30), fill=INK)
    draw.text((28, 54), "只列出本组主方法输出，并标出残雾、色斑或亮部问题。", font=font(FONT_REG, 20), fill=MUTED)
    for i, (stem, title, note, tip) in enumerate(scenes):
        r, c = divmod(i, cols)
        x = 28 + c * (cell_w + gap)
        y = title_h + r * (header_h + cell_h + caption_h + gap)
        header_bar(draw, x, y, cell_w, header_h - 6, "DL-Select", highlight=True)
        im = method_image(stem, "DL-Select")
        paste_panel(canvas, draw, im, x, y + header_h, cell_w, cell_h, highlight=True)
        callout(
            draw,
            (x + int(cell_w * tip[0]), y + header_h + int(cell_h * tip[1])),
            note,
            (x + 12, y + header_h + 12),
        )
        draw.text((x, y + header_h + cell_h + 8), title, font=font(FONT_BOLD, 18), fill=INK)
    canvas.save(OUT / "fig_failures.png", dpi=(300, 300))
    print("wrote fig_failures.png", canvas.size)


def mean_csv(path: Path, methods: list[str], keys: list[str]) -> dict[str, dict[str, float]]:
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["method"] not in methods:
                continue
            for key in keys:
                acc[row["method"]][key].append(float(row[key]))
    out = {}
    for method in methods:
        n = len(acc[method][keys[0]])
        out[method] = {key: sum(acc[method][key]) / n for key in keys}
        out[method]["n"] = n
    return out


def style_axes(ax) -> None:
    ax.set_facecolor("#fbfaf8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c5c9d0")
    ax.spines["bottom"].set_color("#c5c9d0")
    ax.grid(axis="y", color="#e4e0da", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, labelsize=10, colors="#3a4148")


def highlight_bar(ax, index: int) -> None:
    ax.axvspan(index - 0.42, index + 0.42, color="#e5f4ef", zorder=0)


def make_charts() -> None:
    summary = json.loads((ROOT / "results" / "metrics" / "all_methods.json").read_text(encoding="utf-8"))
    means = summary["means"]
    ml = json.loads((ROOT / "results" / "metrics" / "dl_select.json").read_text(encoding="utf-8"))
    ipc = mean_csv(ROOT / "results" / "metrics" / "ipc.csv",
                   ["Original", "DCP", "AOD-Net", "DehazeFormer", "IPC-Original"],
                   ["haze_density", "brightness", "contrast", "laplacian_var", "saturation"])
    hf = mean_csv(ROOT / "results" / "metrics" / "hazeflow.csv",
                  ["original", "dcp", "aodnet", "dehazeformer", "hazeflow"],
                  ["brightness", "contrast", "lap_var", "saturation", "fade"])
    plt.rcParams.update({
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "#f7f5f2",
        "savefig.facecolor": "#f7f5f2",
    })

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.15), constrained_layout=True)
    labels = ["原图", "FR-DCP", "DehazeFormer", "IPC-Dehaze", "HazeFlow", "AURA"]
    colors = ["#c5c1ba", "#b7c7b0", "#c3b4d8", "#8fbfa4", "#e0a39a", "#7dbeae"]
    keys = ["Original", "FR-DCP", "DehazeFormer", "IPC-Original", "HazeFlow", "DL-Select"]
    series = [
        ("透射率雾密度 $1-\\bar{t}$", [means[k]["fade"] for k in keys], "越低表示透射率越高"),
        ("平均亮度", [means[k]["brightness"] for k in keys], "0–255"),
        ("平均饱和度", [means[k]["saturation"] for k in keys], "HSV 的 S 通道均值"),
    ]
    for ax, (title, values, ylabel) in zip(axes, series):
        highlight_bar(ax, 5)
        bars = ax.bar(labels, values, color=colors, width=0.66, zorder=2)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="x", labelrotation=32)
        style_axes(ax)
        ax.set_title(title, fontsize=12, pad=8, color="#243038")
        ax.set_ylabel(ylabel, fontsize=9)
        ymax = max(values) * 1.2
        ax.set_ylim(0, ymax)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + ymax * 0.02,
                    f"{value:.3f}" if value < 2 else f"{value:.1f}",
                    ha="center", va="bottom", fontsize=9, color="#243038")
    fig.savefig(OUT / "fig_ml_metrics.pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT / "fig_ml_metrics.png", dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    names = list(summary["per_image"])
    short = {
        "Foggy_Day_in_Brussels_by_BenHeine": "Brussels",
        "marin-headlands-bridge": "marin",
        "meadows-foggy-smokey-sunbeams": "meadows",
        "foggy-school-morning": "school",
        "foggy_morning_bills": "bills",
        "foggy-forest": "forest",
        "foggy_oaks": "oaks",
        "foggy_bench": "bench",
        "foggyHouse": "house",
        "tiananmen1": "tiananmen",
        "trees_foggy": "trees_fog",
    }
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11.4, 4.2), constrained_layout=True)
    ax.plot(x, [summary["per_image"][name]["Original"]["brightness"] for name in names], marker="o", color="#b0aaa2", label="原图", linewidth=1.6)
    ax.plot(x, [summary["per_image"][name]["FR-DCP"]["brightness"] for name in names], marker="s", color="#7f9fbe", label="FR-DCP · 机器学习", linewidth=1.6)
    ax.plot(x, [summary["per_image"][name]["DehazeFormer"]["brightness"] for name in names], marker="^", color="#9b86b8", label="DehazeFormer", linewidth=1.4)
    ax.plot(x, [summary["per_image"][name]["IPC-Original"]["brightness"] for name in names], marker="v", color="#5f9d78", label="IPC-Dehaze", linewidth=1.4)
    ax.plot(x, [summary["per_image"][name]["HazeFlow"]["brightness"] for name in names], marker="P", color="#c47b72", label="HazeFlow", linewidth=1.4)
    ax.plot(x, [summary["per_image"][name]["DL-Select"]["brightness"] for name in names], marker="D", color="#1c7a6c", label="AURA · 本组", linewidth=2.2)
    style_axes(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([short.get(n, n) for n in names], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("平均亮度")
    ax.set_ylim(0, 240)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8)
    ax.set_title("17 张测试图像的平均亮度", fontsize=12, color="#243038")
    fig.savefig(OUT / "fig_ml_brightness.pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT / "fig_ml_brightness.png", dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def make_cap_chart() -> None:
    summary = json.loads((ROOT / "results" / "metrics" / "all_methods.json").read_text(encoding="utf-8"))
    means = summary["means"]
    keys = ["Original", "FR-DCP", "CAP", "FR-DCP+CAP"]
    labels = ["原图", "FR-DCP", "CAP", "FR-DCP+CAP"]
    colors = ["#c5c1ba", "#8fbfa4", "#c3b4d8", "#e0a39a"]
    x = np.arange(len(keys))

    plt.rcParams.update({
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "#f7f5f2",
        "savefig.facecolor": "#f7f5f2",
    })
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.15), constrained_layout=True)

    ax = axes[0]
    width = 0.34
    dark = [means[k]["haze"] for k in keys]
    fade = [means[k]["fade"] for k in keys]
    ax.bar(x - width / 2, dark, width, color="#7f9fbe", label="暗通道雾密度", zorder=2)
    ax.bar(x + width / 2, fade, width, color="#1c7a6c", label="透射率雾密度", zorder=2)
    for values, offset in ((dark, -width / 2), (fade, width / 2)):
        for idx, value in enumerate(values):
            ax.text(
                x[idx] + offset,
                value + 0.012,
                f"{value:.3f}",
                ha="right" if offset < 0 else "left",
                va="bottom",
                fontsize=8,
            )
    ax.set_title("雾密度（越低越好）", fontsize=12, pad=8, color="#243038")
    ax.set_ylabel("指标值", fontsize=9)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    brightness = [means[k]["brightness"] for k in keys]
    saturation = [means[k]["saturation"] for k in keys]
    ax.bar(x - width / 2, brightness, width, color="#e6b85c", label="亮度", zorder=2)
    ax.bar(x + width / 2, saturation, width, color="#8b82c4", label="饱和度", zorder=2)
    for values, offset in ((brightness, -width / 2), (saturation, width / 2)):
        for idx, value in enumerate(values):
            ax.text(x[idx] + offset, value + 2.0, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_title("亮度与饱和度", fontsize=12, pad=8, color="#243038")
    ax.set_ylabel("0–255", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylim(0, max(brightness + saturation) * 1.2)

    ax = axes[2]
    sharpness = [means[k]["sharpness"] for k in keys]
    bars = ax.bar(x, sharpness, width=0.62, color=colors, zorder=2)
    for bar, value in zip(bars, sharpness):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 18, f"{value:.0f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_title("平均锐度", fontsize=12, pad=8, color="#243038")
    ax.set_ylabel("拉普拉斯方差", fontsize=9)
    ax.set_ylim(0, max(sharpness) * 1.2)

    for ax in axes:
        style_axes(ax)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, rotation=24, ha="right")
    fig.savefig(OUT / "fig_cap_comparison.pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT / "fig_cap_comparison.png", dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_dataset()
    make_pipeline()

    compose_grid(
        [
            ("传统增强", [(m, method_image("foggy_bench", m)) for m in ["Original", "CLAHE", "MSR"]]),
            ("机器学习与本组主方法", [(m, method_image("foggy_bench", m)) for m in ["DCP", "FR-DCP", "DL-Select"]]),
        ],
        OUT / "fig_bench.png",
        cell_w=460,
        annotate=annotate_bench,
    )

    case_methods = ["Original", "FR-DCP", "DL-Select"]
    compose_grid(
        [(SCENES[stem], [(m, method_image(stem, m)) for m in case_methods])
         for stem in ["foggy-forest", "Haze", "foggyHouse"]],
        OUT / "fig_scenes_a.png",
        cell_w=400,
    )
    compose_grid(
        [(SCENES[stem], [(m, method_image(stem, m)) for m in case_methods])
         for stem in ["marin-headlands-bridge", "tiananmen1", "fishers"]],
        OUT / "fig_scenes_b.png",
        cell_w=400,
    )
    make_failures()
    make_charts()
    make_cap_chart()


if __name__ == "__main__":
    main()
