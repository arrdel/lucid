"""Overview figure: rollout, one denoising step, state-level credit, learned stopping.

Writes figures/cdr_architecture.svg. Render with scripts/figures/render.sh.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

W, H = 1500, 884
FONT = "Liberation Sans, Arial, Helvetica, sans-serif"

INK = "#1f2328"
MUTED = "#57606a"
GRAY = "#8c939d"
GRAY_FILL = "#f3f4f6"
GRAY_TILE = "#c9ced6"
BLUE = "#2f6fae"
BLUE_FILL = "#e8f0f9"
BLUE_MID = "#8fb3dc"
GREEN = "#2e8b57"
GREEN_FILL = "#e8f5ee"
ORANGE = "#d4761c"
ORANGE_FILL = "#fdf2e6"
ORANGE_MID = "#f0b67a"

GREEK = set("θγβσλμπρφετ")
UPRIGHT = {"cos", "log", "KL", "mean", "ans", "ground", "struct", "comp", "ref", "old",
           "den", "stop", "exp", "clip", "N", "I", "D", "E", "V", "R", "C"}

out: list[str] = []


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _runs(text: str) -> list[tuple[str, bool]]:
    """Split into (chunk, italic). Single letters and Greek are italic variables."""
    runs: list[tuple[str, bool]] = []
    for token in re.findall(r"\([a-e]\)|[A-Za-z]+|[θγβσλμπρφετ]|[^A-Za-zθγβσλμπρφετ(]+|\(", text):
        italic = (len(token) == 1 and (token.isalpha() or token in GREEK)) and token not in UPRIGHT
        runs.append((token, italic))
    return runs


def _parse(text: str) -> list[tuple[str, int]]:
    """Split on _{..} and ^{..}. Level 0 is baseline, -1 subscript, +1 superscript."""
    parts: list[tuple[str, int]] = []
    i = 0
    buf = ""
    while i < len(text):
        ch = text[i]
        if ch in "_^" and i + 1 < len(text):
            level = -1 if ch == "_" else 1
            if text[i + 1] == "{":
                depth, j = 1, i + 2
                while j < len(text) and depth:
                    depth += {"{": 1, "}": -1}.get(text[j], 0)
                    j += 1
                inner, i = text[i + 2 : j - 1], j
            else:
                inner, i = text[i + 1], i + 2
            if buf:
                parts.append((buf, 0))
                buf = ""
            parts.append((inner, level))
            continue
        buf += ch
        i += 1
    if buf:
        parts.append((buf, 0))
    return parts


def text(x, y, s, size=14, anchor="start", fill=INK, weight=400, math=True, italic=False):
    spans = []
    level_now = 0
    for chunk, level in _parse(s) if math else [(s, 0)]:
        fs = size if level == 0 else round(size * 0.72, 1)
        shift = {0: 0, -1: round(size * 0.28), 1: -round(size * 0.38)}[level]
        dy = shift - {0: 0, -1: round(size * 0.28), 1: -round(size * 0.38)}[level_now]
        level_now = level
        first = True
        for run, it in _runs(chunk) if math else [(chunk, italic)]:
            style = ' font-style="italic"' if (it or italic) else ""
            dy_attr = f' dy="{dy}"' if first and dy else ""
            spans.append(f'<tspan font-size="{fs}"{style}{dy_attr}>{esc(run)}</tspan>')
            first = False
    out.append(
        f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{"".join(spans)}</text>'
    )


def lines(x, y, rows, size=13, gap=None, **kw):
    gap = gap or round(size * 1.3)
    for i, row in enumerate(rows):
        text(x, y + i * gap, row, size=size, **kw)


def rect(x, y, w, h, stroke=GRAY, fill="none", rx=8, sw=1.2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}"{d}/>'
    )


def arrow(points, color=GRAY, dash=None, sw=1.4):
    d = "M" + " L".join(f"{px},{py}" for px, py in points)
    marker = {GRAY: "a-gray", ORANGE: "a-orange", BLUE: "a-blue", GREEN: "a-green", INK: "a-ink"}[color]
    da = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{da} '
        f'marker-end="url(#{marker})"/>'
    )


def line(points, color=GRAY, dash=None, sw=1.4):
    d = "M" + " L".join(f"{px},{py}" for px, py in points)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{da}/>')


def diamond(cx, cy, r, stroke=ORANGE, fill=ORANGE_FILL):
    pts = f"{cx},{cy - r} {cx + r},{cy} {cx},{cy + r} {cx - r},{cy}"
    out.append(f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')


def panel(x, y, w, h, label, title, stroke=GRAY, sw=1.2, fill="#ffffff"):
    rect(x, y, w, h, stroke=stroke, fill=fill, rx=12, sw=sw)
    text(x + 16, y + 28, f"({label})", size=17, weight=700, math=False,
         fill=ORANGE if stroke == ORANGE else INK)
    text(x + 46, y + 28, title, size=17, weight=700,
         fill=ORANGE if stroke == ORANGE else INK)


def latent_tile(x, y, size, noise, seed):
    """4x4 latent. noise = 1 is pure Gaussian speckle, 0 is the clean pattern."""
    rng = random.Random(seed)
    clean = [0.25, 0.85, 0.55, 0.15, 0.7, 0.35, 0.95, 0.5, 0.1, 0.6, 0.3, 0.8, 0.45, 0.2, 0.75, 0.9]
    cell = (size - 2) / 4
    rect(x, y, size, size, stroke=BLUE if noise < 1 else GRAY, fill="#ffffff", rx=4, sw=1.2)
    for i in range(16):
        r, c = divmod(i, 4)
        level = (1 - noise) * clean[i] + noise * rng.random()
        if noise >= 1:
            g = int(150 + 95 * level)
            color = f"rgb({g},{g},{g + 4 if g < 251 else 255})"
        else:
            base = (232, 240, 249)
            deep = (47, 111, 174)
            mix = level * (1 - 0.5 * noise)
            color = "rgb({},{},{})".format(*[int(b + (d - b) * mix) for b, d in zip(base, deep)])
        out.append(
            f'<rect x="{x + 1 + c * cell:.1f}" y="{y + 1 + r * cell:.1f}" width="{cell - 0.6:.1f}" '
            f'height="{cell - 0.6:.1f}" fill="{color}"/>'
        )


def token_grid(x, y, n_rows, n_cols, cell, seed, fill_lo=196, fill_hi=232):
    rng = random.Random(seed)
    for r in range(n_rows):
        for c in range(n_cols):
            g = rng.randint(fill_lo, fill_hi)
            out.append(
                f'<rect x="{x + c * (cell + 1.5):.1f}" y="{y + r * (cell + 1.5):.1f}" width="{cell}" '
                f'height="{cell}" rx="1.5" fill="rgb({g},{g + 2},{g + 6})" stroke="{GRAY}" stroke-width="0.5"/>'
            )


def chip(x, y, w, h, label, stroke, fill, size=14, anchor_mid=True):
    rect(x, y, w, h, stroke=stroke, fill=fill, rx=6, sw=1.2)
    if anchor_mid:
        text(x + w / 2, y + h / 2 + size * 0.36, label, size=size, anchor="middle")
    else:
        text(x + 10, y + h / 2 + size * 0.36, label, size=size)


def defs():
    out.append("<defs>")
    for name, color in (("a-gray", GRAY), ("a-orange", ORANGE), ("a-blue", BLUE),
                        ("a-green", GREEN), ("a-ink", INK)):
        out.append(
            f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            f'fill="{color}"/></marker>'
        )
    out.append("</defs>")


def header():
    text(16, 38, "CDR: continuous diffusion reasoning with state-level credit and learned compute",
         size=24, weight=700, math=False)
    text(16, 62, "Credit each reasoning state by what was measured at that state, and learn both when to stop "
         "thinking and when to stop denoising.", size=15, fill=MUTED, math=False)
    lx, ly = 1068, 14
    items = [
        (GRAY, GRAY_FILL, "frozen encoder or input"),
        (BLUE, BLUE_FILL, "learned module or latent"),
        (GREEN, GREEN_FILL, "measurement (reward)"),
        (ORANGE, ORANGE_FILL, "new in CDR"),
    ]
    for i, (s, f, lab) in enumerate(items):
        col, row = divmod(i, 2)
        cx, cy = lx + col * 214, ly + row * 22
        rect(cx, cy, 16, 14, stroke=s, fill=f, rx=3)
        text(cx + 24, cy + 12, lab, size=13, math=False)
    ay = ly + 44 + 6
    arrow([(lx, ay), (lx + 34, ay)], color=INK)
    text(lx + 42, ay + 4, "forward (inference and training)", size=13, math=False)
    arrow([(lx + 250, ay), (lx + 284, ay)], color=ORANGE, dash="5,3")
    text(lx + 292, ay + 4, "training only", size=13, math=False)


def panel_problem(x0=16, y0=78, w=274, h=404):
    panel(x0, y0, w, h, "a", "What baselines leave out")
    x = x0 + 18
    text(x, y0 + 60, "Which state earned the reward?", size=15, weight=700, math=False)
    for i in range(3):
        tx = x + 8 + i * 58
        latent_tile(tx, y0 + 98, 36, 0.0, seed=10 + i)
        text(tx + 18, y0 + 150, f"z^{{({i + 1})}}", size=14, anchor="middle")
        chip(tx + 2, y0 + 72, 32, 20, "Â", GRAY, GRAY_FILL, size=13)
        if i < 2:
            arrow([(tx + 38, y0 + 116), (tx + 56, y0 + 116)], color=INK)
    arrow([(x + 8 + 2 * 58 + 38, y0 + 116), (x + 196, y0 + 116)], color=INK)
    rect(x + 198, y0 + 102, 44, 28, stroke=GRAY, fill=GRAY_FILL, rx=6)
    text(x + 220, y0 + 121, "R_{ans}", size=14, anchor="middle")
    lines(x, y0 + 176, [
        "LaDi-RL copies one outcome advantage",
        "Â onto every state and denoising step.",
        "A useful state and a wasted one get",
        "the same gradient.",
    ], size=13, fill=MUTED, math=False)
    line([(x, y0 + 236), (x0 + w - 18, y0 + 236)], color=GRAY_TILE, sw=1)
    text(x, y0 + 262, "Every question pays the full budget", size=14, weight=700, math=False)
    gx, gy, cell = x + 8, y0 + 276, 13
    for k in range(3):
        for t in range(4):
            rect(gx + t * (cell + 2), gy + k * (cell + 2), cell, cell, stroke=GRAY, fill=GRAY_TILE, rx=2, sw=0.8)
    text(gx + 4 * (cell + 2) + 8, gy + 18, "K states × (1 + T) cells,", size=13, fill=MUTED)
    text(gx + 4 * (cell + 2) + 8, gy + 36, "fixed before the question", size=13, math=False, fill=MUTED)
    lines(x, y0 + 342, [
        "Uni-LaDiR picks the number of blocks",
        "by supervision; routing stops a frozen",
        "sampler. Neither learns both stops",
        "from one reward.",
    ], size=13, fill=MUTED, math=False)


def panel_rollout(x0=302, y0=78, w=870, h=404):
    panel(x0, y0, w, h, "b", "Rollout: K reasoning states, each sampled by T_{k} denoising steps")
    ix, iy = x0 + 14, y0 + 72
    rect(ix, iy, 96, 74, stroke=GRAY, fill=GRAY_FILL, rx=6)
    out.append(f'<circle cx="{ix + 24}" cy="{iy + 44}" r="11" fill="#d0574a" stroke="{GRAY}" stroke-width="0.8"/>')
    out.append(f'<rect x="{ix + 44}" y="{iy + 24}" width="20" height="20" fill="#4a7fc1" stroke="{GRAY}" stroke-width="0.8"/>')
    out.append(f'<polygon points="{ix + 72},{iy + 58} {ix + 86},{iy + 58} {ix + 79},{iy + 45}" fill="#c9a227" stroke="{GRAY}" stroke-width="0.8"/>')
    text(ix + 48, iy + 92, "image", size=13, anchor="middle", math=False, fill=MUTED)
    qy = iy + 108
    rect(ix, qy, 96, 70, stroke=GRAY, fill=GRAY_FILL, rx=6)
    lines(ix + 8, qy + 20, ["Is the red", "object left of", "the blue one?"], size=13, math=False)
    text(ix + 48, qy + 88, "question", size=13, anchor="middle", math=False, fill=MUTED)
    ex = ix + 116
    arrow([(ix + 96, iy + 37), (ex - 2, iy + 37)], color=INK)
    arrow([(ix + 96, qy + 35), (ex - 2, qy + 35)], color=INK)
    rect(ex, iy - 4, 56, 186, stroke=GRAY, fill=GRAY_FILL, rx=8)
    text(ex + 28, iy + 80, "E", size=18, anchor="middle")
    lines(ex + 28, iy + 102, ["frozen", "encoder"], size=12, anchor="middle", math=False, fill=MUTED)
    tx = ex + 74
    arrow([(ex + 56, iy + 37), (tx - 4, iy + 37)], color=INK)
    token_grid(tx, iy + 6, 6, 6, 9, seed=3)
    text(tx + 31, iy + 88, "scene tokens S", size=13, anchor="middle")
    arrow([(ex + 56, qy + 35), (tx - 4, qy + 35)], color=INK)
    token_grid(tx, qy + 30, 1, 6, 9, seed=5)
    text(tx + 31, qy + 60, "question h", size=13, anchor="middle")
    bus_y = y0 + 56
    bx = tx + 84
    line([(tx + 64, iy + 37), (bx, iy + 37), (bx, bus_y)], color=GRAY)
    line([(tx + 64, qy + 35), (bx, qy + 35), (bx, iy + 37)], color=GRAY)

    sx, sy, sw_, sh = x0 + 302, y0 + 74, 284, 212
    cy = sy + 72
    fx = sx + 70
    s2x = sx + sw_ + 76
    line([(bx, bus_y), (s2x + 40, bus_y)], color=GRAY)
    text(fx + 40, bus_y - 6, "S, h and prefix p_{k} condition every denoising step", size=13, fill=MUTED)

    rect(sx, sy, sw_, sh, stroke=BLUE, fill="#ffffff", rx=10, sw=1.2)
    text(sx + 12, sy + 22, "reasoning state k = 1", size=14, weight=700, fill=BLUE)
    latent_tile(sx + 14, cy - 18, 36, 1.0, seed=21)
    text(sx + 32, cy + 34, "z_{T}", size=14, anchor="middle")
    arrow([(sx + 50, cy), (fx - 2, cy)], color=INK)
    rect(fx, cy - 17, 44, 34, stroke=BLUE, fill=BLUE_FILL, rx=6)
    text(fx + 22, cy + 5, "f_{θ}", size=15, anchor="middle")
    arrow([(fx + 22, bus_y), (fx + 22, cy - 19)], color=GRAY)
    zx = fx + 62
    arrow([(fx + 44, cy), (zx - 2, cy)], color=INK)
    latent_tile(zx, cy - 18, 36, 0.55, seed=22)
    text(zx + 18, cy + 34, "z_{T−1}", size=14, anchor="middle")
    text(zx + 56, cy + 5, "···", size=18, anchor="middle", math=False)
    arrow([(zx + 70, cy), (zx + 90, cy)], color=INK)
    cx_ = zx + 92
    latent_tile(cx_, cy - 18, 36, 0.0, seed=23)
    text(cx_ + 18, cy + 34, "z^{(1)}", size=14, anchor="middle")
    text(cx_ + 18, cy - 26, "commit", size=12, anchor="middle", math=False, fill=MUTED)
    dx, dy_ = zx + 18, cy + 78
    diamond(dx, dy_, 15)
    text(dx, dy_ + 5, "?", size=14, anchor="middle", math=False, fill=ORANGE)
    arrow([(dx, dy_ - 15), (dx, cy + 42)], color=ORANGE)
    lines(sx + 14, dy_ - 4, ["π_{den}: halt the", "inner SDE now?"], size=13, fill=ORANGE)
    lines(dx + 24, dy_ - 4, ["yes: commit the", "current latent"], size=12, fill=MUTED, math=False)
    text(sx + 14, sy + sh - 14, "each z_{t} → z_{t−1} is one step of (c)", size=13, fill=MUTED)

    rx_, ry = sx + sw_ + 34, cy
    arrow([(cx_ + 36, cy), (rx_ - 19, cy)], color=INK)
    diamond(rx_, ry, 17)
    text(rx_, ry + 5, "?", size=14, anchor="middle", math=False, fill=ORANGE)
    text(rx_, ry - 26, "π_{stop}", size=14, anchor="middle", fill=ORANGE)
    lines(rx_, ry + 36, ["add another", "state?"], size=12, anchor="middle", fill=ORANGE, math=False)

    s2y = sy + 24
    arrow([(rx_ + 17, ry), (s2x - 2, ry)], color=INK)
    text(rx_ + 28, ry - 6, "no", size=12, anchor="middle", math=False, fill=MUTED)
    rect(s2x, s2y, 80, 126, stroke=BLUE, fill="#ffffff", rx=10)
    text(s2x + 40, s2y + 18, "k = 2", size=13, anchor="middle", weight=700, fill=BLUE)
    latent_tile(s2x + 29, s2y + 26, 22, 1.0, seed=31)
    arrow([(s2x + 40, s2y + 49), (s2x + 40, s2y + 72)], color=INK)
    text(s2x + 62, s2y + 66, "×T_{2}", size=12, anchor="middle")
    latent_tile(s2x + 27, s2y + 74, 26, 0.0, seed=32)
    text(s2x + 40, s2y + 118, "z^{(2)}", size=13, anchor="middle")
    arrow([(s2x + 40, bus_y), (s2x + 40, s2y - 2)], color=GRAY)
    arrow([(s2x + 80, ry), (s2x + 90, ry)], color=INK)
    text(s2x + 103, ry + 5, "···", size=18, anchor="middle", math=False)
    kx = s2x + 128
    arrow([(s2x + 116, ry), (kx - 2, ry)], color=INK)
    latent_tile(kx, ry - 18, 36, 0.0, seed=41)
    text(kx + 18, ry + 34, "z^{(K)}", size=14, anchor="middle")

    dcx, dcy = rx_ + 26, y0 + 312
    dw = kx + 36 - dcx
    rect(dcx, dcy, dw, 40, stroke=BLUE, fill=BLUE_FILL, rx=8)
    text(dcx + dw / 2, dcy + 25, "decoder D(h, z^{(1:k)})", size=14, anchor="middle")
    arrow([(kx + 18, ry + 42), (kx + 18, dcy - 2)], color=INK)
    arrow([(rx_, ry + 60), (rx_, dcy + 20), (dcx - 2, dcy + 20)], color=INK)
    text(rx_ + 8, ry + 92, "yes: stop", size=12, math=False, fill=MUTED)
    oy = dcy + 54
    arrow([(dcx + dw / 2, dcy + 40), (dcx + dw / 2, oy - 2)], color=INK)
    rect(dcx + dw / 2 - 30, oy, 60, 26, stroke=INK, fill="#ffffff", rx=13)
    text(dcx + dw / 2, oy + 18, "ŷ", size=15, anchor="middle")

    nx, ny = x0 + 14, y0 + 318
    rect(nx, ny, 262, 74, stroke=GRAY_TILE, fill="#ffffff", rx=8)
    lines(nx + 12, ny + 22, [
        "k counts reasoning states (credited).",
        "t counts denoising steps inside one",
        "state (how that state is sampled).",
    ], size=13)
    lines(sx, y0 + 330, [
        "prefix p_{k} = mean(z^{(1:k−1)}) carries earlier",
        "states into every step of state k",
    ], size=13, fill=MUTED)


def panel_step(x0=1184, y0=78, w=300, h=404):
    panel(x0, y0, w, h, "c", "One denoising step f_θ")
    cx = x0 + w / 2
    ins = ["z_{t}", "t", "h", "p_{k}"]
    for i, lab in enumerate(ins):
        bx = x0 + 28 + i * 62
        chip(bx, y0 + 46, 48, 26, lab, BLUE if i == 0 else GRAY, BLUE_FILL if i == 0 else GRAY_FILL, size=14)
        arrow([(bx + 24, y0 + 72), (bx + 24, y0 + 88)], color=INK)
    boxes = [
        (y0 + 90, 36, ["embed each input and sum"], None),
        (y0 + 144, 50, ["cross-attend to scene tokens S"], "binding task: hard read of one object"),
        (y0 + 212, 36, ["linear head → clean estimate ẑ"], None),
        (y0 + 266, 50, ["μ_{θ} = (1 − β_{t}) z_{t} + β_{t} ẑ"], "β_{t} = t / 2T"),
        (y0 + 334, 50, ["z_{t−1} = μ_{θ} + σ_{t} ε,  ε ~ N(0, I)"], "σ_{t} = σ t / T"),
    ]
    prev = None
    for by, bh, rows, sub in boxes:
        rect(x0 + 18, by, w - 36, bh, stroke=BLUE, fill=BLUE_FILL, rx=7)
        ty = by + (18 if sub else bh / 2 + 5)
        text(cx, ty + (4 if sub else 0), rows[0], size=14, anchor="middle")
        if sub:
            text(cx, by + bh - 9, sub, size=12, anchor="middle", fill=MUTED)
        if prev is not None:
            arrow([(cx, prev), (cx, by - 2)], color=INK)
        prev = by + bh
    text(cx, y0 + 396, "Gaussian step: exact log-density for PPO", size=12,
         anchor="middle", fill=MUTED, math=False)


def panel_compute(x0=16, y0=512, w=474, h=356):
    panel(x0, y0, w, h, "e", "Learned compute: two stop actions", stroke=ORANGE, sw=2.0)
    cards = [
        ("π_{stop}", "add another state?", ["reads h, mean z^{(1:k)}, k", "Bernoulli before state k+1"]),
        ("π_{den}", "keep denoising?", ["reads z_{t}, t, h, p_{k}", "Bernoulli after ≥ 1 step"]),
    ]
    for i, (name, q, rows) in enumerate(cards):
        cx = x0 + 18 + i * 222
        rect(cx, y0 + 46, 210, 96, stroke=ORANGE, fill=ORANGE_FILL, rx=8)
        diamond(cx + 22, y0 + 70, 11)
        text(cx + 42, y0 + 75, name, size=15)
        text(cx + 42 + (52 if i == 0 else 42), y0 + 75, q, size=13, math=False)
        lines(cx + 14, y0 + 102, rows, size=13, fill=MUTED)
    gy = y0 + 182
    text(x0 + 18, gy - 14, "Compute per question (illustrative): row k has 1 + T_{k} cells", size=13, fill=MUTED)
    cell = 15
    grids = [
        ("fixed budget", [4, 4, 4], GRAY_TILE, GRAY),
        ("learned, one state", [4, 0, 0], ORANGE_MID, ORANGE),
        ("learned, early halt", [2, 4, 0], ORANGE_MID, ORANGE),
    ]
    for gi, (lab, filled, f, s) in enumerate(grids):
        gx = x0 + 30 + gi * 150
        for k in range(3):
            for t in range(4):
                on = t < filled[k]
                rect(gx + t * (cell + 2), gy + k * (cell + 2), cell, cell, stroke=s if on else GRAY_TILE,
                     fill=f if on else "#ffffff", rx=2, sw=0.8)
        cost = sum(filled)
        text(gx + 80, gy + 18, f"C = {cost}", size=13)
        text(gx, gy + 70, lab, size=13, math=False, fill=MUTED)
    lines(x0 + 18, y0 + 284, [
        "C(τ) = Σ_{k} (1 + T_{k}).  The penalty −λ_{c}(1 + T_{k}) enters r_{k} in (d).",
        "Stop log-probabilities are part of log ρ_{θ}(k), so the same A_{k}",
        "trains f_{θ}, π_{stop} and π_{den}.",
    ], size=13)
    lines(x0 + 18, y0 + 342, [
        "Compute becomes a per-question decision learned from the reward.",
    ], size=13, weight=700, math=False)


def panel_credit(x0=502, y0=512, w=982, h=356):
    panel(x0, y0, w, h, "d", "State-level credit (training only)", stroke=ORANGE, sw=2.0)
    # rollouts
    c1 = x0 + 18
    text(c1, y0 + 60, "G rollouts of one", size=14, weight=700, math=False)
    text(c1, y0 + 78, "question", size=14, weight=700, math=False)
    lengths = [3, 1, 2, 1]
    for r, n in enumerate(lengths):
        for k in range(n):
            latent_tile(c1 + k * 28, y0 + 96 + r * 34, 24, 0.0, seed=60 + r * 3 + k)
    lines(c1, y0 + 254, ["lengths differ", "because π_{stop}", "is sampled"], size=13, fill=MUTED)
    lines(c1, y0 + 312, ["no gradient here;", "(z_{t}, z_{t−1}) stored"], size=12, fill=MUTED)

    # measurements
    c2 = x0 + 150
    rect(c2, y0 + 44, 300, 300, stroke=GREEN, fill=GREEN_FILL, rx=10)
    text(c2 + 14, y0 + 68, "Measure each committed state z^{(k)}", size=14, weight=700)
    arrow([(c1 + 100, y0 + 150), (c2 - 2, y0 + 150)], color=ORANGE, dash="5,3")
    rows = [
        ("R_{ground} = (1 + cos(mean z^{(k)}, φ(x))) / 2", "φ: fixed scene projection; never reads y*", GREEN),
        ("R_{struct} = 1[g(z^{(k)}) = scene predicate]", "g: probe on the latent; e.g. object count", GREEN),
        ("R_{ans} = 1[D(h, z^{(1:K)}) = y*]", "the only term that reads the label; last state", GREEN),
        ("c_{k} = 1 + T_{k}", "compute spent on state k", GRAY),
    ]
    for i, (eq, sub, s) in enumerate(rows):
        ry = y0 + 82 + i * 50
        rect(c2 + 10, ry, 280, 42, stroke=s, fill="#ffffff", rx=6)
        text(c2 + 20, ry + 18, eq, size=13)
        text(c2 + 20, ry + 35, sub, size=12, fill=MUTED, math=False)
    lines(c2 + 14, y0 + 300, [
        "r_{k} = λ_{a} R_{ans} + λ_{g} R_{ground}",
        "      + λ_{s} R_{struct} − λ_{c} c_{k}",
    ], size=14, gap=20)

    # credit operator
    c3 = c2 + 316
    rect(c3, y0 + 44, 300, 300, stroke=ORANGE, fill=ORANGE_FILL, rx=10, sw=2.0)
    text(c3 + 14, y0 + 68, "Per-state advantage", size=14, weight=700, math=False, fill=ORANGE)
    arrow([(c2 + 300, y0 + 194), (c3 - 2, y0 + 194)], color=ORANGE, dash="5,3")
    text(c3 + 18, y0 + 98, "A_{k} = r_{k} + γ V(s_{k+1}) − V(s_{k})", size=15)
    text(c3 + 18, y0 + 120, "V: value head on s_{k} = (h, z^{(1:k)}, k)", size=12, fill=MUTED)
    mx, my, cw = c3 + 128, y0 + 150, 50
    for i in range(3):
        text(mx + i * (cw + 6) + cw / 2, my - 6, f"z^{{({i + 1})}}", size=13, anchor="middle")
    labels = [("broadcast", "LaDi-RL"), ("state-measured", "CDR")]
    shades = [ORANGE_MID, "#f7d3ad", ORANGE]
    for r, (name, src) in enumerate(labels):
        yy = my + r * 46
        text(c3 + 16, yy + 18, name, size=13, math=False, weight=700 if r else 400)
        text(c3 + 16, yy + 34, src, size=12, math=False, fill=MUTED)
        for i in range(3):
            fill = GRAY_TILE if r == 0 else shades[i]
            rect(mx + i * (cw + 6), yy, cw, 36, stroke=GRAY if r == 0 else ORANGE, fill=fill, rx=5)
            lab = "Â" if r == 0 else f"A_{{{i + 1}}}"
            text(mx + i * (cw + 6) + cw / 2, yy + 23, lab, size=14, anchor="middle")
    lines(c3 + 16, y0 + 268, [
        "Â: one group-normalised outcome per rollout.",
        "A_{k} differs across states because r_{k} was",
        "measured at state k. Control: λ_{g} = λ_{s} = 0.",
    ], size=12, fill=MUTED)

    # update
    c4 = c3 + 316
    rect(c4, y0 + 44, w - (c4 - x0) - 18, 300, stroke=BLUE, fill=BLUE_FILL, rx=10)
    arrow([(c3 + 300, y0 + 194), (c4 - 2, y0 + 194)], color=ORANGE, dash="5,3")
    text(c4 + 14, y0 + 68, "Policy update", size=14, weight=700, math=False)
    lines(c4 + 14, y0 + 96, [
        "clipped PPO, one ratio",
        "per reasoning state k:",
    ], size=13)
    lines(c4 + 14, y0 + 144, [
        "log ρ_{θ}(k) = Σ_{t} log N(z_{t−1}; μ_{θ}, σ_{t}^{2})",
        "      + log π_{stop} + log π_{den}",
    ], size=12, gap=18)
    text(c4 + 14, y0 + 200, "+ β KL(f_{θ} ‖ f_{ref})", size=13)
    lines(c4 + 14, y0 + 222, ["f_{ref}: frozen copy after", "supervised warm start"], size=12, fill=MUTED)
    lines(c4 + 14, y0 + 276, ["D, g and V: cross-entropy", "or MSE on detached states"], size=12, fill=MUTED)
    gx = c4 + 150
    arrow([(gx, y0 + 44), (gx, y0 - 28)], color=ORANGE, dash="5,3", sw=1.6)
    text(gx - 8, y0 - 10, "∇_{θ} into f_{θ} (c) and both stop heads", size=12, fill=ORANGE, anchor="end")
    rx = x0 + 400
    arrow([(rx, y0 - 30), (rx, y0 - 2)], color=ORANGE, dash="5,3", sw=1.6)
    text(rx + 8, y0 - 12, "sampled trajectories τ from (b)", size=12, fill=ORANGE)


def build() -> str:
    out.clear()
    out.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-label="CDR architecture overview">'
    )
    defs()
    out.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')
    header()
    panel_problem()
    panel_rollout()
    panel_step()
    panel_compute()
    panel_credit()
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    dest = root / "figures" / "cdr_architecture.svg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(build())
    print(dest)
