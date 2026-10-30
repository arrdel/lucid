"""15-slide CDR deck. Writes figures/slides/slide_XX.svg; render with render_slides.sh."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import architecture as A  # noqa: E402

W, H = 1600, 900
N = 17
CUR = [0]
ROOT = Path(__file__).resolve().parents[2]
out = A.out


def P(x, y, s, size=22, **kw):
    A.text(x, y, s, size=size, math=False, **kw)


def M(x, y, s, size=22, **kw):
    A.text(x, y, s, size=size, math=True, **kw)


def para(x, y, rows, size=22, gap=None, math=False, **kw):
    A.lines(x, y, rows, size=size, gap=gap or round(size * 1.38), math=math, **kw)


def title(_n, head, kicker=None):
    n = CUR[0]
    P(64, 82, head, size=40, weight=700)
    if kicker:
        P(64, 124, kicker, size=22, fill=A.MUTED)
    A.line([(64, 146), (W - 64, 146)], color=A.GRAY_TILE, sw=1)
    P(64, H - 26, "Continuous Diffusion Reasoning", size=14, fill=A.GRAY)
    P(W - 64, H - 26, f"{n} / {N}", size=14, fill=A.GRAY, anchor="end")


def card(x, y, w, h, head, rows, stroke=A.GRAY, fill="#ffffff", size=19, head_size=22,
         head_fill=A.INK, sw=1.4, math=False):
    A.rect(x, y, w, h, stroke=stroke, fill=fill, rx=12, sw=sw)
    P(x + 20, y + 38, head, size=head_size, weight=700, fill=head_fill)
    para(x + 20, y + 74, rows, size=size, math=math, fill=A.INK)


def scene(x, y, s=1.0, frame=True):
    if frame:
        A.rect(x, y, 150 * s, 110 * s, stroke=A.GRAY, fill=A.GRAY_FILL, rx=8)
    out.append(f'<circle cx="{x + 38 * s}" cy="{y + 66 * s}" r="{16 * s}" fill="#d0574a" stroke="{A.GRAY}"/>')
    out.append(f'<rect x="{x + 66 * s}" y="{y + 34 * s}" width="{30 * s}" height="{30 * s}" fill="#4a7fc1" stroke="{A.GRAY}"/>')
    out.append(
        f'<polygon points="{x + 108 * s},{y + 88 * s} {x + 134 * s},{y + 88 * s} {x + 121 * s},{y + 64 * s}" '
        f'fill="#c9a227" stroke="{A.GRAY}"/>'
    )


def check(cx, cy, state, r=13):
    """state: 'yes' filled, 'part' half, 'no' empty ring."""
    if state == "yes":
        out.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{A.BLUE}" stroke="{A.BLUE}" stroke-width="1.5"/>')
    elif state == "part":
        out.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#ffffff" stroke="{A.BLUE}" stroke-width="1.5"/>')
        out.append(f'<path d="M{cx},{cy - r} A{r},{r} 0 0 0 {cx},{cy + r} Z" fill="{A.BLUE}"/>')
    else:
        out.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#ffffff" stroke="{A.GRAY}" stroke-width="1.5"/>')


def bars(x, y, w, h, cats, vals, fills, ymin, ymax, ref=None, ref_label="", subs=None, fmt="{:.3f}"):
    n = len(cats)
    A.line([(x, y + h), (x + w, y + h)], color=A.INK, sw=1.2)
    A.line([(x, y), (x, y + h)], color=A.INK, sw=1.2)
    for i in range(5):
        v = ymin + (ymax - ymin) * i / 4
        yy = y + h - h * i / 4
        A.line([(x - 6, yy), (x, yy)], color=A.INK, sw=1)
        P(x - 10, yy + 6, f"{v:.2f}", size=15, anchor="end", fill=A.MUTED)
    slot = w / n
    bw = slot * 0.56
    for i, (c, v, f) in enumerate(zip(cats, vals, fills)):
        bx = x + slot * i + (slot - bw) / 2
        bh = h * (v - ymin) / (ymax - ymin)
        stroke = A.ORANGE if f == A.ORANGE_MID else (A.BLUE if f == A.BLUE_MID else A.GRAY)
        A.rect(bx, y + h - bh, bw, bh, stroke=stroke, fill=f, rx=3, sw=1.2)
        P(bx + bw / 2, y + h - bh - 10, fmt.format(v), size=17, anchor="middle", weight=700)
        P(bx + bw / 2, y + h + 26, c, size=16, anchor="middle")
        if subs:
            P(bx + bw / 2, y + h + 46, subs[i], size=14, anchor="middle", fill=A.MUTED)
    if ref is not None:
        ry = y + h - h * (ref - ymin) / (ymax - ymin)
        A.line([(x, ry), (x + w, ry)], color=A.GRAY, dash="6,4", sw=1.4)
        head, _, val = ref_label.partition(" ")
        P(x + w + 8, ry - 2, head, size=15, fill=A.MUTED)
        P(x + w + 8, ry + 16, val, size=15, fill=A.MUTED)


def bell(cx, base, wdt, hgt, color):
    pts = []
    for i in range(41):
        u = -3 + 6 * i / 40
        pts.append((cx + u * wdt / 6, base - hgt * math.exp(-u * u / 2)))
    d = "M" + " L".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6"/>')


def tok(x, y, label, kind="gen", h=34, size=15):
    """Token tile. kind: prompt, gen, mask, new, answer."""
    w = 18 + len(label) * 8.6
    stroke, fill, color = {
        "prompt": (A.GRAY, A.GRAY_FILL, A.INK),
        "gen": (A.INK, "#ffffff", A.INK),
        "mask": (A.GRAY_TILE, A.GRAY_FILL, A.GRAY),
        "new": (A.INK, "#fff6d6", A.INK),
        "answer": (A.GREEN, A.GREEN_FILL, A.INK),
    }[kind]
    A.rect(x, y, w, h, stroke=stroke, fill=fill, rx=6, sw=1.2)
    P(x + w / 2, y + h / 2 + size * 0.36, label, size=size, anchor="middle", fill=color)
    return w


def vec(x, y, seed, cells=5, cw=16, ch=10):
    shades = [0.3, 0.8, 0.5, 0.2, 0.65, 0.9, 0.4]
    for j in range(cells):
        g = shades[(j + seed) % len(shades)]
        col = "rgb({},{},{})".format(*[int(b + (d - b) * g) for b, d in zip((232, 240, 249), (47, 111, 174))])
        out.append(f'<rect x="{x}" y="{y + j * (ch + 1)}" width="{cw}" height="{ch}" rx="1.5" fill="{col}" '
                   f'stroke="{A.BLUE}" stroke-width="0.6"/>')
    return cells * (ch + 1)


def mask_grid(x, y, n, causal, label):
    c = 15
    for r in range(n):
        for q in range(n):
            on = q <= r if causal else True
            A.rect(x + q * (c + 1), y + r * (c + 1), c, c, stroke=A.GRAY_TILE,
                   fill=A.BLUE_MID if on else "#ffffff", rx=2, sw=0.6)
    for i, row in enumerate(label):
        P(x + n * (c + 1) / 2, y + n * (c + 1) + 20 + i * 18, row, size=14, anchor="middle", fill=A.MUTED)


def quad(x, y, w, h, tag, head, cite, rows, stroke=A.GRAY, sw=1.4):
    A.rect(x, y, w, h, stroke=stroke, fill="#ffffff", rx=12, sw=sw)
    P(x + 18, y + 32, f"({tag})  {head}", size=21, weight=700, fill=A.ORANGE if stroke == A.ORANGE else A.INK)
    P(x + w - 18, y + 32, cite, size=14, anchor="end", fill=A.MUTED)
    A.line([(x + 18, y + h - 66), (x + w - 18, y + h - 66)], color=A.GRAY_TILE, sw=1)
    para(x + 18, y + h - 40, rows, size=16, gap=22, math=True)


def s_grid():
    title(5, "Four ways to reason: words or vectors, left to right or by denoising",
          "Columns: how the model generates. Rows: what a thought is made of. Every panel answers the same question.")
    P(465, 180, "Autoregressive: one piece at a time, left to right", size=21, weight=700, anchor="middle")
    P(1205, 180, "Diffusion: refine many positions in parallel, over steps", size=21, weight=700, anchor="middle")
    for cy, lab in ((350, "Token level: thoughts are words"), (666, "Latent: thoughts are vectors")):
        out.append(f'<text x="84" y="{cy}" font-family="{A.FONT}" font-size="19" font-weight="700" fill="{A.INK}" '
                   f'text-anchor="middle" transform="rotate(-90 84 {cy})">{lab}</text>')
    P(1536, 124, "Q: is the red object left of the blue one?", size=17, anchor="end", fill=A.MUTED)
    words = ["red", "x=1.2", "blue", "x=3.0", "1.2<3.0", "yes"]

    # (A) token, autoregressive
    x, y, w, h = 110, 198, 710, 304
    quad(x, y, w, h, "A", "Token chain-of-thought", "e.g. chain-of-thought (Wei et al., 2022)", [
        "Each call emits one token, conditioned on every token to its left.",
        "Thoughts are spans of words, and the order is fixed.",
    ])
    tx = x + 20
    tx += tok(tx, y + 100, "Q", "prompt") + 6
    starts = []
    for i, wd in enumerate(words):
        starts.append(tx)
        ww = tok(tx, y + 100, wd, "answer" if wd == "yes" else "gen")
        out.append(f'<circle cx="{tx + ww / 2}" cy="{y + 76}" r="11" fill="#ffffff" stroke="{A.INK}" stroke-width="1.2"/>')
        P(tx + ww / 2, y + 81, str(i + 1), size=13, anchor="middle")
        A.arrow([(tx + ww / 2, y + 178), (tx + ww / 2, y + 138)], color=A.BLUE, sw=1.4)
        tx += ww + 6
    A.rect(x + 20, y + 180, tx - x - 26, 32, stroke=A.BLUE, fill=A.BLUE_FILL, rx=6)
    P(x + 20 + (tx - x - 26) / 2, y + 202, "same model, one call per token (circled order)", size=15, anchor="middle")
    mask_grid(x + 560, y + 66, 6, True, ["attention: a token", "sees only its left"])

    # (C) token, diffusion
    x, y = 850, 198
    quad(x, y, w, h, "C", "Token-level diffusion", "e.g. LLaDA (Nie et al., 2025), d1 (Zhao et al., 2025)", [
        "All masked positions are predicted at once; the most confident are kept",
        "(highlighted) and the rest re-masked. Still words, filled in any order.",
    ])
    tok(x + 18, y + 58, "Q", "prompt", h=150)
    reveal = [set(), {0, 2}, {0, 1, 2, 3}, {0, 1, 2, 3, 4, 5}]
    for s_i, shown in enumerate(reveal):
        ry = y + 58 + s_i * 40
        cx = x + 76
        prev = reveal[s_i - 1] if s_i else set()
        for pos, wd in enumerate(words):
            if pos in shown:
                kind = "new" if pos not in prev else ("answer" if wd == "yes" else "gen")
                if wd == "yes" and pos not in prev:
                    kind = "new"
                tok(cx, ry, wd, kind, h=32, size=14)
            else:
                tok(cx, ry, "[M]", "mask", h=32, size=14)
            cx += 18 + max(len(wd), 3) * 8.6 + 5
        P(cx + 4, ry + 21, f"step {s_i + 1}", size=14, fill=A.MUTED)
    A.arrow([(x + 66, y + 66), (x + 66, y + 206)], color=A.INK, sw=1.4)
    mask_grid(x + 604, y + 66, 6, False, ["attention: every", "position sees all"])

    # (B) latent, autoregressive
    x, y = 110, 516
    quad(x, y, w, h, "B", "Latent autoregressive", "e.g. Coconut (Hao et al., 2024)", [
        "The last hidden state is fed back as the next input, skipping the word.",
        "Each thought is one vector; nothing is sampled, so RL has no probability to use.",
    ])
    cols = [x + 40, x + 160, x + 280, x + 400]
    for i, cx in enumerate(cols):
        if i == 0:
            tok(cx - 6, y + 176, "Q", "prompt", h=50)
        else:
            vec(cx, y + 172, seed=i)
            M(cx + 24, y + 206, f"h_{{{i}}}", size=15)
        A.arrow([(cx + 8, y + 170), (cx + 8, y + 152)], color=A.INK, sw=1.2)
        A.rect(cx - 14, y + 124, 44, 26, stroke=A.BLUE, fill=A.BLUE_FILL, rx=5)
        P(cx + 8, y + 142, "LM", size=13, anchor="middle")
        A.arrow([(cx + 8, y + 122), (cx + 8, y + 108)], color=A.INK, sw=1.2)
        if i < 3:
            vec(cx, y + 50, seed=i + 1)
            M(cx - 8, y + 80, f"h_{{{i + 1}}}", size=15, anchor="end")
            A.arrow([(cx + 18, y + 58), (cols[i + 1] - 6, y + 182)], color=A.BLUE, sw=1.4)
        else:
            tok(cx - 12, y + 66, "yes", "answer", h=34)
    M(x + 500, y + 92, "output h_{k} becomes", size=15, fill=A.BLUE)
    M(x + 500, y + 112, "input k+1 (blue arrows)", size=15, fill=A.BLUE)
    M(x + 500, y + 152, "probes can read partial", size=15, fill=A.MUTED)
    M(x + 500, y + 172, "facts from h_{k}", size=15, fill=A.MUTED)

    # (D) latent, diffusion
    x, y = 850, 516
    quad(x, y, w, h, "D", "Latent diffusion", "e.g. LaDiR, Uni-LaDiR, LaDi-RL", [
        "Each thought block is denoised from noise (clock t); blocks follow in order (clock k).",
        "Gaussian steps give exact probabilities. CDR credits blocks k, not steps t.",
    ], stroke=A.ORANGE, sw=2.0)
    tok(x + 18, y + 58, "Q", "prompt", h=120)
    A.rect(x + 64, y + 52, 300, 126, stroke=A.BLUE, fill="#ffffff", rx=10)
    P(x + 78, y + 74, "block 1, denoising clock t", size=14, weight=700, fill=A.BLUE)
    tiles = [(x + 80, 1.0, "z_{T}"), (x + 150, 0.55, "z_{T−1}"), (x + 290, 0.0, "z^{(1)}")]
    for tx_, n, lab in tiles:
        A.latent_tile(tx_, y + 88, 46, n, seed=int(tx_))
        M(tx_ + 23, y + 154, lab, size=15, anchor="middle")
    A.arrow([(x + 128, y + 111), (x + 148, y + 111)], color=A.INK, sw=1.4)
    A.arrow([(x + 198, y + 111), (x + 218, y + 111)], color=A.INK, sw=1.4)
    P(x + 240, y + 117, "···", size=18, anchor="middle")
    A.arrow([(x + 262, y + 111), (x + 288, y + 111)], color=A.INK, sw=1.4)
    A.arrow([(x + 364, y + 111), (x + 386, y + 111)], color=A.INK, sw=1.4)
    A.rect(x + 388, y + 52, 96, 126, stroke=A.BLUE, fill="#ffffff", rx=10)
    P(x + 436, y + 74, "block 2", size=14, weight=700, fill=A.BLUE, anchor="middle")
    A.latent_tile(x + 400, y + 96, 28, 1.0, seed=901)
    A.arrow([(x + 430, y + 110), (x + 440, y + 110)], color=A.INK, sw=1.2)
    A.latent_tile(x + 442, y + 92, 34, 0.0, seed=902)
    M(x + 436, y + 154, "z^{(2)}", size=15, anchor="middle")
    A.arrow([(x + 484, y + 111), (x + 506, y + 111)], color=A.INK, sw=1.4)
    A.rect(x + 508, y + 92, 92, 38, stroke=A.BLUE, fill=A.BLUE_FILL, rx=6)
    P(x + 554, y + 116, "decoder", size=15, anchor="middle")
    A.arrow([(x + 600, y + 111), (x + 616, y + 111)], color=A.INK, sw=1.4)
    tok(x + 618, y + 94, "yes", "answer")
    A.arrow([(x + 80, y + 200), (x + 480, y + 200)], color=A.ORANGE, sw=1.6)
    M(x + 280, y + 222, "reasoning clock k: CDR credits and stops here", size=14, anchor="middle",
      fill=A.ORANGE, weight=700)


def s_grid_read():
    title(6, "Reading the grid: what changes from panel to panel",
          "The same five questions, answered for each of the four ways to reason.")
    heads = ["(A) words, left to right", "(B) vectors, left to right", "(C) words, by denoising", "(D) vectors, by denoising"]
    rows = [
        ("A thought is", ["a span of words", "one hidden vector", "a span of words", "a block of vectors"]),
        ("One model call", ["adds one token", "adds one vector", "updates every masked", "one denoising step"]),
        ("", ["", "", "token at once", "of one block"]),
        ("Order", ["strictly left to right", "strictly left to right", "any order, confident", "blocks in order;"]),
        ("", ["", "", "tokens first", "noise to clean inside"]),
        ("Probability for RL", ["exact (token softmax)", "none: thoughts are", "approximate only", "exact (Gaussian step)"]),
        ("", ["", "deterministic", "", ""]),
        ("What can be credited", ["each token", "only the final answer", "approximate token", "each block k, or each"]),
        ("", ["", "", "scores", "step t: CDR tests both"]),
    ]
    x0, c0, cw = 64, 300, 293
    y0 = 196
    A.rect(x0 + c0 + 3 * cw, y0 - 40, cw, 524, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
    for j, hd in enumerate(heads):
        P(x0 + c0 + j * cw + 16, y0, hd, size=19, weight=700, fill=A.ORANGE if j == 3 else A.INK)
    y = y0 + 6
    for name, cells in rows:
        if name:
            y += 68
            A.line([(x0, y - 40), (x0 + c0 + 3 * cw - 4, y - 36)], color=A.GRAY_TILE, sw=1)
            P(x0 + 4, y, name, size=20, weight=700)
        else:
            y += 28
        for j, c in enumerate(cells):
            draw = M if (" k" in c or " t" in c) else P
            draw(x0 + c0 + j * cw + 16, y, c, size=20, fill=A.INK if j == 3 else A.MUTED,
                 weight=700 if j == 3 else 400)
    A.rect(64, 740, 1472, 110, stroke=A.ORANGE, fill="#ffffff", rx=12, sw=2)
    P(96, 784, "Only (D) has continuous thoughts and an exact probability for every step, so RL can train it directly.",
      size=21, weight=700)
    M(96, 822, "It also has two clocks. LaDi-RL credits every step t with one outcome; CDR credits each block k with what was measured there.",
      size=19, fill=A.MUTED)


# ---------------------------------------------------------------- slides


def s01():
    P(W / 2, 270, "Continuous Diffusion Reasoning", size=64, weight=700, anchor="middle")
    P(W / 2, 330, "Credit each thought by what it measured, and learn when to stop thinking",
      size=30, anchor="middle", fill=A.MUTED)
    y = 440
    xs = [380, 520, 660, 800, 940]
    noise = [1.0, 0.75, 0.5, 0.25, 0.0]
    for i, (x, n) in enumerate(zip(xs, noise)):
        A.latent_tile(x, y, 84, n, seed=100 + i)
        if i < 4:
            A.arrow([(x + 88, y + 42), (x + 136, y + 42)], color=A.INK, sw=2)
    P(422, y + 120, "noise", size=18, anchor="middle", fill=A.MUTED)
    P(982, y + 120, "committed thought", size=18, anchor="middle", fill=A.BLUE)
    A.arrow([(1028, y + 42), (1086, y + 42)], color=A.INK, sw=2)
    A.diamond(1124, y + 42, 36)
    P(1124, y + 50, "stop?", size=18, anchor="middle", fill=A.ORANGE, weight=700)
    A.arrow([(1160, y + 42), (1216, y + 42)], color=A.INK, sw=2)
    A.rect(1220, y + 14, 96, 56, stroke=A.INK, fill="#ffffff", rx=28)
    M(1268, y + 52, "ŷ", size=26, anchor="middle")
    P(W / 2, 700, "Research proposal and preliminary results  ·  target: ICML 2027", size=22,
      anchor="middle", fill=A.MUTED)
    P(W / 2, 740, "Georgia State University", size=22, anchor="middle", fill=A.MUTED)
    P(W - 64, H - 26, f"1 / {N}", size=14, fill=A.GRAY, anchor="end")


def s02():
    title(2, "One bit of feedback for a whole chain of reasoning",
          "A model that reasons about an image takes many internal steps, then learns only whether the final answer was right.")
    scene(70, 210, 1.1)
    P(152, 360, "image", size=18, anchor="middle", fill=A.MUTED)
    A.rect(70, 390, 165, 100, stroke=A.GRAY, fill=A.GRAY_FILL, rx=8)
    para(84, 424, ["Is the red object", "left of the blue", "one?"], size=19)
    A.arrow([(244, 340), (300, 340)], color=A.INK, sw=2)
    steps = ["find red", "find blue", "compare x", "answer"]
    for i, s in enumerate(steps):
        x = 320 + i * 200
        A.latent_tile(x, 300, 84, 0.0, seed=200 + i)
        M(x + 42, 412, f"z^{{({i + 1})}}", size=22, anchor="middle")
        P(x + 42, 440, s, size=17, anchor="middle", fill=A.MUTED)
        A.rect(x + 18, 232, 48, 40, stroke=A.GRAY, fill=A.GRAY_FILL, rx=8)
        P(x + 42, 260, "?", size=24, anchor="middle", weight=700, fill=A.MUTED)
        if i < 3:
            A.arrow([(x + 90, 342), (x + 194, 342)], color=A.INK, sw=2)
    P(320 + 1.5 * 200 + 42, 216, "which step helped?", size=18, anchor="middle", fill=A.MUTED)
    A.arrow([(1012, 342), (1190, 342)], color=A.INK, sw=2)
    A.rect(1196, 296, 230, 92, stroke=A.INK, fill="#ffffff", rx=12)
    P(1311, 334, "final answer", size=18, anchor="middle", fill=A.MUTED)
    P(1311, 368, "correct: reward 1", size=22, anchor="middle", weight=700)
    A.line([(320, 470), (320, 486), (1004, 486), (1004, 470)], color=A.GRAY, sw=1.6)
    A.line([(662, 486), (662, 500)], color=A.GRAY, sw=1.6)
    P(662, 528, "the same score is copied onto every step (and every denoising step inside it)",
      size=19, anchor="middle", fill=A.MUTED)
    P(1404, 470, "illustrative step roles", size=15, anchor="end", fill=A.GRAY)
    card(70, 600, 700, 200, "Credit is blurred", [
        "A wrong intermediate step that happened to end",
        "in a right answer is reinforced. A correct step",
        "followed by a later mistake is punished.",
    ], stroke=A.GRAY, size=22)
    card(830, 600, 700, 200, "Compute is fixed", [
        "Easy and hard questions run the same number of",
        "thoughts and the same number of denoising steps,",
        "decided before the model sees the question.",
    ], stroke=A.GRAY, size=22)


def s03():
    title(3, "Why this problem matters",
          "Many multimodal questions need several look-ups, and every look-up costs inference time.")
    cards = [
        ("Spatial relations", ["Which object is left of which?", "Each relation needs its own", "look-up of the scene."]),
        ("Events over time", ["What happened before the", "collision? One frame is not", "enough; state must be tracked."]),
        ("Embodied control", ["A robot's next action depends", "on 3D object state. Early", "errors compound."]),
    ]
    for i, (head, rows) in enumerate(cards):
        x = 64 + i * 500
        A.rect(x, 180, 472, 360, stroke=A.GRAY, fill="#ffffff", rx=12)
        P(x + 24, 222, head, size=24, weight=700)
        para(x + 24, 446, rows, size=19, fill=A.MUTED)
        vx, vy = x + 24, 246
        if i == 0:
            scene(vx + 90, vy, 1.4, frame=False)
            A.arrow([(vx + 160, vy + 168), (vx + 250, vy + 168)], color=A.BLUE, sw=2)
            P(vx + 205, vy + 158, "left of", size=17, anchor="middle", fill=A.BLUE)
        elif i == 1:
            for f in range(4):
                fx = vx + f * 108
                A.rect(fx, vy + 30, 96, 120, stroke=A.GRAY, fill=A.GRAY_FILL, rx=6)
                out.append(f'<circle cx="{fx + 18 + f * 20}" cy="{vy + 100}" r="11" fill="#d0574a"/>')
                out.append(f'<rect x="{fx + 72}" y="{vy + 88}" width="18" height="24" fill="#4a7fc1"/>')
                P(fx + 48, vy + 176, f"t = {f + 1}", size=16, anchor="middle", fill=A.MUTED)
        else:
            A.rect(vx + 60, vy + 140, 120, 22, stroke=A.GRAY, fill=A.GRAY_FILL, rx=4)
            A.line([(vx + 120, vy + 140), (vx + 160, vy + 70), (vx + 250, vy + 60)], color=A.INK, sw=5)
            A.line([(vx + 250, vy + 60), (vx + 262, vy + 90)], color=A.INK, sw=4)
            A.line([(vx + 250, vy + 60), (vx + 280, vy + 74)], color=A.INK, sw=4)
            out.append(f'<rect x="{vx + 290}" y="{vy + 120}" width="40" height="40" fill="#c9a227" stroke="{A.GRAY}"/>')
            A.arrow([(vx + 272, vy + 96), (vx + 300, vy + 118)], color=A.BLUE, dash="5,4", sw=1.8)
    A.rect(64, 590, 1472, 200, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
    P(96, 640, "The opportunity", size=26, weight=700, fill=A.ORANGE)
    para(96, 688, [
        "Reasoning in continuous latent vectors avoids writing every thought out as words, and can carry spatial",
        "and temporal content that words describe poorly. It pays off only if we can (1) train each thought with",
        "a signal that says whether that thought was useful, and (2) stop thinking when the question is answered.",
    ], size=22)


def s04():
    title(4, "Background: from words to continuous thoughts",
          "Three ways to represent an intermediate thought. CDR builds on the third.")
    rows = [
        ("Text chain-of-thought", "thought = a sequence of words",
         "Long, and lossy for geometry: “slightly left, behind, partly hidden”."),
        ("Coconut  (Hao et al., 2024)", "thought = the model's hidden state, fed back",
         "No words in between. Text only; trained by a curriculum from text CoT."),
        ("Latent diffusion thoughts  (Uni-LaDiR, 2026)", "thought block = denoised from noise",
         "Multimodal inputs; a stop token chooses how many blocks. Not trained by RL."),
    ]
    for r, (head, what, note) in enumerate(rows):
        y = 186 + r * 216
        A.rect(64, y, 1472, 196, stroke=A.GRAY if r < 2 else A.BLUE, fill="#ffffff", rx=12)
        P(92, y + 44, head, size=24, weight=700)
        P(92, y + 80, what, size=20, fill=A.BLUE)
        para(92, y + 122, [note], size=19, fill=A.MUTED)
        vx = 900
        if r == 0:
            words = ["red", "is", "at", "x=1.2", "blue", "at", "x=3.0", "so", "yes"]
            cx = vx
            for wd in words:
                wpx = 14 + len(wd) * 11
                A.rect(cx, y + 70, wpx, 40, stroke=A.GRAY, fill=A.GRAY_FILL, rx=6)
                P(cx + wpx / 2, y + 97, wd, size=17, anchor="middle")
                cx += wpx + 6
        elif r == 1:
            for k in range(5):
                cx = vx + k * 120
                for j in range(5):
                    g = [0.3, 0.8, 0.5, 0.2, 0.65][(j + k) % 5]
                    col = "rgb({},{},{})".format(*[int(b + (d - b) * g) for b, d in zip((232, 240, 249), (47, 111, 174))])
                    out.append(f'<rect x="{cx}" y="{y + 52 + j * 20}" width="34" height="18" rx="2" fill="{col}" stroke="{A.BLUE}" stroke-width="0.6"/>')
                if k < 4:
                    A.arrow([(cx + 40, y + 102), (cx + 112, y + 102)], color=A.INK, sw=1.8)
        else:
            for k in range(3):
                bx = vx + k * 210
                A.latent_tile(bx, y + 62, 56, 1.0, seed=300 + k)
                A.arrow([(bx + 60, y + 90), (bx + 88, y + 90)], color=A.INK, sw=1.6)
                A.latent_tile(bx + 92, y + 62, 56, 0.0, seed=310 + k)
                if k < 2:
                    A.arrow([(bx + 152, y + 90), (bx + 204, y + 90)], color=A.INK, sw=1.6)
                P(bx + 74, y + 150, f"block {k + 1}", size=16, anchor="middle", fill=A.MUTED)


def s05():
    title(5, "Background: a diffusion sampler can be trained as a policy",
          "If each denoising step is stochastic, its probability is exact, so policy gradients apply (LaDi-RL, 2026).")
    xs = [110, 330, 550, 900]
    labels = ["z_{T}", "z_{T−1}", "z_{T−2}", "z_{0}"]
    noise = [1.0, 0.7, 0.45, 0.0]
    for i, (x, lab, n) in enumerate(zip(xs, labels, noise)):
        A.latent_tile(x, 220, 96, n, seed=400 + i)
        M(x + 48, 350, lab, size=24, anchor="middle")
        if i < 3:
            nxt = xs[i + 1]
            A.arrow([(x + 102, 268), (nxt - 8, 268)], color=A.INK, sw=2)
            bell((x + 102 + nxt) / 2, 250, 110, 52, A.BLUE)
    P(776, 304, "···", size=30, anchor="middle")
    M(160, 430, "z_{t−1} = μ_{θ}(z_{t}, t, x) + σ_{t} ε,   ε ~ N(0, I)", size=26)
    M(160, 474, "Gaussian step, so log p_{θ}(z_{t−1} | z_{t}) is known exactly.", size=20, fill=A.MUTED)
    A.rect(1100, 190, 436, 330, stroke=A.GRAY, fill="#ffffff", rx=12)
    P(1124, 230, "Group-relative advantage", size=22, weight=700)
    P(1124, 262, "G samples of one question", size=18, fill=A.MUTED)
    rs = [1, 0, 1, 0]
    for i, r in enumerate(rs):
        yy = 292 + i * 48
        for k in range(3):
            A.latent_tile(1124 + k * 46, yy, 36, 0.0, seed=420 + i * 3 + k)
        M(1290, yy + 25, f"r_{{{i + 1}}} = {r}", size=20)
        A.rect(1390, yy + 2, 110, 32, stroke=A.GRAY, fill=A.GRAY_FILL, rx=6)
        M(1445, yy + 25, "Â = +1" if r else "Â = −1", size=18, anchor="middle")
    M(1124, 500, "Â = (r − mean_{G}) / std_{G}", size=20)
    A.rect(64, 560, 1472, 250, stroke=A.GRAY, fill=A.GRAY_FILL, rx=12)
    P(96, 606, "Machinery CDR inherits, unchanged", size=24, weight=700)
    para(96, 650, [
        "Stochastic denoising steps with exact log-probabilities.",
        "Groups of G rollouts per question with a normalised outcome advantage Â.",
        "Clipped PPO update, and a KL penalty to a frozen copy after a supervised warm start.",
    ], size=22, gap=34)
    P(96, 776, "In LaDi-RL the single Â multiplies every denoising step of the trajectory.", size=21,
      weight=700, fill=A.ORANGE)


def s06():
    title(6, "Background: adaptive compute today",
          "Current systems either fix the budget, learn a stop count by supervision, or route a frozen model with a rule.")
    cols = [
        ("Fixed budget", "K thoughts × T steps, always", [4, 4, 4], A.GRAY_TILE,
         ["Simple; wastes compute on", "easy questions."]),
        ("Uni-LaDiR stop token", "number of blocks, learned by supervision", [4, 4, 0], A.BLUE_MID,
         ["Varies how many thoughts;", "every thought still runs", "all T denoising steps."]),
        ("Training-free routing", "rule on a frozen diffusion VLM (2026)", None, None,
         ["Picks early commit, normal", "decode, or extra reasoning.", "The model is never updated."]),
    ]
    for i, (head, sub, grid, fill, rows) in enumerate(cols):
        x = 64 + i * 500
        A.rect(x, 180, 472, 470, stroke=A.GRAY, fill="#ffffff", rx=12)
        P(x + 24, 224, head, size=24, weight=700)
        P(x + 24, 256, sub, size=18, fill=A.MUTED)
        if grid:
            cell = 46
            gx, gy = x + 120, 300
            for k in range(3):
                for t in range(4):
                    on = t < grid[k]
                    A.rect(gx + t * (cell + 6), gy + k * (cell + 6), cell, cell,
                           stroke=A.GRAY if not on or fill == A.GRAY_TILE else A.BLUE,
                           fill=fill if on else "#ffffff", rx=4, sw=1.2)
                M(gx - 16, gy + k * (cell + 6) + 30, f"k = {k + 1}", size=17, anchor="end", fill=A.MUTED)
            P(gx + 100, gy + 182, "cells = 1 + T per thought", size=16, anchor="middle", fill=A.MUTED)
        else:
            cx, cy = x + 120, 400
            A.diamond(cx, cy, 34, stroke=A.GRAY, fill=A.GRAY_FILL)
            P(cx, cy + 6, "rule", size=17, anchor="middle")
            for j, lab in enumerate(["early commit", "baseline decode", "extra reasoning"]):
                ty = 316 + j * 84
                A.arrow([(cx + 36, cy), (cx + 120, ty)], color=A.GRAY, sw=1.8)
                A.rect(cx + 124, ty - 22, 196, 44, stroke=A.GRAY, fill=A.GRAY_FILL, rx=8)
                P(cx + 222, ty + 7, lab, size=18, anchor="middle")
        para(x + 24, 540, rows, size=19, fill=A.MUTED)
    A.rect(64, 690, 1472, 120, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
    P(96, 740, "Missing: one policy that learns both “add another thought?” and “keep refining this one?”",
      size=24, weight=700, fill=A.ORANGE)
    P(96, 780, "from the task reward, with the compute cost inside that reward.", size=24, weight=700, fill=A.ORANGE)


def s07():
    title(7, "The gap: what each baseline already does, and what it leaves out",
          "Filled = provides it.  Half = partial.  Empty = does not.  CDR's claim is the last two columns.")
    heads = ["Multimodal\ninput", "Diffusion\nlatent thoughts", "Trained\nwith RL", "Credit per\nreasoning state",
             "Learned stop of\nstates and denoising"]
    rows = [
        ("Coconut", ["no", "no", "no", "no", "no"], ["text", "autoregressive", "curriculum", "", ""]),
        ("Uni-LaDiR", ["yes", "yes", "no", "no", "part"], ["", "", "flow matching", "", "block count only"]),
        ("LaDi-RL", ["no", "yes", "yes", "no", "no"], ["math, code", "", "", "one Â everywhere", ""]),
        ("Routing", ["yes", "part", "no", "no", "part"], ["", "token diffusion", "training-free", "", "rule, frozen model"]),
        ("CDR (ours)", ["yes", "yes", "yes", "yes", "yes"], ["", "", "", "measured A_k", "two learned stops"]),
    ]
    x0, colw, y0, rowh = 380, 228, 196, 112
    for j, hd in enumerate(heads):
        for li, part in enumerate(hd.split("\n")):
            P(x0 + j * colw + colw / 2, y0 + li * 26, part, size=19, anchor="middle", weight=700,
              fill=A.ORANGE if j >= 3 else A.INK)
    A.rect(x0 + 3 * colw + 6, y0 - 30, 2 * colw - 12, 5 * rowh + 64, stroke=A.ORANGE, fill="none", rx=12,
           sw=1.6, dash="8,5")
    for i, (name, marks, notes) in enumerate(rows):
        y = y0 + 64 + i * rowh
        ours = i == 4
        if ours:
            A.rect(70, y - 14, x0 + 5 * colw - 60, rowh - 8, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=10, sw=2)
        else:
            A.line([(70, y + rowh - 22), (x0 + 5 * colw, y + rowh - 22)], color=A.GRAY_TILE, sw=1)
        P(96, y + 42, name, size=24, weight=700, fill=A.ORANGE if ours else A.INK)
        for j, (m, note) in enumerate(zip(marks, notes)):
            cx = x0 + j * colw + colw / 2
            check(cx, y + 30, m, r=15)
            if note:
                M(cx, y + 74, note, size=16, anchor="middle", fill=A.MUTED) if "A_k" in note else \
                    P(cx, y + 74, note, size=16, anchor="middle", fill=A.MUTED)


def s08():
    title(8, "Key insight: two clocks, and credit belongs on one of them",
          "A denoising step refines one sample. A reasoning state is a committed thought that can be measured.")
    for side in range(2):
        x0 = 120 + side * 740
        P(x0, 210, "LaDi-RL view" if side == 0 else "CDR view", size=26, weight=700,
          fill=A.INK if side == 0 else A.ORANGE)
        P(x0, 242, "every denoising step is an action with the same Â" if side == 0
          else "credit lives on committed states", size=19, fill=A.MUTED)
        cell, gap = 78, 18
        gx, gy = x0 + 90, 290
        for k in range(3):
            for t in range(4):
                xx, yy = gx + k * (cell + 56), gy + t * (cell + gap)
                committed = t == 3
                A.latent_tile(xx, yy, cell, [1.0, 0.66, 0.33, 0.0][t], seed=500 + k * 4 + t)
                if side == 0:
                    A.rect(xx + cell - 26, yy - 10, 36, 26, stroke=A.GRAY, fill=A.GRAY_FILL, rx=5)
                    M(xx + cell - 8, yy + 9, "Â", size=16, anchor="middle")
                elif committed:
                    A.rect(xx - 6, yy - 6, cell + 12, cell + 12, stroke=A.ORANGE, fill="none", rx=8, sw=2.4)
                    A.rect(xx + cell - 26, yy - 16, 40, 28, stroke=A.ORANGE, fill=A.ORANGE_MID, rx=5)
                    M(xx + cell - 6, yy + 4, f"A_{{{k + 1}}}", size=17, anchor="middle")
                if t < 3:
                    A.arrow([(xx + cell / 2, yy + cell + 2), (xx + cell / 2, yy + cell + gap - 2)], color=A.INK, sw=1.4)
            M(gx + k * (cell + 56) + cell / 2, gy + 4 * (cell + gap) + 14, f"z^{{({k + 1})}}", size=20, anchor="middle")
            if k < 2:
                A.arrow([(gx + k * (cell + 56) + cell + 6, gy + 3 * (cell + gap) + cell / 2),
                         (gx + (k + 1) * (cell + 56) - 8, gy + 3 * (cell + gap) + cell / 2)], color=A.INK, sw=1.6)
        M(gx - 24, gy + 30, "t = T", size=17, anchor="end", fill=A.MUTED)
        M(gx - 24, gy + 3 * (cell + gap) + 44, "t = 0", size=17, anchor="end", fill=A.MUTED)
    A.line([(800, 190), (800, 800)], color=A.GRAY_TILE, sw=1)
    P(W / 2, 842, "Per-denoising-step credit becomes an ablation we test, not an assumption.", size=22,
      anchor="middle", weight=700)


def s09():
    title(9, "CDR at a glance",
          "The rollout (b, c) uses inherited machinery. The orange panels (d, e) are what CDR changes.")
    svg = (ROOT / "figures" / "cdr_architecture.svg").read_text()
    inner = svg[svg.index(">", svg.index("<svg")) + 1 : svg.rindex("</svg>")]
    inner = re.sub(r'<rect x="0" y="0" width="1500" height="884" fill="#ffffff"/>', "", inner)
    vx, vy, vw, vh = 0, 72, 1500, 812
    scale = min((W - 80) / vw, (H - 200) / vh)
    w, h = vw * scale, vh * scale
    out.append(
        f'<svg x="{(W - w) / 2:.1f}" y="160" width="{w:.1f}" height="{h:.1f}" viewBox="{vx} {vy} {vw} {vh}">{inner}</svg>'
    )


def s10():
    title(10, "Novelty 1: credit each state by what was measured there",
          "Same rollouts, same horizon, same model. Only the advantage written on each state changes.")
    xs = [420, 680, 940]
    meas = [(0.9, 0.85), (0.3, 0.2), (0.85, 0.9)]
    for i, x in enumerate(xs):
        A.latent_tile(x, 200, 96, 0.0, seed=600 + i)
        M(x + 48, 330, f"z^{{({i + 1})}}", size=24, anchor="middle")
        if i < 2:
            A.arrow([(x + 104, 248), (xs[i + 1] - 8, 248)], color=A.INK, sw=2)
        for j, (lab, v) in enumerate(zip(["ground", "struct"], meas[i])):
            bx = x + 124 + j * 34
            A.rect(bx, 200, 24, 96, stroke=A.GREEN, fill="#ffffff", rx=3)
            A.rect(bx, 200 + 96 * (1 - v), 24, 96 * v, stroke=A.GREEN, fill=A.GREEN_FILL if v < 0.5 else "#9fd3b4", rx=3)
            P(bx + 12, 318, lab[0].upper(), size=15, anchor="middle", fill=A.GREEN)
    A.arrow([(1200, 248), (1250, 248)], color=A.INK, sw=2)
    A.rect(1256, 210, 190, 76, stroke=A.INK, fill="#ffffff", rx=12)
    P(1351, 244, "answer correct", size=18, anchor="middle")
    M(1351, 272, "R_{ans} = 1", size=20, anchor="middle")
    P(1256, 318, "G = grounding,  S = structure", size=16, fill=A.GREEN)
    P(1256, 342, "values illustrative", size=16, fill=A.GRAY)
    P(420, 372, "state 2 lost track of the blue object; the final answer was still right", size=19, fill=A.MUTED)
    rows = [("Broadcast  (LaDi-RL)", ["Â = +", "Â = +", "Â = +"], A.GRAY_TILE, A.GRAY, "state 2 is reinforced"),
            ("State-measured  (CDR)", ["A_{1} > 0", "A_{2} < 0", "A_{3} > 0"], None, A.ORANGE, "state 2 is pushed down")]
    for r, (name, labs, fill, stroke, verdict) in enumerate(rows):
        y = 420 + r * 110
        P(64, y + 50, name, size=22, weight=700, fill=A.ORANGE if r else A.INK)
        for i, x in enumerate(xs):
            f = fill or ([A.ORANGE_MID, "#ffffff", A.ORANGE_MID][i])
            A.rect(x - 10, y + 10, 116, 64, stroke=stroke, fill=f, rx=8, sw=1.6)
            M(x + 48, y + 50, labs[i], size=20, anchor="middle")
        P(1256, y + 50, verdict, size=21, weight=700 if r else 400, fill=A.ORANGE if r else A.MUTED)
    A.rect(64, 660, 1472, 150, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
    M(96, 714, "A_{k} = r_{k} + γ V(s_{k+1}) − V(s_{k})", size=30)
    M(96, 760, "r_{k} is measured at state k; V is the learned value of the prefix s_{k} = (question, states 1..k).",
      size=20, fill=A.MUTED)
    M(96, 790, "Critics that see only the final reward just reshuffle it; measured r_{k} adds information.",
      size=20, fill=A.MUTED)


def s11():
    title(11, "Novelty 2: measurements that never read the answer",
          "Each committed state is checked against the scene itself, so the reward is dense without leaking the label.")
    # scene graph
    nodes = [(170, 300, "#d0574a"), (300, 240, "#4a7fc1"), (290, 380, "#c9a227")]
    for (ax, ay, _), (bx, by, _) in [(nodes[0], nodes[1]), (nodes[0], nodes[2]), (nodes[1], nodes[2])]:
        A.line([(ax, ay), (bx, by)], color=A.GRAY, sw=1.6)
    P(222, 254, "left of", size=15, anchor="middle", fill=A.MUTED)
    A.rect(110, 196, 236, 230, stroke=A.GRAY, fill="none", rx=10)
    for x, y, c in nodes:
        out.append(f'<circle cx="{x}" cy="{y}" r="24" fill="{c}" stroke="{A.GRAY}" stroke-width="1.2"/>')
    P(228, 452, "scene graph of the image", size=18, anchor="middle", fill=A.MUTED)
    A.latent_tile(150, 500, 96, 0.0, seed=700)
    M(198, 626, "state z^{(k)}", size=20, anchor="middle")
    cards = [
        ("R_{ground}", "Does the state point at the scene?", "cosine to fixed projection φ of scene features", A.GREEN),
        ("R_{struct}", "Does a probe read the right fact?", "probe g(z^{(k)}) vs scene predicate, such as object count", A.GREEN),
        ("R_{ans}", "Is the final answer right?", "the only term that reads the label; last state only", A.GREEN),
        ("c_{k}", "What did this state cost?", "1 + T_{k}: one commit plus its denoising steps", A.GRAY),
    ]
    for i, (sym, q, how, s) in enumerate(cards):
        y = 186 + i * 120
        A.rect(440, y, 640, 104, stroke=s, fill=A.GREEN_FILL if s == A.GREEN else A.GRAY_FILL, rx=10)
        M(466, y + 44, sym, size=26)
        P(600, y + 42, q, size=21, weight=700)
        M(600, y + 76, how, size=17, fill=A.MUTED)
    for ty in (226, 346):
        A.arrow([(346, 300), (436, ty)], color=A.GRAY, sw=1.4)
        A.arrow([(250, 548), (436, ty + 30)], color=A.BLUE, sw=1.4)
    M(760, 700, "r_{k} = λ_{a} R_{ans} + λ_{g} R_{ground} + λ_{s} R_{struct} − λ_{c} c_{k}", size=26, anchor="middle")
    A.rect(1120, 186, 416, 520, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
    P(1146, 232, "Answer-only control", size=24, weight=700, fill=A.ORANGE)
    M(1146, 272, "Same TD rule, λ_{g} = λ_{s} = 0.", size=20)
    para(1146, 320, [
        "If this control matches the full",
        "method, the gain came from the extra",
        "scene labels, not from crediting",
        "states. The claim needs both:",
    ], size=19)
    para(1170, 470, [
        "state-measured > broadcast",
        "state-measured > answer-only",
    ], size=21, gap=34)
    out.append(f'<rect x="1146" y="448" width="6" height="66" fill="{A.ORANGE}"/>')
    para(1146, 584, [
        "Held-out verifiers and task",
        "metrics guard against the policy",
        "gaming the probe.",
    ], size=19, fill=A.MUTED)


def s12():
    title(12, "Novelty 3: learn when to stop thinking, and when to stop refining",
          "Two Bernoulli actions inside the same policy, trained by the same per-state advantage.")
    cards = [
        ("π_{stop}", "add another state?", ["reads the question and the states so far", "decides before state k+1"]),
        ("π_{den}", "keep denoising this state?", ["reads the current noisy latent and t", "decides after at least one step"]),
    ]
    for i, (sym, q, rows) in enumerate(cards):
        y = 190 + i * 170
        A.rect(64, y, 640, 150, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
        A.diamond(108, y + 50, 22)
        M(146, y + 60, sym, size=28)
        P(250, y + 58, q, size=22, weight=700)
        para(96, y + 104, rows, size=19, fill=A.MUTED, gap=26, math=True)
    P(64, 560, "Compute per question", size=22, weight=700)
    grids = [("fixed", [4, 4, 4], A.GRAY_TILE), ("one state", [4, 0, 0], A.ORANGE_MID), ("early halt", [2, 4, 0], A.ORANGE_MID)]
    for g, (lab, fills, f) in enumerate(grids):
        gx = 64 + g * 220
        for k in range(3):
            for t in range(4):
                on = t < fills[k]
                A.rect(gx + t * 34, 584 + k * 34, 30, 30, stroke=(A.ORANGE if f != A.GRAY_TILE else A.GRAY) if on else A.GRAY_TILE,
                       fill=f if on else "#ffffff", rx=3)
        P(gx, 712, f"{lab}: C = {sum(fills)}", size=18, fill=A.MUTED)
    M(64, 770, "C(τ) = Σ_{k} (1 + T_{k}),  and  −λ_{c}(1 + T_{k})  sits inside r_{k}.", size=22)
    # schematic frontier
    px, py, pw, ph = 860, 210, 620, 480
    A.line([(px, py + ph), (px + pw, py + ph)], color=A.INK, sw=1.4)
    A.line([(px, py), (px, py + ph)], color=A.INK, sw=1.4)
    P(px + pw / 2, py + ph + 44, "inference compute per question", size=19, anchor="middle")
    out.append(f'<text x="{px - 24}" y="{py + ph / 2}" font-family="{A.FONT}" font-size="19" fill="{A.INK}" '
               f'text-anchor="middle" transform="rotate(-90 {px - 24} {py + ph / 2})">accuracy</text>')
    fixed = [(0.12, 0.30), (0.30, 0.48), (0.52, 0.58), (0.78, 0.63), (0.95, 0.65)]
    pts = [(px + u * pw, py + ph - v * ph) for u, v in fixed]
    A.line(pts, color=A.GRAY, sw=1.6, dash="6,4")
    for x, y in pts:
        out.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{A.GRAY_TILE}" stroke="{A.GRAY}" stroke-width="1.2"/>')
    learned = [(0.10, 0.42), (0.22, 0.58), (0.36, 0.66), (0.55, 0.70), (0.78, 0.72)]
    lp = [(px + u * pw, py + ph - v * ph) for u, v in learned]
    A.line(lp, color=A.ORANGE, sw=2.4)
    for x, y in lp:
        out.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{A.ORANGE_MID}" stroke="{A.ORANGE}" stroke-width="1.4"/>')
    P(pts[-1][0] - 10, pts[-1][1] + 34, "fixed (K, T) budgets", size=17, anchor="end", fill=A.MUTED)
    P(lp[0][0] + 10, lp[0][1] - 56, "learned stopping", size=18, fill=A.ORANGE, weight=700)
    A.rect(px + 20, py + 10, 340, 34, stroke=A.GRAY, fill="#ffffff", rx=6)
    P(px + 34, py + 34, "illustrative hypothesis, not data", size=17, fill=A.MUTED)


def s13():
    title(13, "Challenges, and how we guard against each",
          "Most of these were found by running the feasibility experiments, not anticipated in advance.")
    items = [
        ("The task saturates at one thought", "If one state already answers, there is nothing to credit.",
         "Gate: two states must beat one by more than 2 standard errors."),
        ("Shortcuts", "Binding task: one x-coordinate alone predicts “A left of B” about 75% of the time.",
         "Remove or beat the shortcut; report it as a negative control."),
        ("Signal versus seed noise", "Credit gaps of one or two points sit inside run-to-run variation.",
         "At least 5 seeds, binomial error bars, paired bootstrap."),
        ("Gaming the verifier, drift", "The policy may satisfy the probe without reasoning; latents may drift.",
         "Answer-only control, held-out verifiers, KL to a frozen copy."),
        ("Baselines are 8B and gated", "LaDi-RL and Uni-LaDiR need weights, data or code that is not public.",
         "Matched in-repo controls: same backbone, rollouts, horizon, init."),
        ("RL instability", "Small policy-gradient runs swing between steps.",
         "Advantage normalisation, value clipping, KL target, fallback to REINFORCE."),
    ]
    for i, (head, risk, fix) in enumerate(items):
        col, row = i % 3, i // 3
        x, y = 64 + col * 498, 182 + row * 322
        A.rect(x, y, 470, 300, stroke=A.GRAY, fill="#ffffff", rx=12)
        P(x + 22, y + 44, head, size=23, weight=700)
        words = risk.split()
        rows, cur = [], ""
        for wd in words:
            if len(cur) + len(wd) + 1 > 38:
                rows.append(cur)
                cur = wd
            else:
                cur = (cur + " " + wd).strip()
        rows.append(cur)
        para(x + 22, y + 88, rows, size=19, fill=A.MUTED)
        A.rect(x + 14, y + 196, 442, 90, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=8)
        words = fix.split()
        rows, cur = [], ""
        for wd in words:
            if len(cur) + len(wd) + 1 > 40:
                rows.append(cur)
                cur = wd
            else:
                cur = (cur + " " + wd).strip()
        rows.append(cur)
        para(x + 30, y + 232, rows, size=18, fill=A.INK)


def s14():
    title(14, "Evidence so far",
          "Frozen CLIP ViT-B/32 front-end on CLEVR; every method shares it. Validation accuracy; dashed line = majority class.")
    A.rect(64, 170, 720, 640, stroke=A.GRAY, fill="#ffffff", rx=12)
    P(90, 212, "Color existence, mean of 3 seeds", size=23, weight=700)
    P(90, 242, "n = 500 validation questions per seed", size=17, fill=A.MUTED)
    bars(140, 290, 540, 330, ["both stops", "state-meas.", "direct", "broadcast"], [0.613, 0.606, 0.590, 0.582],
         [A.ORANGE_MID, A.BLUE_MID, A.GRAY_TILE, A.GRAY_TILE], 0.50, 0.70, ref=0.558, ref_label="majority 0.558",
         subs=["cost 4", "cost 8", "cost 1", "cost 8"])
    para(90, 730, [
        "Learned stopping halves compute (8 → 4) at the same",
        "accuracy, on every seed. The credit gap is inside noise.",
    ], size=19)
    A.rect(816, 170, 720, 640, stroke=A.GRAY, fill="#ffffff", rx=12)
    P(842, 212, "Binding: “is color A left of color B?”", size=23, weight=700)
    P(842, 242, "scene-graph slots, one object per state, n = 1000, 1 seed", size=17, fill=A.MUTED)
    bars(892, 290, 540, 330, ["one state", "two states", "flat probe"], [0.745, 0.478, 0.518],
         [A.BLUE_MID, A.ORANGE_MID, A.GRAY_TILE], 0.40, 0.80, ref=0.509, ref_label="majority 0.509",
         subs=["K = 1", "K = 2", "all objects"])
    para(842, 730, [
        "One state wins with a one-coordinate shortcut. Two",
        "states have not learned to compare: gate not passed.",
    ], size=19)


def s15():
    title(15, "Expected results and the path to ICML 2027",
          "Each claim has a pass criterion fixed in advance; failing one is reported, not hidden.")
    claims = [
        ("H1  Credit", "state-measured > broadcast and > answer-only, at matched K and compute, beyond 2 SE over 5 seeds."),
        ("H2  Compute", "learned stopping dominates every fixed (K, T) budget and the training-free router."),
        ("H3  Causality", "swapping one state for a different-relation partner changes the answer more than noise or a matched swap."),
    ]
    for i, (head, body) in enumerate(claims):
        y = 176 + i * 136
        A.rect(64, y, 860, 122, stroke=A.ORANGE if i == 0 else A.BLUE, fill="#ffffff", rx=12, sw=1.6)
        P(88, y + 42, head, size=24, weight=700, fill=A.ORANGE if i == 0 else A.BLUE)
        words, rows, cur = body.split(), [], ""
        for wd in words:
            if len(cur) + len(wd) + 1 > 72:
                rows.append(cur)
                cur = wd
            else:
                cur = (cur + " " + wd).strip()
        rows.append(cur)
        para(88, y + 78, rows, size=19, fill=A.INK, gap=26)
    P(960, 210, "Milestones", size=24, weight=700)
    ms = [
        ("Oct", "task gate: two states beat one"),
        ("Nov", "credit comparison, 5 seeds"),
        ("Dec", "compute frontier + causal tests"),
        ("early Jan", "generalisation split, ablations"),
        ("late Jan", "paper, appendix, submit"),
    ]
    tx = 990
    A.line([(tx, 246), (tx, 510)], color=A.GRAY, sw=2)
    for i, (when, what) in enumerate(ms):
        y = 246 + i * 66
        out.append(f'<circle cx="{tx}" cy="{y}" r="9" fill="{A.ORANGE if i == 0 else "#ffffff"}" stroke="{A.ORANGE}" stroke-width="2"/>')
        P(tx + 26, y + 6, when, size=19, weight=700)
        P(tx + 26, y + 34, what, size=18, fill=A.MUTED)
    A.rect(64, 612, 1472, 200, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
    P(96, 660, "Take-home", size=26, weight=700, fill=A.ORANGE)
    para(96, 706, [
        "Continuous diffusion thoughts are already possible. CDR asks which thought deserves the credit, and when to stop.",
        "Learned stopping is already a stable result (half the compute, same accuracy). The credit claim is tested next,",
        "on a task where a second thought is truly needed, against matched controls.",
    ], size=22)


SLIDES = [s01, s02, s03, s04, s_grid, s_grid_read, s05, s06, s07, s08, s09, s10, s11, s12, s13, s14, s15]


def build(fn) -> str:
    out.clear()
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">')
    A.defs()
    out.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')
    fn()
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    dest = ROOT / "figures" / "slides"
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob("slide_*"):
        old.unlink()
    for i, fn in enumerate(SLIDES, start=1):
        CUR[0] = i
        (dest / f"slide_{i:02d}.svg").write_text(build(fn))
    print(dest)
