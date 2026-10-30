"""Explainer deck: causal and verifiable latent reasoning. Writes figures/interp/slide_XX.svg."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import architecture as A  # noqa: E402
import slides as S  # noqa: E402

W, H = 1600, 900
ROOT = Path(__file__).resolve().parents[2]
out = A.out
P, M, para = S.P, S.M, S.para
CUR = [0]
N = [0]
RED, BLUE_OBJ = "#d0574a", "#4a7fc1"


def title(head, kicker=None):
    P(64, 82, head, size=40, weight=700)
    if kicker:
        P(64, 124, kicker, size=22, fill=A.MUTED)
    A.line([(64, 146), (W - 64, 146)], color=A.GRAY_TILE, sw=1)
    P(64, H - 26, "Causal tests for latent reasoning", size=14, fill=A.GRAY)
    P(W - 64, H - 26, f"{CUR[0]} / {N[0]}", size=14, fill=A.GRAY, anchor="end")


def wrap(text, width):
    rows, cur = [], ""
    for wd in text.split():
        if len(cur) + len(wd) + 1 > width:
            rows.append(cur)
            cur = wd
        else:
            cur = (cur + " " + wd).strip()
    rows.append(cur)
    return rows


def person(cx, cy, label, accent=A.BLUE):
    out.append(f'<circle cx="{cx}" cy="{cy}" r="30" fill="{A.GRAY_FILL}" stroke="{A.INK}" stroke-width="1.6"/>')
    out.append(
        f'<path d="M{cx - 52},{cy + 112} Q{cx - 52},{cy + 44} {cx},{cy + 44} Q{cx + 52},{cy + 44} {cx + 52},{cy + 112} Z" '
        f'fill="{A.GRAY_FILL}" stroke="{A.INK}" stroke-width="1.6"/>'
    )
    P(cx, cy + 142, label, size=20, anchor="middle", weight=700, fill=accent)


def bubble(x, y, w, h, rows, stroke=A.GRAY, fill="#ffffff", tail=None, size=18, math=False):
    A.rect(x, y, w, h, stroke=stroke, fill=fill, rx=24, sw=1.6)
    if tail:
        tx, ty = tail
        out.append(f'<circle cx="{tx}" cy="{ty}" r="7" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
        out.append(f'<circle cx="{tx + (6 if tx < x + w / 2 else -6)}" cy="{ty + 18}" r="4" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>')
    para(x + 22, y + 36, rows, size=size, math=math)


def mini_scene(x, y, w, h, red_x, blue_x, label=None, frame=A.GRAY):
    A.rect(x, y, w, h, stroke=frame, fill=A.GRAY_FILL, rx=10, sw=1.4)
    out.append(f'<circle cx="{x + red_x * w}" cy="{y + h * 0.58}" r="{h * 0.16}" fill="{RED}" stroke="{A.GRAY}"/>')
    s = h * 0.3
    out.append(f'<rect x="{x + blue_x * w - s / 2}" y="{y + h * 0.58 - s / 2}" width="{s}" height="{s}" fill="{BLUE_OBJ}" stroke="{A.GRAY}"/>')
    if label:
        P(x + w / 2, y + h + 26, label, size=17, anchor="middle", fill=A.MUTED)


def answer_chip(x, y, text, ok=True, w=86):
    A.rect(x, y, w, 44, stroke=A.GREEN if ok else RED, fill=A.GREEN_FILL if ok else "#fbe9e7", rx=22, sw=1.6)
    P(x + w / 2, y + 30, text, size=21, anchor="middle", weight=700)


def callout(y, head, body, h=110, color=A.ORANGE):
    A.rect(64, y, W - 128, h, stroke=color, fill=A.ORANGE_FILL if color == A.ORANGE else A.GRAY_FILL, rx=12, sw=2)
    P(96, y + 44, head, size=24, weight=700, fill=color)
    if body:
        P(96, y + 80, body, size=20)


# ---------------------------------------------------------------- slides


def s_title():
    P(W / 2, 250, "Is the thought doing the work?", size=60, weight=700, anchor="middle")
    P(W / 2, 312, "Causal and verifiable tests for latent reasoning", size=32, anchor="middle", fill=A.MUTED)
    mini_scene(340, 420, 260, 150, 0.3, 0.7, "original")
    A.arrow([(620, 495), (700, 495)], color=A.INK, sw=2)
    P(660, 480, "what if?", size=17, anchor="middle", fill=A.ORANGE)
    mini_scene(720, 420, 260, 150, 0.3, 0.1, "one fact changed: blue moved")
    A.arrow([(1000, 495), (1080, 495)], color=A.INK, sw=2)
    for i in range(2):
        A.latent_tile(1100 + i * 80, 470, 56, 0.0, seed=40 + i)
    out.append(f'<rect x="1176" y="464" width="68" height="68" rx="8" fill="none" stroke="{A.ORANGE}" stroke-width="2.4"/>')
    P(1170, 570, "swap one thought", size=17, anchor="middle", fill=A.ORANGE)
    P(W / 2, 700, "From a five-year-old's version to the formal problem, the literature, and the first experiment",
      size=21, anchor="middle", fill=A.MUTED)
    P(W - 64, H - 26, f"1 / {N[0]}", size=14, fill=A.GRAY, anchor="end")


def s_kids():
    title("Two students, the same right answer",
          "Question: is the red ball left of the blue box? Both students say yes.")
    mini_scene(620, 170, 360, 150, 0.3, 0.7)
    person(400, 520, "Student A")
    person(1200, 520, "Student B", accent=A.GRAY)
    bubble(150, 340, 420, 124, ["red is at 1.2, blue is at 3.0", "1.2 is smaller than 3.0, so: yes"], stroke=A.BLUE,
           tail=(400, 480), size=21)
    bubble(1030, 340, 420, 124, ["red is far to the left, and far-left", "things are usually left: yes"],
           stroke=A.GRAY, tail=(1200, 480), size=21)
    answer_chip(476, 590, "yes")
    answer_chip(1276, 590, "yes")
    callout(720, "From the answers alone, the teacher cannot tell who understood.",
            "Student B's rule is a shortcut. In our binding task that exact shortcut is right about 75% of the time.")


def s_whatif():
    title("The what-if game",
          "Change only the fact the question is about, keep everything else, and ask again.")
    mini_scene(240, 190, 340, 160, 0.3, 0.7, "original: correct answer yes")
    A.arrow([(600, 270), (1000, 270)], color=A.ORANGE, sw=2.4)
    P(800, 254, "move blue to the far left; nothing else changes", size=19, anchor="middle", fill=A.ORANGE)
    mini_scene(1020, 190, 340, 160, 0.3, 0.1, "twin: correct answer no", frame=A.ORANGE)
    rows = [("Student A", "no", True, "followed the change: used both positions", A.BLUE),
            ("Student B", "yes", False, "did not follow: red is still far left, so the shortcut still says yes", A.GRAY)]
    for i, (who, ans, ok, why, col) in enumerate(rows):
        y = 420 + i * 100
        P(240, y + 30, who, size=24, weight=700, fill=col)
        answer_chip(420, y, ans, ok=ok)
        P(540, y + 30, why, size=21, fill=A.MUTED)
    A.rect(64, 650, 1472, 170, stroke=A.GRAY, fill=A.GRAY_FILL, rx=12)
    P(96, 696, "Two checks make the game fair", size=24, weight=700)
    para(96, 740, [
        "1. A change that matters (blue moves across red) should flip the answer, to the answer the new picture deserves.",
        "2. A change that does not matter (blue moves but stays right of red, or a far-away third block) should not.",
    ], size=21)


def s_swap():
    title("With a model we can do more: swap one of its thoughts",
          "Run the original and the twin. Put one thought from the twin into the original. Watch the answer.")
    rows = [("original", 0.3, 0.7, ["red is at 0.3", "blue is at 0.7"], "yes", A.BLUE, 210),
            ("twin", 0.3, 0.1, ["red is at 0.3", "blue is at 0.1"], "no", A.ORANGE, 440)]
    for name, rx, bx, thoughts, ans, col, y in rows:
        mini_scene(80, y, 220, 120, rx, bx, None, frame=col)
        P(190, y + 150, name, size=18, anchor="middle", fill=col, weight=700)
        A.arrow([(310, y + 60), (360, y + 60)], color=A.INK, sw=2)
        for i, t in enumerate(thoughts):
            x = 370 + i * 300
            A.rect(x, y + 14, 260, 92, stroke=col, fill="#ffffff", rx=46, sw=1.8)
            P(x + 130, y + 52, f"thought {i + 1}", size=16, anchor="middle", fill=A.MUTED)
            P(x + 130, y + 80, t, size=19, anchor="middle")
            if i == 0:
                A.arrow([(x + 262, y + 60), (x + 296, y + 60)], color=A.INK, sw=2)
        A.arrow([(932, y + 60), (980, y + 60)], color=A.INK, sw=2)
        answer_chip(990, y + 38, ans, ok=True)
    A.arrow([(800, 452), (800, 330)], color=A.ORANGE, sw=2.6, dash="7,4")
    P(812, 398, "swap thought 2 into the original", size=18, fill=A.ORANGE, weight=700)
    A.rect(1130, 196, 406, 360, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
    P(1154, 238, "Read the result", size=24, weight=700, fill=A.ORANGE)
    para(1154, 282, [
        "Answer becomes no:",
        "thought 2 carried where blue is,",
        "and the answer used it.",
    ], size=19)
    para(1154, 404, [
        "Answer stays yes:",
        "thought 2 was decoration, or",
        "the answer came from elsewhere.",
    ], size=19)
    callout(640, "This is an intervention: change one thing, hold the rest fixed, measure the effect.",
            "It is how a scientist tests a cause. Accuracy only watches; an intervention asks.")


def s_unreadable():
    title("Why models make this hard: their thoughts are not words",
          "A written chain of thought can at least be read. A latent chain cannot.")
    A.rect(64, 180, 700, 420, stroke=A.GRAY, fill="#ffffff", rx=12)
    P(90, 222, "Text chain-of-thought", size=24, weight=700)
    x = 90
    for wd in ["red", "at", "1.2,", "blue", "at", "3.0,", "so", "yes"]:
        x += S.tok(x, 252, wd, "answer" if wd == "yes" else "gen", h=40, size=18) + 6
    para(90, 352, [
        "Readable, but not always honest: models can",
        "write one reason and use another (Turpin et al.,",
        "2023), and editing the written steps often does",
        "not change the answer (Lanham et al., 2023).",
    ], size=22, fill=A.MUTED)
    A.rect(836, 180, 700, 420, stroke=A.BLUE, fill="#ffffff", rx=12)
    P(862, 222, "Latent chain (Coconut, LaDiR, CDR)", size=24, weight=700, fill=A.BLUE)
    for i in range(4):
        A.latent_tile(862 + i * 112, 250, 76, 0.0, seed=70 + i)
        if i < 3:
            A.arrow([(942 + i * 112, 288), (970 + i * 112, 288)], color=A.INK, sw=1.6)
    A.rect(1316, 258, 80, 58, stroke=A.GREEN, fill=A.GREEN_FILL, rx=28)
    P(1356, 295, "yes", size=19, anchor="middle", weight=700)
    para(862, 382, [
        "Cheaper and can hold geometry, but there is",
        "nothing to read. The window that text gave us,",
        "imperfect as it was, is gone (Aswal et al.,",
        "2026; Engels et al., 2026).",
    ], size=22, fill=A.MUTED)
    callout(640, "So we cannot read the thought. We can only test it.",
            "That is why causal tests, not visual inspection, have to be the standard for latent reasoning.")


def s_graph():
    title("Concept 1: the intermediate variable c, and the shortcut",
          "Write down how the task works, then ask whether the model's computation has the same shape.")
    P(110, 200, "How the task works", size=24, weight=700)

    def node(x, y, lab, stroke=A.INK, fill="#ffffff", w=150):
        A.rect(x - w / 2, y - 32, w, 64, stroke=stroke, fill=fill, rx=32, sw=1.8)
        M(x, y + 8, lab, size=22, anchor="middle")

    node(200, 300, "x")
    node(420, 300, "c", stroke=A.ORANGE, fill=A.ORANGE_FILL)
    node(640, 300, "y^{*} = g(c )", w=180)
    A.arrow([(276, 300), (343, 300)], color=A.INK, sw=2)
    A.arrow([(496, 300), (548, 300)], color=A.INK, sw=2)
    para(110, 380, [
        "x: image and question",
        "c: what must be worked out (both positions)",
        "y*: the answer that follows from c",
    ], size=19, fill=A.MUTED, math=True)
    A.line([(800, 180), (800, 560)], color=A.GRAY_TILE, sw=1)
    P(860, 200, "What the model might do", size=24, weight=700)
    node(940, 300, "x", w=110)
    for i, lab in enumerate(["z^{(1)}", "z^{(2)}"]):
        node(1110 + i * 160, 300, lab, stroke=A.BLUE, fill=A.BLUE_FILL, w=110)
    node(1440, 300, "ŷ", w=100)
    A.arrow([(996, 300), (1053, 300)], color=A.INK, sw=2)
    A.arrow([(1166, 300), (1213, 300)], color=A.INK, sw=2)
    A.arrow([(1326, 300), (1388, 300)], color=A.INK, sw=2)
    out.append(f'<path d="M940,334 Q940,460 1190,460 Q1440,460 1440,338" fill="none" stroke="{RED}" stroke-width="2" '
               f'stroke-dasharray="7,5" marker-end="url(#a-ink)"/>')
    P(1190, 488, "shortcut: one coordinate straight to the answer", size=18, anchor="middle", fill=RED)
    para(860, 530, ["Question: do the states carry c, and does ŷ", "depend on c through them?"], size=19, math=True)
    A.rect(64, 620, 1472, 200, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
    P(96, 664, "A real example from our runs", size=24, weight=700, fill=A.ORANGE)
    para(96, 704, [
        "Binding task: “is color A left of color B?”, one object read per state.",
        "Knowing only A's position predicts the answer about 75% of the time. A one-state model reached 0.745:",
        "exactly the shortcut, with no comparison. Accuracy looked good; the reasoning was not there.",
    ], size=20)


def s_probe():
    title("Concept 2: readable is not the same as used",
          "A probe asks “is the information there?”. An intervention asks “does the answer depend on it?”.")
    x0, y0, cw, ch = 380, 210, 520, 230
    P(x0 + cw / 2, y0 - 20, "the answer depends on it", size=20, anchor="middle", weight=700)
    P(x0 + cw * 1.5, y0 - 20, "the answer ignores it", size=20, anchor="middle", weight=700)
    for r, lab in enumerate(["a probe can read c", "a probe cannot read c"]):
        P(x0 - 20, y0 + ch * r + ch / 2 + 6, lab, size=20, anchor="end", weight=700)
    cells = [
        ("used and readable", "the hope: a thought we can", "check and that does the work", A.GREEN, A.GREEN_FILL),
        ("readable, not used", "a carrier: the answer was", "settled before the chain began", RED, "#fbe9e7"),
        ("used, not readable", "distributed: a linear probe", "misses it, interventions do not", A.BLUE, A.BLUE_FILL),
        ("neither", "inert or a placeholder", "slot: extra positions only", A.GRAY, A.GRAY_FILL),
    ]
    for i, (head, l1, l2, s, f) in enumerate(cells):
        r, c = divmod(i, 2)
        x, y = x0 + c * cw, y0 + r * ch
        A.rect(x + 6, y + 6, cw - 12, ch - 12, stroke=s, fill=f, rx=12, sw=1.8)
        P(x + 30, y + 60, head, size=24, weight=700)
        para(x + 30, y + 110, [l1, l2], size=19, fill=A.MUTED)
    A.rect(64, 700, 1472, 120, stroke=A.GRAY, fill=A.GRAY_FILL, rx=12)
    para(96, 744, [
        "Known since probing studies (Ravichander et al., 2021; Elazar et al., 2021). For latent reasoning, Qiu et al. (2026) find",
        "the chains with the most readable content are often the ones the model does not rely on.",
    ], size=20)


def s_ladder():
    title("Concept 3: a ladder of interventions, from blunt to precise",
          "Each rung answers a sharper question. Most latent-reasoning studies use rungs 1 to 3; rung 4 exists only in text.")
    rungs = [
        ("1  Delete the chain", "Is the chain needed at all?", "says nothing about what it holds",
         "Dilgren & Wiegreffe 2026; Qiu et al. 2026", "delete"),
        ("2  Replace with noise or the mean", "Does content matter, or only the extra positions?",
         "noise can push states off the learned manifold", "Cui et al. 2026; Qiu et al. 2026", "noise"),
        ("3  Swap with a random other problem", "Does this content matter for this answer?",
         "cannot say which fact mattered", "Zhang et al. 2025; Aswal et al. 2026; Qiu et al. 2026", "donor"),
        ("4  Swap with a twin that differs only in c", "Does this state carry c, and does the answer move",
         "where c says it should?", "Geiger et al. 2023 (interchange); Qiu et al. 2026 (text twin edit)", "twin"),
    ]
    for i, (head, q, limit, cite, kind) in enumerate(rungs):
        y = 176 + i * 162
        ours = kind == "twin"
        A.rect(64, y, 1472, 146, stroke=A.ORANGE if ours else A.GRAY, fill=A.ORANGE_FILL if ours else "#ffffff",
               rx=12, sw=2 if ours else 1.4)
        for k in range(3):
            tx = 96 + k * 72
            if kind == "delete":
                A.rect(tx, y + 44, 56, 56, stroke=A.GRAY_TILE, fill="#ffffff", rx=4, sw=1.2, dash="4,3")
            elif kind == "noise" and k == 1:
                A.latent_tile(tx, y + 44, 56, 1.0, seed=300 + i)
            elif kind == "donor" and k == 1:
                A.rect(tx, y + 44, 56, 56, stroke=A.GRAY, fill=A.GRAY_TILE, rx=4)
                P(tx + 28, y + 80, "other", size=13, anchor="middle")
            elif kind == "twin" and k == 1:
                A.latent_tile(tx, y + 44, 56, 0.0, seed=900)
                out.append(f'<rect x="{tx - 4}" y="{y + 40}" width="64" height="64" rx="6" fill="none" stroke="{A.ORANGE}" stroke-width="2.6"/>')
            else:
                A.latent_tile(tx, y + 44, 56, 0.0, seed=310 + i * 3 + k)
        P(340, y + 46, head, size=23, weight=700, fill=A.ORANGE if ours else A.INK)
        P(340, y + 82, q + ("" if not ours else ""), size=19)
        P(340, y + 112, limit, size=18, fill=A.MUTED if not ours else A.INK)
        P(1510, y + 46, cite, size=15, anchor="end", fill=A.MUTED)


def s_interchange():
    title("Concept 4: the twin-swap test, step by step",
          "Base input x and twin x′ differ only in c. Their correct answers differ. Swap state k and decode.")
    for r, (name, rx, bx, ans, col, y) in enumerate([("base x", 0.25, 0.75, "yes", A.BLUE, 196),
                                                      ("twin x′", 0.45, 0.1, "no", A.ORANGE, 406)]):
        mini_scene(80, y, 200, 110, rx, bx, None, frame=col)
        P(180, y + 140, name, size=19, anchor="middle", fill=col, weight=700)
        A.arrow([(290, y + 55), (340, y + 55)], color=A.INK, sw=2)
        for k in range(2):
            A.latent_tile(350 + k * 120, y + 18, 74, 0.0, seed=500 + r * 10 + k)
            M(387 + k * 120, y + 122, f"z^{{({k + 1})}}" if r == 0 else f"z′^{{({k + 1})}}", size=20, anchor="middle")
            if k == 0:
                A.arrow([(428, y + 55), (466, y + 55)], color=A.INK, sw=1.8)
        A.arrow([(548, y + 55), (600, y + 55)], color=A.INK, sw=2)
        answer_chip(606, y + 33, ans)
    A.arrow([(507, 414), (507, 316)], color=A.ORANGE, sw=2.6, dash="7,4")
    P(520, 372, "take z′(2)", size=17, fill=A.ORANGE, weight=700)
    A.rect(760, 196, 776, 330, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
    P(790, 238, "Intervened run", size=24, weight=700, fill=A.ORANGE)
    A.latent_tile(800, 262, 74, 0.0, seed=500)
    A.latent_tile(920, 262, 74, 0.0, seed=511)
    out.append(f'<rect x="916" y="258" width="82" height="82" rx="8" fill="none" stroke="{A.ORANGE}" stroke-width="2.6"/>')
    M(837, 366, "z^{(1)}", size=20, anchor="middle")
    M(957, 366, "z′^{(2)}", size=20, anchor="middle")
    A.arrow([(1000, 300), (1052, 300)], color=A.INK, sw=2)
    A.rect(1058, 276, 120, 48, stroke=A.BLUE, fill=A.BLUE_FILL, rx=8)
    P(1118, 307, "decoder", size=18, anchor="middle")
    A.arrow([(1178, 300), (1222, 300)], color=A.INK, sw=2)
    A.rect(1228, 278, 70, 44, stroke=A.INK, fill="#ffffff", rx=22)
    M(1263, 307, "ŷ_{swap}", size=18, anchor="middle")
    para(790, 420, [
        "Pass: ŷ_swap equals the twin's correct answer (no).",
        "Fail: ŷ_swap stays yes, or flips at random.",
    ], size=20, math=False)
    A.rect(64, 600, 1472, 220, stroke=A.GRAY, fill="#ffffff", rx=12)
    P(96, 644, "The score", size=24, weight=700)
    M(96, 704, "IIA_{k} = P[ ŷ(x; do(z^{(k)} = z′^{(k)})) = y^{*}(x′) ]", size=28)
    para(96, 752, [
        "Interchange intervention accuracy (Geiger et al.): how often the swap moves the answer to the one the twin deserves.",
        "Scored by direction, not by “did anything change”. Averaged over denoising noise, since diffusion states are sampled.",
    ], size=18, fill=A.MUTED)


def s_controls():
    title("Concept 5: the controls that make a flip mean something",
          "A flip is evidence only next to swaps that should not flip.")
    hdr = ["Swap state k with", "Expected answer", "If this fails, it means"]
    rows = [
        ("twin with c changed", "flips to the twin's answer", "state k does not carry c, or the answer ignores it"),
        ("twin with c the same", "stays", "the swap breaks things generically"),
        ("noise of the same size", "stays", "the state is fragile, not informative"),
        ("twin with an irrelevant change", "stays", "state k carries the wrong thing (not c)"),
        ("each other state j ≠ k", "follows its own content", "c is spread out, or stored in another state"),
    ]
    xs = [96, 600, 960]
    y = 200
    for j, hd in enumerate(hdr):
        P(xs[j], y, hd, size=21, weight=700)
    for i, (a, b, c) in enumerate(rows):
        yy = y + 64 + i * 92
        A.rect(64, yy - 40, 1472, 80, stroke=A.ORANGE if i == 0 else A.GRAY_TILE,
               fill=A.ORANGE_FILL if i == 0 else "#ffffff", rx=10, sw=1.6 if i == 0 else 1)
        M(xs[0], yy + 6, a, size=20, weight=700 if i == 0 else 400)
        P(xs[1], yy + 6, b, size=20, fill=A.GREEN if b.startswith("flips") or b.startswith("follows") else A.INK,
          weight=700)
        P(xs[2], yy + 6, c, size=19, fill=A.MUTED)
    P(96, 780, "The claim “state k computes c” needs row 1 high and rows 2–4 low, for that k, at matched accuracy.",
      size=21, weight=700)
    P(96, 816, "This is the protocol already sketched in cdr/causal.py; the factor it splits on must be c itself.",
      size=18, fill=A.MUTED)


def s_clocks():
    title("Concept 6: in diffusion, there are two places to intervene",
          "A committed thought z(k), or the noisy latent at step t on the way to it. Only diffusion has the second.")
    gx, gy, cell = 120, 200, 70
    for k in range(3):
        for t in range(4):
            xx, yy = gx + k * 140, gy + t * 92
            A.latent_tile(xx, yy, cell, [1.0, 0.66, 0.33, 0.0][t], seed=700 + k * 4 + t)
            if t < 3:
                A.arrow([(xx + cell / 2, yy + cell + 2), (xx + cell / 2, yy + 90)], color=A.INK, sw=1.4)
        M(gx + k * 140 + cell / 2, gy + 4 * 92 + 10, f"z^{{({k + 1})}}", size=20, anchor="middle")
    out.append(f'<rect x="{gx + 140 - 6}" y="{gy + 3 * 92 - 6}" width="{cell + 12}" height="{cell + 12}" rx="8" fill="none" stroke="{A.ORANGE}" stroke-width="2.6"/>')
    out.append(f'<rect x="{gx + 140 - 6}" y="{gy + 1 * 92 - 6}" width="{cell + 12}" height="{cell + 12}" rx="8" fill="none" stroke="{A.BLUE}" stroke-width="2.6" stroke-dasharray="6,4"/>')
    M(gx - 20, gy + 40, "t = T", size=17, anchor="end", fill=A.MUTED)
    M(gx - 20, gy + 3 * 92 + 40, "t = 0", size=17, anchor="end", fill=A.MUTED)
    P(gx + 450, gy + 300, "orange: swap the committed state", size=18, fill=A.ORANGE, anchor="start")
    P(gx + 450, gy + 120, "blue: swap at noise level t,", size=18, fill=A.BLUE)
    P(gx + 450, gy + 144, "then keep denoising", size=18, fill=A.BLUE)
    px, py, pw, ph = 1020, 210, 480, 330
    A.line([(px, py + ph), (px + pw, py + ph)], color=A.INK, sw=1.4)
    A.line([(px, py), (px, py + ph)], color=A.INK, sw=1.4)
    P(px + pw / 2, py + ph + 40, "step t where the twin's latent is swapped in", size=17, anchor="middle")
    P(px + 8, py + ph + 22, "T (noise)", size=15, fill=A.MUTED)
    P(px + pw - 8, py + ph + 22, "0 (committed)", size=15, anchor="end", fill=A.MUTED)
    out.append(f'<text x="{px - 20}" y="{py + ph / 2}" font-family="{A.FONT}" font-size="17" fill="{A.INK}" '
               f'text-anchor="middle" transform="rotate(-90 {px - 20} {py + ph / 2})">IIA</text>')
    pts = []
    for i in range(41):
        u = i / 40
        v = 0.08 + 0.82 / (1 + math.exp(-12 * (u - 0.55)))
        pts.append((px + u * pw, py + ph - v * ph))
    A.line(pts, color=A.ORANGE, sw=2.4)
    cx = px + 0.55 * pw
    A.line([(cx, py + 20), (cx, py + ph)], color=A.GRAY, dash="5,4", sw=1.2)
    M(cx - 10, py + 60, "t^{*}: c is decided here", size=17, fill=A.ORANGE, anchor="end")
    A.rect(px + 10, py - 6, 250, 30, stroke=A.GRAY, fill="#ffffff", rx=6)
    P(px + 22, py + 15, "hypothetical curve, not data", size=15, fill=A.MUTED)
    callout(660, "A new quantity: the commitment step t* at which the thought fixes c.",
            "Hypothesis: early swaps are overwritten by the input, late swaps stick. Where the curve rises says when reasoning happens.",
            h=120)


def s_formal():
    title("The problem, stated formally",
          "Everything on the earlier slides, in the notation of the CDR codebase.")
    A.rect(64, 170, 900, 660, stroke=A.GRAY, fill="#ffffff", rx=12)
    lines = [
        ("Task", None),
        ("c = f(x),   y^{*} = g(c )", "c is known from the scene graph"),
        ("x′ = x with c → c′, all else fixed,   y^{*}(x′) = g(c′)", "a twin"),
        ("Model", None),
        ("z^{(k)} ~ π_{θ}(· | x, z^{(<k)}),  sampled by z_{T} → … → z_{0}", ""),
        ("ŷ = D(h, z^{(1:K)})", ""),
        ("Scores for state k", None),
        ("IIA_{k} = E_{x, x′, ε}[ 1( ŷ(x; do(z^{(k)} = z′^{(k)})) = y^{*}(x′) ) ]", "pairs with y*(x′) ≠ y*(x)"),
        ("Stay_{k} = E[ 1( ŷ(x; do(z^{(k)} = z″^{(k)})) = ŷ(x) ) ]", "z″ from a same-c twin"),
        ("Noise_{k},  Off_{k}", "matched-norm noise, irrelevant edit"),
        ("IIA_{k, t}", "swap at noise level t, finish denoising"),
    ]
    y = 214
    for txt, note in lines:
        if note is None:
            P(92, y, txt, size=22, weight=700, fill=A.BLUE)
            y += 40
            continue
        M(110, y, txt, size=20)
        if note:
            P(930, y, note, size=15, anchor="end", fill=A.MUTED)
        y += 50
    A.rect(990, 170, 546, 660, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
    P(1016, 214, "What we want to establish", size=22, weight=700, fill=A.ORANGE)
    hyp = [
        ("H1", "Some state k has IIA_{k} high while Stay_{k},"),
        ("", "Noise_{k} and Off_{k} stay low."),
        ("H2", "Two models with the same accuracy can have"),
        ("", "very different IIA: the test separates"),
        ("", "shortcuts from computation."),
        ("H3", "IIA_{k, t} rises at a commitment step t*,"),
        ("", "which differs across tasks and models."),
        ("H4", "The training signal shapes IIA: per-state"),
        ("", "credit raises it, broadcast outcome"),
        ("", "rewards may not."),
    ]
    y = 262
    for tag, txt in hyp:
        if tag:
            y += 14
            P(1016, y, tag, size=20, weight=700, fill=A.ORANGE)
        M(1070, y, txt, size=18)
        y += 30
    P(1016, 800, "Δ ≠ 0 alone is not the claim.", size=19, weight=700)


def s_literature():
    title("Where this sits in the literature",
          "Rows: kind of reasoner. Columns: strength of evidence. The right-hand cells are recent and almost all text-only.")
    cols = ["Accuracy only", "Probes, readability", "Generic interventions:\ndelete, noise, random donor",
            "Twin with known c,\nscored by direction"]
    rows = [
        ("Text chain-of-thought", ["many", "many", "Lanham et al. 2023", "Turpin et al. 2023 (biased inputs)"],
         ["yes", "yes", "yes", "part"]),
        ("Autoregressive latent\n(Coconut, CODI, SIM-CoT)", ["Hao et al. 2024", "Rizvi-Martel 2026; Qiu 2026",
                                                              "Zhang 2025; Aswal 2026; Qiu 2026", "Qiu 2026: text twin edit"],
         ["yes", "yes", "yes", "part"]),
        ("Text diffusion\n(DiffusionGemma)", ["Google DeepMind 2026", "Engels et al. 2026", "Engels 2026: bottleneck ablation",
                                              "open: listed as future work"], ["yes", "yes", "part", "no"]),
        ("Latent diffusion, multimodal\n(LaDiR, Uni-LaDiR, CDR)", ["Kang et al. 2025, 2026", "none found",
                                                                   "Uni-LaDiR: whole-chain zero, shuffle", "open: this work"],
         ["yes", "no", "part", "no"]),
    ]
    x0, c0, cw, y0, rh = 64, 330, 290, 170, 146
    for j, hd in enumerate(cols):
        for li, part in enumerate(hd.split("\n")):
            P(x0 + c0 + j * cw + cw / 2, y0 + 10 + li * 24, part, size=18, anchor="middle", weight=700)
    for i, (name, cells, marks) in enumerate(rows):
        y = y0 + 64 + i * rh
        last = i == 3
        A.rect(x0, y, W - 128, rh - 12, stroke=A.ORANGE if last else A.GRAY_TILE,
               fill=A.ORANGE_FILL if last else "#ffffff", rx=10, sw=2 if last else 1)
        for li, part in enumerate(name.split("\n")):
            P(x0 + 18, y + 54 + li * 26, part, size=19, weight=700, fill=A.ORANGE if last and li == 0 else A.INK)
        for j, (c, m) in enumerate(zip(cells, marks)):
            cx = x0 + c0 + j * cw + cw / 2
            S.check(cx, y + 42, m, r=14)
            for li, part in enumerate(S.wrap(c, 30) if hasattr(S, "wrap") else wrap(c, 30)):
                P(cx, y + 90 + li * 22, part, size=15, anchor="middle",
                  fill=A.ORANGE if c.startswith("open") else A.MUTED, weight=700 if c.startswith("open") else 400)
    P(64, 848, "Filled: done. Half: partial (different setting, or not scored by direction). Empty: not done.",
      size=15, fill=A.MUTED)


def s_novelty():
    title("What is new here",
          "Four contributions, each stated against its closest prior work. To be confirmed by a full novelty audit.")
    items = [
        ("N1  Twins with a known c, in images", "Closest: random donors (Zhang 2025); a text twin edit scored by whether the answer follows it (Qiu 2026).",
         "New: one-object visual edits with the intermediate fact c known, same-c and irrelevant-edit controls, and the effect localized to one state."),
        ("N2  Two clocks: where c lives in diffusion", "Closest: DiffusionGemma lists patching across denoising steps as future work (Engels 2026).",
         "New: intervene on committed states k and on noise levels t of continuous latents; measure the commitment step t*."),
        ("N3  Does the training signal decide causal use?", "Closest: per-step supervision installs reliance (Qiu 2026); outcome RL may make latents opaque (Engels 2026).",
         "New: broadcast outcome RL versus per-state credit, compared on IIA at matched accuracy. This ties the test to CDR."),
        ("N4  Shortcut-calibrated tasks", "Closest: biased-answer datasets (Zhang 2025; Turpin 2023).",
         "New: tasks where the shortcut's exact success rate is known (one coordinate: 0.75), so accuracy-matched models can be ranked by causal use."),
    ]
    for i, (head, prior, new) in enumerate(items):
        col, row = i % 2, i // 2
        x, y = 64 + col * 744, 176 + row * 326
        A.rect(x, y, 728, 306, stroke=A.ORANGE, fill="#ffffff", rx=12, sw=2)
        P(x + 24, y + 44, head, size=23, weight=700, fill=A.ORANGE)
        para(x + 24, y + 88, wrap(prior, 60), size=18, fill=A.MUTED, gap=25)
        A.rect(x + 16, y + 150, 696, 140, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=8)
        para(x + 34, y + 188, wrap(new, 58), size=20, gap=29)


def s_why():
    title("Why this problem is worth solving",
          "Four reasons, from the most practical to the most scientific.")
    items = [
        ("Accuracy cannot see it", "Two models at 0.75 can be one that compares and one that guesses from a single position. Only an intervention tells them apart."),
        ("Oversight", "Text chains are imperfect windows; latent chains remove them. Engels et al. (2026) caution that heavy outcome RL could make latents more opaque still."),
        ("Generalisation", "Shortcuts break when the correlation breaks. A model whose states carry c should transfer to new layouts; a shortcut model should not."),
        ("Better science of architectures", "A new latent reasoner is usually judged by accuracy. A causal score says whether the extra machinery actually reasons."),
    ]
    for i, (head, body) in enumerate(items):
        col, row = i % 2, i // 2
        x, y = 64 + col * 744, 180 + row * 330
        A.rect(x, y, 728, 300, stroke=A.GRAY, fill="#ffffff", rx=12)
        out.append(f'<circle cx="{x + 52}" cy="{y + 58}" r="26" fill="{A.ORANGE_FILL}" stroke="{A.ORANGE}" stroke-width="2"/>')
        P(x + 52, y + 66, str(i + 1), size=22, anchor="middle", weight=700, fill=A.ORANGE)
        P(x + 96, y + 66, head, size=25, weight=700)
        para(x + 32, y + 132, wrap(body, 52), size=23, fill=A.INK, gap=34)


def s_hard():
    title("Why it is hard",
          "Each difficulty, and how the design answers it.")
    items = [
        ("Distributed meaning", "No single dimension means “blue's position”.", "Swap whole states between twins, not dimensions."),
        ("Readable is not used", "Probes find information the model ignores.", "Score by intervention; probes only as a guide."),
        ("Off-manifold edits", "Noise or mean vectors create states the model never sees.", "Swap in real states from real twins."),
        ("Exact twins are scarce", "Real photos cannot be edited one fact at a time.", "Scene graphs and rendered CLEVR scenes: move one object."),
        ("Randomness", "Diffusion states are sampled; answers vary without any swap.", "Fix noise seeds; average over draws; report spread."),
        ("Redundancy and bypass", "c may be stored twice, or the decoder may read the input directly.", "Swap each state and both; block the input path in the decoder."),
    ]
    for i, (head, prob, fix) in enumerate(items):
        col, row = i % 3, i // 3
        x, y = 64 + col * 498, 180 + row * 326
        A.rect(x, y, 470, 304, stroke=A.GRAY, fill="#ffffff", rx=12)
        P(x + 22, y + 44, head, size=23, weight=700)
        para(x + 22, y + 90, wrap(prob, 36), size=21, fill=A.MUTED)
        A.rect(x + 14, y + 190, 442, 98, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=8)
        para(x + 30, y + 228, wrap(fix, 38), size=19)


def s_leverage():
    title("What solving it unlocks",
          "The causal score is a measuring instrument. Once it exists, other problems can use it.")
    cx, cy = 800, 490
    A.rect(cx - 170, cy - 60, 340, 120, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=60, sw=2.4)
    P(cx, cy - 6, "twin-swap causal score", size=24, anchor="middle", weight=700, fill=A.ORANGE)
    M(cx, cy + 28, "IIA_{k} and IIA_{k, t}", size=19, anchor="middle")
    spokes = [
        (300, 262, "Credit assignment (CDR)", ["does per-state credit raise", "causal use? a target metric"]),
        (800, 262, "Learned stopping", ["a state with no causal effect", "is a signal to stop thinking"]),
        (1300, 262, "Training signal", ["reward intervention consistency", "directly (paper 3)"]),
        (300, 728, "Shortcut audits", ["find datasets and models that", "pass on accuracy alone"]),
        (800, 728, "Model editing", ["write the right c into a state", "to fix a wrong answer"]),
        (1300, 728, "Monitoring", ["know which state to watch when", "text is no longer available"]),
    ]
    for x, y, head, rows in spokes:
        A.rect(x - 200, y - 62, 400, 124, stroke=A.GRAY, fill="#ffffff", rx=12)
        P(x, y - 26, head, size=21, anchor="middle", weight=700)
        para(x, y + 10, rows, size=17, anchor="middle", fill=A.MUTED, gap=24)
        ty = y + 64 if y < cy else y - 64
        A.arrow([(cx + (x - cx) * 0.25, cy + (-60 if y < cy else 60)), (x + (cx - x) * 0.15, ty)], color=A.ORANGE, sw=1.8)


def s_experiment():
    title("The first experiment, on code we already have",
          "Binding task on scene-graph slots: twins are exact edits of one coordinate, no rendering needed.")
    A.rect(64, 170, 640, 650, stroke=A.GRAY, fill="#ffffff", rx=12)
    P(90, 212, "Twin pairs", size=24, weight=700)
    pairs = [("move A across B", "c changes, answer flips", 0.3, 0.7, 0.88, 0.7),
             ("move B across A", "c changes, answer flips", 0.3, 0.7, 0.3, 0.1),
             ("move B, same side", "c same, answer stays", 0.3, 0.7, 0.3, 0.88)]
    for i, (lab, eff, r0, b0, r1, b1) in enumerate(pairs):
        y = 240 + i * 186
        mini_scene(90, y, 200, 110, r0, b0)
        A.arrow([(298, y + 55), (338, y + 55)], color=A.ORANGE, sw=2)
        mini_scene(344, y, 200, 110, r1, b1, frame=A.ORANGE)
        P(90, y + 140, lab, size=18, weight=700)
        P(344, y + 140, eff, size=17, fill=A.MUTED)
    A.rect(730, 170, 806, 470, stroke=A.ORANGE, fill=A.ORANGE_FILL, rx=12, sw=2)
    P(756, 212, "Predictions, before running (hypotheses)", size=22, weight=700, fill=A.ORANGE)
    hdr = ["model", "accuracy", "IIA, move A", "IIA, move B"]
    xs = [756, 990, 1160, 1350]
    for j, hd in enumerate(hdr):
        P(xs[j], 256, hd, size=18, weight=700)
    rows = [("one state (shortcut)", "0.745 measured", "high", "≈ 0"),
            ("two states, today", "0.478 measured", "low", "low"),
            ("two states that compare", "goal", "high, at z(1)", "high, at z(2)")]
    for i, cells in enumerate(rows):
        y = 306 + i * 74
        A.line([(750, y - 34), (1516, y - 34)], color=A.GRAY_TILE, sw=1)
        for j, c in enumerate(cells):
            P(xs[j], y, c, size=18, weight=700 if j == 0 else 400,
              fill=A.MUTED if "measured" in c else (A.ORANGE if c.startswith("high") or c == "≈ 0" else A.INK))
    para(756, 548, [
        "The one-state model should be blind to B: swapping its",
        "state for a B-twin cannot change anything. Accuracy hides",
        "that; the B-column exposes it.",
    ], size=18)
    A.rect(730, 660, 806, 160, stroke=A.GRAY, fill=A.GRAY_FILL, rx=12)
    P(756, 700, "Code changes", size=21, weight=700)
    para(756, 736, [
        "Build twin pairs in cdr/bind_data.py by editing one x coordinate.",
        "Split cdr/causal.py swaps on the left-of factor, not on object count.",
        "Report IIA, Stay, Noise and Off per state, with binomial error bars.",
    ], size=17, gap=26)


def s_pitch():
    title("The one-slide version for an advisor",
          "Five sentences.")
    items = [
        ("Problem", "Latent reasoners are judged by answers, but a right answer does not show the latent states computed the intermediate fact."),
        ("Gap", "Recent causal studies (2025–26) cover text autoregressive latents with blunt edits; continuous latent diffusion and images are untested."),
        ("Idea", "Swap one state with the same state from a twin input that differs only in that fact, and score whether the answer moves to the twin's answer."),
        ("New", "Directional twin scores on images, a second intervention clock (the denoising step), and a test of whether the training signal decides causal use."),
        ("First result", "On our binding task, predict and measure that the 0.745 one-state model is blind to object B, which accuracy cannot reveal."),
    ]
    for i, (head, body) in enumerate(items):
        y = 180 + i * 130
        A.rect(64, y, 1472, 114, stroke=A.ORANGE if i == 3 else A.GRAY, fill=A.ORANGE_FILL if i == 3 else "#ffffff",
               rx=12, sw=2 if i == 3 else 1.4)
        P(96, y + 66, head, size=25, weight=700, fill=A.ORANGE if i == 3 else A.INK)
        para(330, y + 50, wrap(body, 100), size=20, gap=30)


SLIDES = [s_title, s_kids, s_whatif, s_swap, s_unreadable, s_graph, s_probe, s_ladder, s_interchange, s_controls,
          s_clocks, s_formal, s_literature, s_novelty, s_why, s_hard, s_leverage, s_experiment, s_pitch]


def build(fn) -> str:
    out.clear()
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">')
    A.defs()
    out.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')
    fn()
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    dest = ROOT / "figures" / "interp"
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob("slide_*"):
        old.unlink()
    N[0] = len(SLIDES)
    for i, fn in enumerate(SLIDES, start=1):
        CUR[0] = i
        (dest / f"slide_{i:02d}.svg").write_text(build(fn))
    print(dest)
