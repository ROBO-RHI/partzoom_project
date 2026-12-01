"""Build the summary deck (python-pptx; run with ~/deck_env/bin/python).

All numbers are copied from RESULTS.md / results/*.md, except the DART slide, which is computed here from
eval_logs/ (dart_lr1e5 vs baseline_lr1e5, same 100 test scenes per task) when those runs exist.
Assets come from figs/deck (deck_assets.py), figs/visuals and the background images.
usage: ~/deck_env/bin/python partzoom/viz/build_deck.py
"""
import json
import math
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt, Emu

P = Path.home() / "harsh/partzoom_project"
D = P / "figs/deck"
V = P / "figs/visuals"
EV = Path.home() / "3d_diffuser_actor/eval_logs"
OUT = P / "deck/PartZoom_findings.pptx"

BG, CARD, LINE = "0B0F1A", "131A2C", "2A3558"
TXT, MUTED = "F2F5FF", "9AA4C7"
CYAN, PINK, LIME, AMBER, VIOLET = "22E1FF", "FF3D7F", "3DFFA2", "FFB627", "8F7BFF"
HEAD, BODY = "Arial", "Calibri"


def rgb(h):
    return RGBColor.from_string(h)


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


# ---------------------------------------------------------------- helpers
def new_slide(bg="content", notes=""):
    s = prs.slides.add_slide(BLANK)
    s.shapes.add_picture(str(D / f"bg_{bg}.jpg"), 0, 0, prs.slide_width, prs.slide_height)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def glow(run, color, rad=8):
    rPr = run._r.get_or_add_rPr()
    eff = etree.SubElement(rPr, qn("a:effectLst"))
    g = etree.SubElement(eff, qn("a:glow"), rad=str(int(Pt(rad))))
    c = etree.SubElement(g, qn("a:srgbClr"), val=color)
    etree.SubElement(c, qn("a:alpha"), val="45000")


def text(s, x, y, w, h, parts, size=16, color=TXT, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=None, glow_col=None, name=None):
    """parts: str, or list of paragraphs; a paragraph is a str or a list of (text, {opts}) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = parts if isinstance(parts, list) else [parts]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        runs = para if isinstance(para, list) else [(para, {})]
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.name = o.get("font", font)
            f.color.rgb = rgb(o.get("color", color))
            if o.get("glow", glow_col):
                glow(r, o.get("glow", glow_col), o.get("rad", 8))
    return tb


def card(s, x, y, w, h, fill=CARD, line=LINE, radius=0.06, name=None):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = radius
    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
    if line:
        sh.line.color.rgb = rgb(line); sh.line.width = Pt(1)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    if name:
        sh.name = name
    return sh


def pill(s, x, y, label, fill=AMBER, color="1A1200", w=None, size=11):
    w = w or (0.13 * len(label) * size / 11 + 0.35)
    sh = card(s, x, y, w, 0.3, fill=fill, line=None, radius=0.5)
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.size = Pt(size); r.font.bold = True; r.font.name = HEAD; r.font.color.rgb = rgb(color)
    return sh


def privileged(s, x, y):
    return pill(s, x, y, "PRIVILEGED · ORACLE", w=2.25)


def header(s, kicker, title, kcol=CYAN):
    text(s, 0.6, 0.38, 12.1, 0.3, kicker.upper(), size=12, color=kcol, bold=True, font=HEAD, name="Kicker")
    text(s, 0.6, 0.68, 12.1, 0.9, title, size=32, bold=True, font=HEAD, name="Title")


def picture(s, path, x, y, w=None, h=None, border=None, name=None):
    pic = s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if border:
        pic.line.color.rgb = rgb(border); pic.line.width = Pt(2.5)
    if name:
        pic.name = name
    return pic


def video(s, path, poster, x, y, w, h):
    return s.shapes.add_movie(str(path), Inches(x), Inches(y), Inches(w), Inches(h),
                              poster_frame_image=str(poster), mime_type="video/mp4")


def arrow(s, x1, y1, x2, y2, color=MUTED, width=2.0):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color); c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    etree.SubElement(ln, qn("a:tailEnd"), type="triangle", w="med", len="med")
    return c


def style_chart(ch, label_fmt='0', axis_max=None, axis_min=0, gap=60, font_size=12, show_val_axis=False):
    ch.font.name = BODY; ch.font.size = Pt(font_size); ch.font.color.rgb = rgb(MUTED)
    ch.has_legend = False
    ch.has_title = False
    # transparent chart area + plot area
    for path in ("c:spPr",):
        cs = ch._chartSpace
        sp = cs.find(qn("c:spPr"))
        if sp is None:
            sp = etree.SubElement(cs, qn("c:spPr"))
        for child in list(sp):
            sp.remove(child)
        etree.SubElement(sp, qn("a:noFill"))
        ln = etree.SubElement(sp, qn("a:ln")); etree.SubElement(ln, qn("a:noFill"))
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = False
    va.visible = show_val_axis
    if axis_max is not None:
        va.maximum_scale = axis_max
    va.minimum_scale = axis_min
    va.tick_labels.font.color.rgb = rgb(MUTED)
    ca.tick_labels.font.color.rgb = rgb(TXT); ca.tick_labels.font.size = Pt(font_size)
    ca.format.line.color.rgb = rgb(LINE)
    ca.has_major_gridlines = False
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = label_fmt; dl.number_format_is_linked = False
    dl.font.size = Pt(font_size + 1); dl.font.bold = True; dl.font.color.rgb = rgb(TXT)
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    return ch


def bar_chart(s, x, y, w, h, cats, vals, colors, horizontal=False, **kw):
    cd = CategoryChartData(); cd.categories = cats; cd.add_series("s", vals)
    t = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = s.shapes.add_chart(t, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = style_chart(gf.chart, **kw)
    ser = ch.plots[0].series[0]
    for i, c in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(c)
        pt.format.line.fill.background()
    if horizontal:
        ch.category_axis.reverse_order = True
    return gf


def grouped_chart(s, x, y, w, h, cats, series, colors, legend=True, **kw):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = style_chart(gf.chart, **kw)
    ch.plots[0].overlap = -12
    for ser, c in zip(ch.plots[0].series, colors):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb(c); ser.format.line.fill.background()
    if legend:
        ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
        ch.legend.font.color.rgb = rgb(TXT); ch.legend.font.size = Pt(13)
    return gf


def stat(s, x, y, w, big, label, color, sub=None, big_size=60, h=2.35, lsize=16):
    card(s, x, y, w, h)
    text(s, x + 0.3, y + 0.25, w - 0.6, 1.1, big, size=big_size, bold=True, font=HEAD, color=color, glow_col=color)
    text(s, x + 0.3, y + 1.35, w - 0.6, h - 1.45, ([label] + ([[(sub, {"color": MUTED, "size": 13})]] if sub else [])),
         size=lsize, color=TXT, spacing=2)


def bigcard(s, x, y, w, h, items, line=LINE):
    """card with stacked (big number, description, colour, size) items; numbers in their own boxes (clean glow)."""
    card(s, x, y, w, h, line=line)
    yy = y + 0.25
    for big, desc, col, size in items:
        text(s, x + 0.25, yy, w - 0.5, size / 72 * 1.25, big, size=size, bold=True, color=col, font=HEAD, glow_col=col)
        yy += size / 72 * 1.25 + 0.05
        text(s, x + 0.25, yy, w - 0.5, 0.75, desc, size=15, color=TXT)
        yy += 0.95


# ---------------------------------------------------------------- DART numbers (computed if present)
def mcnemar(a, b):
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b))
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return w, l, p


FOLD = {'cube': 4, 'cylinder': 0, 'triangular_prism': 3, 'star': 5, 'moon': 1, 'square_ring': 4}
TASKS3 = ["insert_onto_square_peg", "place_shape_in_shape_sorter", "slide_block_to_color_target"]


def model_success(name):
    """{task: (baseline successes, model successes, wins, losses, p)} for tasks with all 100 scenes evaluated."""
    out = {}
    for t in TASKS3:
        f, b = EV / f"partzoom/{name}/{t}.jsonl", EV / f"partzoom/baseline_lr1e5/{t}.jsonl"
        if not f.exists():
            continue
        A = {r["episode"]: r["success"] for r in map(json.loads, open(f))}
        B = {r["episode"]: r["success"] for r in map(json.loads, open(b))}
        eps = sorted(e for e in A if e in B and e < 100)
        if len(eps) < 100:
            continue
        a = [A[e] for e in eps]; bb = [B[e] for e in eps]
        out[t] = (sum(bb), sum(a), *mcnemar(a, bb))
    return out


def model_slopes(name):
    """{task: [slope +10, slope -10]} from the copying-test runs, where complete."""
    from statistics import median
    d = EV / "copy" if name == "baseline_lr1e5" else EV / f"copy/{name}"
    out = {}
    for t in TASKS3[:2]:
        try:
            base = {r["episode"]: r for r in map(json.loads, open(d / f"pre_0_{t}.jsonl"))}
            sl = []
            for dd in ("10", "-10"):
                R = {r["episode"]: r for r in map(json.loads, open(d / f"pre_{dd}_{t}.jsonl"))}
                if len(R) < 100:
                    raise FileNotFoundError
                v = []
                for e, r in R.items():
                    if e in base and FOLD[r["object"]] and "grasp" in r and "grasp" in base[e] and "pre" in r:
                        per = 360.0 / FOLD[r["object"]]
                        x = r["grasp"]["before"]["yaw_dev_deg"] - base[e]["grasp"]["before"]["yaw_dev_deg"]
                        v.append(((x + per / 2) % per - per / 2) / -r["pre"]["delta"])
                sl.append(median(v))
            out[t] = sl
        except FileNotFoundError:
            continue
    return out


def probe(name, split):
    """median follow on rotated views per task (dart_probe.py), or None."""
    from statistics import median
    f = EV / f"dart_probe/{name}_{split}.json"
    if not f.exists():
        return None
    rows = json.load(open(f))["rows"]
    return {t: median(r["follow"] for r in rows if r["task"] == t and r["kind"] == "alt") for t in TASKS3[:2]}


# ================================================================ slides
# 1 ── title
s = new_slide("title", "Opening. One sentence: we set out to make 3DDA more precise with part-aware tokens and zoom; "
              "the methods did not move closed-loop success, and the reason turned out to be a single yaw estimate "
              "the policy never revisits. Left: as trained, the ring jams on the spoke. Right: same policy, same scene, "
              "only the pre-grasp yaw corrected (oracle).")
text(s, 0.7, 0.75, 7.2, 0.35, "3D DIFFUSER ACTOR  ·  RLBENCH  ·  FINDINGS", size=13, color=CYAN, bold=True, font=HEAD)
text(s, 0.7, 1.25, 7.0, 0.9, "The ring doesn't slip.", size=50, bold=True, font=HEAD)
text(s, 0.7, 2.1, 7.0, 1.8, ["The policy never", "looks again."], size=50, bold=True, font=HEAD, color=PINK, glow_col=PINK)
text(s, 0.7, 4.3, 6.6, 1.3, "Part-aware tokens and part zoom for 3D Diffuser Actor, and what actually breaks the "
     "closed-loop policy: a pre-grasp yaw estimate that is copied straight into the grasp.", size=18, color=MUTED)
text(s, 0.7, 6.55, 7.3, 0.4, "Rounds 1–4 · failure analysis · compensation · copying test · DART",
     size=13, color=MUTED)
for i, (img, lab, col) in enumerate((("jam_fail_insert_onto_square_peg_ep1_fail_ok.png", "AS TRAINED: JAMMED", PINK),
                                     ("jam_ok_insert_onto_square_peg_ep1_fail_ok.png", "PRE-GRASP ALIGNED: SEATED", LIME))):
    x = 8.0 + i * 2.65
    picture(s, D / img, x, 1.3, w=2.45, border=col, name=f"Hero {i}")
    text(s, x, 3.75, 2.45, 0.3, lab, size=11, bold=True, color=col, font=HEAD, align=PP_ALIGN.CENTER)
privileged(s, 10.65, 4.15)
text(s, 8.0, 4.6, 5.1, 0.9, "Insert peg, held-out test scene 1. Same weights, same seed. The right run only rotates "
     "the first command.", size=12, color=MUTED)

# 2 ── TL;DR
s = new_slide("content", "Three numbers carry the talk. 0/8: none of the tuned or method configurations is significantly "
              "different from the released checkpoint over 300 episodes. 1.00: rotate the executed pre-grasp by 10 degrees "
              "and the grasp keeps all of it. +24: fix only that pre-grasp yaw with oracle information and insert peg goes 57 to 81.")
header(s, "TL;DR", "Three numbers")
stat(s, 0.6, 1.85, 3.9, "0 of 8", "configurations significantly beat the released checkpoint", CYAN,
     sub="63% over 300 test episodes; every config within 2 pts, p ≥ 0.60", big_size=60, h=2.6, lsize=15)
stat(s, 4.72, 1.85, 3.9, "1.00", "slope: the grasp keeps a pre-grasp rotation", PINK,
     sub="rotate the executed pre-grasp ±10°, the grasp follows (insert peg)", big_size=60, h=2.6, lsize=15)
stat(s, 8.84, 1.85, 3.9, "+24 pts", "insert peg, 57% → 81%, when only the pre-grasp yaw is right", LIME,
     sub="oracle upper bound, p = 7×10⁻⁵", big_size=60, h=2.6, lsize=15)
privileged(s, 10.49, 4.55)
steps = ["Sharper tokens", "No closed-loop gain", "Failures = jams", "Jam = in-hand yaw", "Yaw set at pre-grasp",
         "Grasp copies it", "Fix: still open"]
x0, wbox = 0.6, 1.62
for i, st_ in enumerate(steps):
    x = x0 + i * (wbox + 0.15)
    col = PINK if i in (2, 3) else (LIME if i == 6 else (AMBER if i in (4, 5) else CYAN))
    card(s, x, 5.0, wbox, 0.85, fill=CARD, line=col, radius=0.2)
    text(s, x + 0.08, 5.0, wbox - 0.16, 0.85, st_, size=13, bold=True, color=TXT, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, font=HEAD)
    if i < len(steps) - 1:
        arrow(s, x + wbox + 0.01, 5.425, x + wbox + 0.14, 5.425, color=MUTED, width=1.5)
text(s, 0.6, 6.15, 12, 1.0, "Read left to right: each step is one experiment in this deck. Everything privileged "
     "(oracle part boxes, true object poses) is marked in amber.", size=15, color=MUTED)

# 3 ── setup
s = new_slide("content", "Setup. We fine-tune the released 3D Diffuser Actor PerAct checkpoint on three RLBench tasks "
              "that need part-level precision. 100 demos per task, evaluation on 100 held-out test scenes per task, "
              "paired McNemar tests on identical scenes.")
header(s, "Setup", "Three precision tasks, one released policy")
for i, (img, name, sub) in enumerate((("task_peg.png", "Insert peg", "square ring onto the right spoke"),
                                      ("task_sort.png", "Sort shape", "shape into its slot"),
                                      ("task_slide.png", "Slide block", "block onto a colour target"))):
    x = 0.6 + i * 4.12
    card(s, x, 1.8, 3.92, 3.75)
    picture(s, D / img, x + 0.16, 1.96, w=3.6)
    text(s, x + 0.2, 4.7, 3.5, 0.4, name, size=20, bold=True, font=HEAD)
    text(s, x + 0.2, 5.08, 3.5, 0.4, sub, size=14, color=MUTED)
items = [("Policy", "3D Diffuser Actor, released PerAct checkpoint"), ("Data", "100 demos/task, 4 RGB-D cameras, keyframes"),
         ("Test", "100 held-out scenes/task, max 12 steps"), ("Stats", "paired exact McNemar, Wilson CIs")]
for i, (k, v) in enumerate(items):
    x = 0.6 + i * 3.1
    text(s, x, 5.95, 2.95, 0.9, [[(k.upper(), {"color": CYAN, "bold": True, "size": 12, "font": HEAD})], v],
         size=14, color=TXT, spacing=3)

# 4 ── the idea
s = new_slide("content", "The original proposal. 3DDA keeps 819 visual tokens chosen by farthest point sampling, spread "
              "uniformly over the scene. We concentrated tokens on the task-relevant part and added a zoomed, high-resolution "
              "crop of it. The part boxes are oracle information. Round 4 tried a non-oracle version: coarse-to-fine "
              "crops at the gripper and the predicted keypose.")
header(s, "The proposal", "Spend the token budget on the part that matters")
picture(s, V / "tokens_insert_onto_square_peg.png", 0.6, 1.75, h=4.75, name="Token figure")
blocks = [("FPS (upstream)", "819 tokens spread uniformly over the scene", MUTED, False),
          ("Part-aware sampling", "tokens concentrated on the part boxes", AMBER, True),
          ("Part zoom", "extra high-res crop of the part", AMBER, True),
          ("Coarse-to-fine (round 4)", "crops at the gripper and the predicted keypose, no oracle", CYAN, False)]
for i, (t, d, c, orc) in enumerate(blocks):
    y = 1.75 + i * 1.22
    card(s, 7.3, y, 5.45, 1.05, line=c)
    text(s, 7.5, y + 0.14, 5.1, 0.4, t, size=17, bold=True, color=c, font=HEAD)
    text(s, 7.5, y + 0.52, 5.1, 0.5, d, size=13, color=TXT)
privileged(s, 10.5, 1.43)
text(s, 0.6, 6.7, 7.4, 0.5, "Where the tokens go on a held-out insert-peg demo (figs/visuals).", size=12, color=MUTED)

# 5 ── token video
s = new_slide("content", "Video: where the tokens go during a held-out demo, FPS vs part-aware. Let it play.")
header(s, "Watch", "Where the attention tokens land")
video(s, V / "videos/token_focus_insert_onto_square_peg.mp4", D / "poster_token_focus.png", 1.4, 1.65, 10.5, 5.4)

# 6 ── nothing beats released
s = new_slide("content", "Headline of rounds 1 to 4. Pooled success over 300 test episodes. All eight configurations sit "
              "within two points of the released checkpoint and none differs significantly (all p ≥ 0.60). Amber = "
              "uses oracle part boxes.")
header(s, "Rounds 1–4", "Nothing beats the released checkpoint")
cats = ["released (no fine-tune)", "baseline lr 1e-5", "c2f lr 1e-5 (no oracle)", "released + part sampling",
        "baseline lr 2e-5", "c2f 1 pass", "part + zoom lr 1e-5", "part + zoom lr 2e-5"]
vals = [189 / 3, 194 / 3, 194 / 3, 190 / 3, 189 / 3, 188 / 3, 185 / 3, 184 / 3]
cols = ["FFFFFF", MUTED, CYAN, AMBER, MUTED, CYAN, AMBER, AMBER]
bar_chart(s, 0.5, 1.6, 8.3, 5.5, cats, vals, cols, horizontal=True, label_fmt='0.0"%"', axis_max=75, axis_min=0, gap=45)
card(s, 9.1, 1.85, 3.65, 4.9)
text(s, 9.35, 2.1, 3.2, 1.0, "±2 pts", size=54, bold=True, color=CYAN, glow_col=CYAN, font=HEAD)
text(s, 9.35, 3.2, 3.2, 3.4, ["spread across all configurations, 300 episodes each",
                              [("all paired p ≥ 0.60", {"color": MUTED, "size": 14})],
                              [("", {})],
                              [("Amber", {"color": AMBER, "bold": True}), (" = uses oracle part boxes", {"color": MUTED})],
                              [("Cyan", {"color": CYAN, "bold": True}), (" = c2f, no oracle", {"color": MUTED})]],
     size=16, spacing=6)

# 7 ── the paradox
s = new_slide("content", "The paradox. Offline, on held-out demo states, part zoom halves the insert-peg position error at "
              "interaction keyframes. In closed loop the same model is 17 points worse on insert peg. Sharper single-step "
              "predictions did not translate into success.")
header(s, "The paradox", "Twice as precise offline, worse in closed loop")
text(s, 0.8, 1.7, 5.6, 0.4, "Offline: insert-peg position error (cm, interaction keyframes)", size=15, color=MUTED)
bar_chart(s, 0.6, 2.1, 5.8, 4.4, ["baseline lr 1e-5", "part + zoom lr 1e-5"], [0.54, 0.27], [MUTED, AMBER],
          label_fmt='0.00', axis_max=0.7, gap=80, font_size=14)
text(s, 7.0, 1.7, 5.6, 0.4, "Closed loop: insert-peg success (%, 100 scenes)", size=15, color=MUTED)
bar_chart(s, 6.8, 2.1, 5.8, 4.4, ["baseline lr 1e-5", "part + zoom lr 1e-5"], [59, 42], [MUTED, PINK],
          label_fmt='0"%"', axis_max=75, gap=80, font_size=14)
text(s, 0.8, 6.65, 11.8, 0.5, [[("½ the error offline", {"color": LIME, "bold": True}), ("  ·  ", {"color": MUTED}),
                                ("−17 pts in closed loop (p = 0.009, not significant after Holm)", {"color": PINK, "bold": True})]],
     size=16)

# 8 ── c2f
s = new_slide("content", "Round 4: a non-oracle version, coarse-to-fine crops at the gripper and the predicted keypose. "
              "It ties its matched baseline exactly, 194 vs 194. The learned gate that mixes in the fine tokens stayed "
              "almost closed, so in effect it is the baseline at twice the inference cost.")
header(s, "Round 4 · no oracle", "Coarse-to-fine zoom ties its baseline exactly")
stat(s, 0.6, 1.85, 3.9, "194 = 194", "successes of 300: c2f vs matched baseline", CYAN, sub="28 wins, 28 losses, p = 1.00", big_size=52)
stat(s, 4.72, 1.85, 3.9, "0.004", "mean |tanh(gate)| on the fine path", AMBER, sub="max 0.02 over 120 channels: the gate never opened", big_size=60)
stat(s, 8.84, 1.85, 3.9, "1.9×", "inference time per step", PINK, sub="two full 100-step denoising passes", big_size=60)
text(s, 0.6, 4.6, 12.1, 1.6, [[("Takeaway  ", {"color": CYAN, "bold": True}),
                               ("Rounds 1–4 all sharpen single-step predictions on demo-like states. If the closed-loop failures "
                                "are not about that, none of them can help. The rest of this deck finds out what the failures are.",
                                {"color": TXT})]], size=18)

# 9 ── section
s = new_slide("section", "Section break: from methods to diagnosis.")
text(s, 0.8, 2.3, 11.7, 0.5, "PART 2", size=16, color=CYAN, bold=True, font=HEAD, align=PP_ALIGN.CENTER)
text(s, 0.8, 2.85, 11.7, 1.6, [[("So why do episodes ", {}), ("fail", {"color": PINK, "glow": PINK}), ("?", {})]],
     size=56, bold=True, font=HEAD, align=PP_ALIGN.CENTER)
text(s, 2.0, 4.5, 9.3, 1.0, "Simulator replays of every failure, an oracle compensation upper bound, a grasp-yaw trace "
     "and a copying test. No training.", size=18, color=MUTED, align=PP_ALIGN.CENTER)

# 10 ── failure anatomy
s = new_slide("content", "Failure anatomy on insert peg (release replays, 100 scenes). Failed episodes aim as well as "
              "successful ones, about 2 mm from the right spoke. What differs is how the ring sits in the gripper: success "
              "falls from 86% to 15% as the in-hand yaw grows, and in 42 of 44 failures the ring jams on the spoke.")
header(s, "Failure anatomy · insert peg", "The aim is fine. The ring is rotated in the hand")
text(s, 0.8, 1.7, 7.2, 0.4, "Success by the ring's yaw in the gripper (release replays)", size=15, color=MUTED)
bar_chart(s, 0.6, 2.05, 7.4, 4.9, ["0–3°", "3–6°", "6–10°", "10–20°", "20–45°"], [86, 62, 56, 38, 15],
          [LIME, "9BE7B8", AMBER, "FF8A5B", PINK], label_fmt='0"%"', axis_max=100, gap=45, font_size=14)
for i, (big, lab, col) in enumerate((("~2 mm", "aim error, failures ≈ successes", CYAN),
                                     ("42 / 44", "failures: the ring jams on the spoke", PINK),
                                     ("13° vs 4°", "in-hand yaw, failures vs successes (p = 2×10⁻⁶)", AMBER))):
    y = 1.75 + i * 1.75
    card(s, 8.45, y, 4.3, 1.55)
    text(s, 8.7, y + 0.15, 3.9, 0.7, big, size=36, bold=True, color=col, font=HEAD, glow_col=col)
    text(s, 8.7, y + 0.9, 3.9, 0.6, lab, size=14, color=TXT)

# 11 ── jam close-up
s = new_slide("content", "What a jam looks like, same scene: as trained, the ring sits rotated in the gripper and lands "
              "on top of the spoke. Correct the pre-grasp yaw and the ring slides all the way down.")
header(s, "Close-up", "Rotated in the hand → jammed on the spoke")
for i, (img, lab, col, sub) in enumerate((
        ("jam_fail_insert_onto_square_peg_ep1_fail_ok.png", "As trained", PINK, "ring held ~22° off the demo grasp → lands on the spoke"),
        ("jam_ok_insert_onto_square_peg_ep1_fail_ok.png", "Pre-grasp yaw aligned", LIME, "ring held 0.7° off → slides down, success"))):
    x = 0.9 + i * 6.0
    picture(s, D / img, x, 1.75, h=4.3, border=col)
    text(s, x, 6.2, 5.3, 0.4, lab, size=20, bold=True, color=col, font=HEAD)
    text(s, x, 6.6, 5.4, 0.4, sub, size=14, color=MUTED)
privileged(s, 7.05, 1.9)

# 12 ── oracle compensation
s = new_slide("content", "Upper bound 1, privileged. At the release step we read the true in-hand pose from the simulator "
              "and shift the commanded pose so the object ends where the demos would put it. Insert peg 57 to 80, sort "
              "shape 41 to 54. Correcting at every carry step helps less.")
header(s, "Upper bound 1 · in-hand compensation", "Correct the object in the hand, recover +23 points")
privileged(s, 10.5, 0.42)
grouped_chart(s, 0.6, 1.7, 8.2, 5.4, ["Insert peg", "Sort shape"],
              [("policy as is", (57, 41)), ("corrected at release (oracle)", (80, 54)), ("corrected every carry step (oracle)", (64, 40))],
              [MUTED, LIME, AMBER], label_fmt='0"%"', axis_max=100, gap=70, font_size=14)
bigcard(s, 9.1, 1.9, 3.65, 4.6, [("+23", "insert peg, 27 wins / 4 losses, p = 3×10⁻⁵", LIME, 60),
                                 ("+13", "sort shape, 17 wins / 4 losses, p = 0.007", LIME, 44)])

# 13 ── born at the pre-grasp
s = new_slide("content", "Where the in-hand yaw comes from. Decomposed over 100 insert-peg episodes: the object does not "
              "rotate when the fingers close or during the carry; essentially all of the yaw is already in the aim. Offline, "
              "the pre-grasp keyframe has by far the largest yaw error of any keyframe, about 7 degrees, while the grasp "
              "keyframe looks tiny offline because the demos' pre-grasp and grasp yaws are identical.")
header(s, "Origin", "Not slip: the yaw error is born at the pre-grasp")
text(s, 0.8, 1.7, 5.6, 0.4, "In-hand yaw at release, by source (median |°|)", size=15, color=MUTED)
bar_chart(s, 0.6, 2.05, 5.8, 4.4, ["aim before closing", "while closing", "during carry"], [6.7, 0.3, 0.3],
          [PINK, MUTED, MUTED], label_fmt='0.0"°"', axis_max=8.5, gap=60, font_size=14)
text(s, 7.0, 1.7, 5.6, 0.4, "Offline yaw error per keyframe (median °, insert peg)", size=15, color=MUTED)
bar_chart(s, 6.8, 2.05, 5.9, 4.4, ["kf0 pre-grasp", "kf1 grasp", "kf2", "kf3", "kf4"], [7.0, 0.7, 0.9, 3.4, 0.6],
          [PINK, CYAN, MUTED, MUTED, MUTED], label_fmt='0.0"°"', axis_max=8.5, gap=50, font_size=13)
text(s, 0.8, 6.6, 11.8, 0.5, [[("Object rotation before the fingers close: 0.00°", {"color": LIME, "bold": True}),
                               ("  ·  grasp yaw = pre-grasp yaw ± 0.9°  ·  demos: pre-grasp and grasp yaw differ by 0.08°",
                                {"color": MUTED})]], size=15)

# 14 ── copying test
s = new_slide("content", "The copying test. Closed loop, 100 scenes per task: we rotate the executed pre-grasp by plus or "
              "minus 10 degrees and measure how much of it ends up in the grasp. Slope 1 means the grasp keeps the rotation; "
              "0 means it re-estimates from the object. It keeps essentially all of it. Offline, rotating the gripper-history "
              "input changes nothing at all, because the history encoder only reads positions. So the yaw is kept from what "
              "the model sees.")
header(s, "Copying test", "Rotate the pre-grasp, and the grasp follows")
text(s, 0.8, 1.7, 6.8, 0.4, "Share of a ±10° pre-grasp rotation kept by the grasp (median slope)", size=15, color=MUTED)
bar_chart(s, 0.6, 2.05, 7.0, 4.45, ["peg +10°", "peg −10°", "sort +10°", "sort −10°"], [1.00, 1.03, 0.91, 0.99],
          [PINK, PINK, PINK, PINK], label_fmt='0.00', axis_max=1.3, gap=55, font_size=14)
text(s, 0.8, 6.6, 6.8, 0.4, [[("1 = copies the pre-grasp", {"color": PINK, "bold": True}),
                              ("   ·   0 = re-estimates from the object", {"color": MUTED})]], size=14)
card(s, 8.0, 1.85, 4.75, 2.25, line=CYAN)
text(s, 8.25, 2.0, 4.3, 2.0, [[("Not proprioception", {"color": CYAN, "bold": True, "size": 19, "font": HEAD})],
                              "3DDA's gripper-history encoder reads only xyz. Rotating the history input ±5–20° changes the "
                              "prediction by exactly 0.0°."], size=14, spacing=4)
card(s, 8.0, 4.3, 4.75, 2.25, line=PINK)
text(s, 8.25, 4.45, 4.3, 2.0, [[("It keeps what it sees", {"color": PINK, "bold": True, "size": 19, "font": HEAD})],
                               "The yaw is read from the images (wrist camera, gripper in the point cloud). "
                               "Learned because demos never rotate between pre-grasp and grasp."], size=14, spacing=4)

# 15 ── mechanism video
s = new_slide("content", "Video: same scene, same weights, same seed. Left: as trained, the ring is held about 22 degrees "
              "off and jams. Right: only the first command is rotated to match the ring (oracle); everything after is the "
              "policy's own, and it succeeds in 5 steps.")
header(s, "Watch", "Same scene, same policy, one rotated command")
privileged(s, 10.5, 0.42)
video(s, V / "mechanism/mechanism_insert_onto_square_peg_ep1_fail_ok.mp4",
      D / "poster_mechanism_insert_onto_square_peg_ep1_fail_ok.png", 0.75, 1.65, 11.85, 4.01)
text(s, 0.75, 5.85, 11.8, 1.0, [[("Left", {"color": PINK, "bold": True}), (": ring held ~22° off the demo grasp, lands on "
                                 "top of the spoke, timeout.   ", {"color": TXT}),
                                 ("Right", {"color": LIME, "bold": True}), (": pre-grasp rotated to match the ring, then the "
                                 "policy runs on its own and succeeds in 5 steps.", {"color": TXT})]], size=15)
text(s, 0.75, 6.6, 11.8, 0.4, "More scenes: figs/visuals/mechanism/ (scenes 1, 9, 81).", size=12, color=MUTED)

# 16 ── upper bound 2
s = new_slide("content", "Upper bound 2, privileged. Fix only the pre-grasp yaw, the first command, and let the policy run. "
              "Insert peg reaches 81%, the same as correcting the in-hand pose at release. One yaw estimate explains the "
              "whole insert-peg failure mode we corrected. Sort shape gains 11 points (p = 0.052).")
header(s, "Upper bound 2 · align the pre-grasp", "Fix one yaw → recover the whole gap")
privileged(s, 10.5, 0.42)
grouped_chart(s, 0.6, 1.7, 8.2, 5.4, ["Insert peg", "Sort shape"],
              [("policy as is", (57, 41)), ("pre-grasp yaw aligned (oracle)", (81, 52)), ("in-hand corrected at release (oracle)", (80, 54))],
              [MUTED, LIME, AMBER], label_fmt='0"%"', axis_max=100, gap=70, font_size=14)
bigcard(s, 9.1, 1.9, 3.65, 4.6, [("81%", "insert peg, +24 pts, 30 wins / 6 losses, p = 7×10⁻⁵", LIME, 60),
                                 ("52%", "sort shape, +11 pts, 19 wins / 8 losses, p = 0.052", LIME, 44)])

# 17 ── DART attempt
NAMES = {"insert_onto_square_peg": "Insert peg", "place_shape_in_shape_sorter": "Sort shape",
         "slide_block_to_color_target": "Slide block"}
succ = model_success("dart_lr1e5"); slopes = model_slopes("dart_lr1e5")
s = new_slide("content", "The non-oracle fix we tried. For every training demo we re-simulate the scene with the robot at the "
              "pre-grasp rotated by a random yaw and keep the true grasp as the label, so a misaligned gripper should be "
              "rotated rather than copied. Same recipe as the baseline; frame 1 swapped for such a view half the time. "
              "Result: no change in success, and the grasp still copies the pre-grasp yaw.")
header(s, "Attempted fix · no oracle", "DART pre-grasp views: no effect", kcol=PINK)
for i, (img, lab, col) in enumerate((("dart_wrist_minus.png", "−23°", PINK), ("dart_wrist_demo.png", "demo", LIME),
                                     ("dart_wrist_plus.png", "+22°", PINK))):
    x = 0.6 + i * 2.2
    picture(s, D / img, x, 1.75, w=2.05, border=col)
    text(s, x, 3.88, 2.05, 0.35, lab, size=16, bold=True, color=col, font=HEAD, align=PP_ALIGN.CENTER)
text(s, 0.6, 4.35, 6.6, 1.2, [[("What the model sees at the pre-grasp (wrist camera), same training scene.", {"color": TXT})],
                              [("Label for all three: the demo's true grasp. ", {"color": LIME, "bold": True}),
                               ("A misaligned gripper should be rotated, not copied.", {"color": TXT})]], size=14, spacing=4)
text(s, 0.6, 5.55, 6.6, 1.5, [[("Recipe  ", {"color": CYAN, "bold": True}),
                               ("baseline_lr1e5 exactly (4000 it, lr 1e-5) + frame 1 swapped for a rendered view with p = 0.5; "
                                "2 views per demo (348 in all).", {"color": MUTED})]], size=13)
if succ:
    grouped_chart(s, 7.3, 1.6, 5.6, 3.9, [NAMES[t] for t in succ],
                  [("baseline lr 1e-5", tuple(v[0] for v in succ.values())), ("+ DART", tuple(v[1] for v in succ.values()))],
                  [MUTED, PINK], label_fmt='0', axis_max=115, gap=60, font_size=12)
    tb = sum(v[0] for v in succ.values()); ta = sum(v[1] for v in succ.values())
    lines = [[(f"Pooled {tb} → {ta} of {100 * len(succ)}", {"color": TXT, "bold": True}),
              ("  ·  every task p ≥ " + f"{min(v[4] for v in succ.values()):.2f}", {"color": MUTED})]]
    if slopes:
        lines.append([("Grasp still copies a ±10° pre-grasp rotation: ", {"color": PINK, "bold": True}),
                      (" · ".join(f"{NAMES[t].split()[0].lower()} {sl[0]:.2f}/{sl[1]:.2f}" for t, sl in slopes.items()),
                       {"color": TXT})])
    text(s, 7.4, 5.6, 5.4, 1.5, lines, size=14, spacing=4)

# 18 ── probe
pb = {k: probe(*k) for k in (("baseline_lr1e5", "train"), ("dart_lr1e5", "train"), ("dart_lr1e5", "val"))}
s = new_slide("content", "Did DART learn anything? We show each model rotated pre-grasp views and ask how far its grasp follows "
              "the rotation: 1 means it copies the rotated yaw, 0 means it predicts the true grasp. On its own training "
              "views, on held-out views rendered the same way, and in closed loop.")
header(s, "Diagnosis", "Did DART learn to rotate at all?")
if all(v is not None for v in pb.values()):
    cats, ser_b, ser_t, ser_v, ser_c = [], [], [], [], []
    sl_b = model_slopes("baseline_lr1e5")
    for t in TASKS3[:2]:
        cats.append(NAMES[t])
    series = [("baseline, DART training views", tuple(pb[("baseline_lr1e5", "train")][t] for t in TASKS3[:2])),
              ("DART, its own training views", tuple(pb[("dart_lr1e5", "train")][t] for t in TASKS3[:2])),
              ("DART, held-out views", tuple(pb[("dart_lr1e5", "val")][t] for t in TASKS3[:2])),
              ("DART, closed loop (±10° slope)", tuple(sum(slopes[t]) / 2 if t in slopes else 0 for t in TASKS3[:2]))]
    grouped_chart(s, 0.6, 1.65, 8.3, 5.3, cats, series, [MUTED, LIME, CYAN, PINK], label_fmt='0.00', axis_max=1.4,
                  gap=60, font_size=13)
note = "Probe running."
if all(v is not None for v in pb.values()):
    tr = sum(pb[("dart_lr1e5", "train")].values()) / 2; va = sum(pb[("dart_lr1e5", "val")].values()) / 2
    if tr >= 0.5:
        note = (f"DART does not even fit its own training views (follow {tr:.2f}). The copying prior is entrenched: "
                "even 8× the dose barely moves it (next slide).")
    elif va >= 0.5:
        note = f"DART fits its training views ({tr:.2f}) but not new ones ({va:.2f}): it memorised them."
    else:
        note = (f"DART rotates back on rendered views, seen ({tr:.2f}) and new ({va:.2f}), but not in closed loop: "
                "the rendered pre-grasp states differ from the ones the policy reaches itself.")
card(s, 9.15, 1.85, 3.6, 4.9, line=CYAN)
text(s, 9.4, 2.05, 3.15, 4.6, [[("How to read it", {"color": CYAN, "bold": True, "size": 18, "font": HEAD})],
                               [("1.0", {"color": PINK, "bold": True}), (" = grasp copies the rotated pre-grasp", {})],
                               [("0.0", {"color": LIME, "bold": True}), (" = grasp returns to the true yaw", {})],
                               "",
                               note], size=14, spacing=6)

# 19 ── ablations: can the model learn the DART samples at all?
LG = Path.home() / "3d_diffuser_actor/logs_partzoom"


def losscheck(name):
    """(true-label loss, copied-label loss) on DART views (dart_losscheck.py), or None."""
    import re
    for f in (LG / f"losscheck_{name}.log", LG / "losscheck_first3.log"):
        if f.exists():
            for line in open(f):
                if f"/{name}/last.pth" in line:
                    m = re.search(r"true-label ([0-9.]+)\s+copy-label ([0-9.]+)", line)
                    return float(m.group(1)), float(m.group(2))
    return None


def qprobe(name):
    """median follow per task on the dart8 training-view subset (quick probe), or None."""
    from statistics import median
    f = EV / f"dart_probe/quick/{name}_train.json"
    if not f.exists():
        return None
    rows = json.load(open(f))["rows"]
    return {t: median(r["follow"] for r in rows if r["task"] == t and r["kind"] == "alt") for t in TASKS3[:2]}


ABL = [("baseline_lr1e5", "baseline", "0%", "baseline_lr1e5_dart8"),
       ("dart_lr1e5", "DART p .5", "~7%", None),
       ("dart8_p1", "DART ×4 views, p 1", "~13%", "dart8_p1"),
       ("fit_x4", "fit test, 1k steps", "~55%", "fit_x4"),
       ("fit_x4_s2000", "fit test, 2k steps", "~55%", "fit_x4_s2000"),
       ("fit_x4_s4000", "fit test, 4k steps", "~55%", "fit_x4_s4000"),
       ("fit_rh", "fit + rot. head ×10 lr", "~55%", "fit_rh")]
if losscheck("fit_x4_s8000") is not None:  # the 8k-step continuation replaces the 2k row (the slide fits 7 rows)
    ABL[4] = ("fit_x4_s8000", "fit test, 8k steps", "~55%", "fit_x4_s8000")
    ABL[4], ABL[5] = ABL[5], ABL[4]
s = new_slide("content", "Ablations. The probe said DART never fit its own views, so we asked: can this model learn the DART "
              "samples at all? We measure the training loss on DART views with the true grasp as target versus with the "
              "copied (rotated) grasp as target. Positive = the model still prefers to copy. More dose and more steps shrink "
              "the preference slowly; a faster rotation head makes rotation noisy instead of right.")
header(s, "Ablations", "Can the model learn DART at all?")
have = [(n, lab, sh, q) for n, lab, sh, q in ABL if losscheck(n) is not None]
if have:
    gaps = [round(losscheck(n)[0] - losscheck(n)[1], 2) for n, *_ in have]
    bar_chart(s, 0.5, 1.95, 6.3, 4.6, [lab for _, lab, *_ in have], gaps,
              [MUTED if n == "baseline_lr1e5" else (AMBER if n == "fit_rh" else PINK) for n, *_ in have],
              horizontal=True, label_fmt='0.00', axis_max=1.2, gap=45, font_size=12)
text(s, 0.6, 1.6, 6.2, 0.4, "Preference for copying (loss with true grasp − loss with copied grasp)", size=12, color=MUTED)
hdr = ["run", "DART share", "follow (peg / sort)", "success Δ (peg / sort)"]
xs = [7.0, 9.05, 10.25, 11.75]; ws = [2.05, 1.2, 1.5, 1.4]
for x, w, h in zip(xs, ws, hdr):
    text(s, x, 1.62, w, 0.5, h.upper(), size=10, bold=True, color=CYAN, font=HEAD)
for i, (n, lab, sh, q) in enumerate(ABL):
    y = 2.15 + i * 0.62
    card(s, 6.9, y, 6.0, 0.54, line=LINE, radius=0.12)
    text(s, xs[0], y, ws[0], 0.54, lab, size=12, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, xs[1], y, ws[1], 0.54, sh, size=12, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    fo = qprobe(q) if q else None
    if n == "dart_lr1e5":
        fo = probe("dart_lr1e5", "train")
    v = f"{fo[TASKS3[0]]:.2f} / {fo[TASKS3[1]]:.2f}" if fo else "–"
    text(s, xs[2], y, ws[2], 0.54, v, size=13, bold=True, color=PINK if fo else MUTED, anchor=MSO_ANCHOR.MIDDLE)
    sc = model_success(n) if n != "baseline_lr1e5" else {}
    if n == "baseline_lr1e5":
        v, col = "59 / 38", TXT
    elif all(t in sc for t in TASKS3[:2]):
        v = " / ".join(f"{sc[t][1] - sc[t][0]:+d}" for t in TASKS3[:2]); col = TXT
    else:
        v, col = ("not run" if n.startswith("fit") else "running"), MUTED
    text(s, xs[3], y, ws[3], 0.54, v, size=13, bold=True, color=col, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 6.68, 12.3, 0.6, "Follow: share of a rotated pre-grasp the predicted grasp keeps, on DART training views (1 = copies, "
     "0 = learned DART). Fit tests: insert peg + sort shape only, 4 extra DART frames per sample, lr 1e-5, "
     + ("closed loop only at 8k steps. " if ABL[5][0] == "fit_x4_s8000" else "no closed-loop eval. ") + "Amber: the gap shrinks mostly because rotation gets noisy (demo-frame yaw error 1° → 7–8°); the 4k fit test pays 4–5°. "
     "Success Δ vs baseline on 100 scenes (baseline row: successes), none significant.", size=11, color=MUTED)

# 20 ── takeaways
winners = [n for n in ("dart_lr1e5", "dart8_p1") if any(v[1] > v[0] and v[4] < 0.05 for v in model_success(n).values())]
FOURTH = (("04", "A non-oracle fix works", f"Aligning that yaw (oracle) gives +24 pts on insert peg; {winners[0]} recovers part of it "
           "without an oracle (see ablations).", LIME) if winners else
          ("04", "The fix is still open", "Aligning that yaw (oracle) gives +24 pts on insert peg. DART views, without an "
           "oracle, did not change the copying: a fine-tune barely learns them.", LIME))
s = new_slide("title", "Close. Four takeaways and the next steps.")
text(s, 0.7, 0.55, 12, 0.4, "TAKEAWAYS", size=13, color=CYAN, bold=True, font=HEAD)
text(s, 0.7, 0.9, 12, 0.9, "What breaks 3D Diffuser Actor here", size=36, bold=True, font=HEAD)
tk = [("01", "Precision isn't the bottleneck", "Part tokens, part zoom and c2f sharpen offline predictions; none beats the released checkpoint in closed loop.", CYAN),
      ("02", "Failures are jams", "The aim is fine (~2 mm). The object sits rotated in the hand and jams: 42/44 insert-peg failures.", PINK),
      ("03", "One yaw, copied", "The in-hand yaw is the pre-grasp yaw (7° median), kept by the grasp (slope ≈ 1), read from vision.", AMBER),
      FOURTH]
for i, (n, t, d, c) in enumerate(tk):
    x = 0.7 + (i % 2) * 6.1; y = 2.05 + (i // 2) * 2.35
    card(s, x, y, 5.85, 2.1, line=c)
    text(s, x + 0.3, y + 0.2, 1.2, 0.8, n, size=40, bold=True, color=c, font=HEAD, glow_col=c)
    text(s, x + 1.45, y + 0.28, 4.2, 0.5, t, size=19, bold=True, font=HEAD)
    text(s, x + 1.45, y + 0.8, 4.2, 1.2, d, size=14, color=MUTED)
text(s, 0.7, 6.85, 12, 0.4, "Next: DART views from the start, demos at full weight · a separate grasp-yaw head · stall → lift and retry",
     size=13, color=MUTED)

# 19 ── appendix
s = new_slide("content", "Appendix: what counts as privileged, and how the statistics were done.")
header(s, "Appendix", "What is privileged, and how we tested")
rows = [("Part-aware sampling, part zoom", "Oracle part boxes from the simulator", True),
        ("Coarse-to-fine zoom (c2f)", "Gripper pose + own predicted keypose", False),
        ("In-hand compensation (release / carry)", "True in-hand object pose", True),
        ("Pre-grasp align", "True object pose at the first step", True),
        ("Copying test ±10°", "None (object pose only measured)", False),
        ("DART fine-tune", "Simulator used to render training data only", False)]
for i, (a, b, orc) in enumerate(rows):
    y = 1.8 + i * 0.62
    card(s, 0.6, y, 7.6, 0.52, fill=CARD, line=AMBER if orc else LINE, radius=0.2)
    text(s, 0.8, y, 3.75, 0.52, a, size=13, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 4.5, y, 3.6, 0.52, b, size=13, color=AMBER if orc else MUTED, anchor=MSO_ANCHOR.MIDDLE)
text(s, 8.6, 1.8, 4.2, 4.4, [[("Statistics", {"color": CYAN, "bold": True, "size": 18, "font": HEAD})],
                             "Same 100 held-out scenes per task for every condition; exact two-sided McNemar on paired outcomes; "
                             "Wilson 95% CIs; Holm correction where many tests are reported.",
                             [("Nondeterminism", {"color": CYAN, "bold": True, "size": 18, "font": HEAD})],
                             "GPU diffusion sampling is not bit-exact: reruns differ by ~0.65° median in grasp yaw, so tests "
                             "compare conditions run in the same batch.",
                             [("Everything", {"color": CYAN, "bold": True, "size": 18, "font": HEAD})],
                             "RESULTS.md, results/*.md and per-episode files in the repo."], size=13, spacing=6)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("saved", OUT)
