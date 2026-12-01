"""Group 24 final-presentation deck (16-831, Fall 2026), styled after the course's shared Google Slides deck:
white 16:9 slides (10 x 5.625 in = 720 x 405 pt), Arial, a "Group 24 / Members" divider first, section pills + a
spaced-caps kicker above a bold left-aligned title, big figures and native charts, small captions, slide numbers.

Numbers come from RESULTS.md / results/*.md of ~/harsh/partzoom_project (and ~/harsh/SAM2Act/README.md for the
SAM2Act re-implementation); the DART learning curve is read from the loss-check logs, so it picks up new points.
usage: ~/deck_env/bin/python partzoom/viz/build_group24.py [out.pptx]
"""
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt, Emu
from PIL import Image

H = Path.home()
F = H / "harsh/partzoom_project/figs"
SA = H / "harsh/SAM2Act/assets"
LG = H / "3d_diffuser_actor/logs_partzoom"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "harsh/partzoom_project/final/Group24_PartZoom.pptx"

FONT = "Arial"
TXT, MUTED, LIGHT, PILL = "202124", "5F6368", "F1F3F4", "DADCE0"
BLUE, BLUE2, BLUE3, GREY, DGREY = "1A73E8", "669DF6", "AECBFA", "9AA0A6", "5F6368"
AMBER, RED, GREEN, TEAL = "E37400", "D93025", "1E8E3E", "12A4B8"
SECTIONS = ["BACKGROUND", "IDEA", "RESULTS", "DIAGNOSIS", "SUMMARY"]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(10), Inches(5.625)
BLANK = prs.slide_layouts[6]
N = [0]


def rgb(h):
    return RGBColor.from_string(h)


def text(s, x, y, w, h, content, size=14, bold=False, color=TXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         italic=False, spacing=None, name=None, para_after=0):
    """content: str, or list of paragraphs; a paragraph is a str or a list of (text, {opts}) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) else [content]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(para_after)
        runs = p if isinstance(p, list) else [(p, {})]
        for t, o in runs:
            r = para.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
            if spacing:
                r._r.get_or_add_rPr().set("spc", str(spacing))
    return tb


def rect(s, x, y, w, h, fill, rounded=True, line=None, radius=0.08):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                            Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(0.75)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    if rounded:
        sh.adjustments[0] = min(0.5, radius / min(w, h))
    return sh


def circle(s, x, y, d, fill, label, size=14):
    sh = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(size), True, rgb("FFFFFF")


def img(s, path, x, y, w, h, align="center"):
    """Fit the image inside the box (x, y, w, h), keeping its aspect ratio."""
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    px = x + (w - pw) / 2 if align == "center" else (x if align == "left" else x + w - pw)
    py = y + (h - ph) / 2
    return s.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))


def new(section=None, kicker=None, title=None, notes=None):
    s = prs.slides.add_slide(BLANK)
    N[0] += 1
    if section is not None:
        for i in range(len(SECTIONS)):
            rect(s, 0.5 + i * 0.36, 0.36, 0.3, 0.075, BLUE if i == section else PILL, radius=0.035)
        text(s, 2.4, 0.29, 7.1, 0.22, (kicker or SECTIONS[section]).upper(), size=10, bold=True, color=BLUE, spacing=150)
        text(s, 0.5, 0.56, 9.0, 0.5, title, size=24, bold=True, color=TXT, name="Title")
        text(s, 9.0, 5.25, 0.5, 0.2, str(N[0]), size=9, color=MUTED, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def caption(s, t, y=5.08):
    text(s, 0.5, y, 8.3, 0.4, t, size=10, color=MUTED)


def stat(s, x, y, w, big, label, color=BLUE, big_size=30, label_size=12):
    text(s, x, y, w, 0.5, big, size=big_size, bold=True, color=color)
    text(s, x, y + 0.14 + big_size * 0.016, w, 0.6, label, size=label_size, color=TXT)


def style_chart(ch, legend=True, maxv=None, fmt="0", label_size=11, gridlines=False, minv=0):
    ch.font.name = FONT
    ch.font.size = Pt(label_size)
    ch.font.color.rgb = rgb(MUTED)
    ch.has_title = False
    if legend:
        ch.has_legend = True
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(label_size)
        ch.legend.font.name = FONT
    else:
        ch.has_legend = False
    va = ch.value_axis
    va.has_major_gridlines = gridlines
    if gridlines:
        va.major_gridlines.format.line.color.rgb = rgb("E8EAED")
    va.visible = False
    if maxv is not None:
        va.maximum_scale = maxv
    va.minimum_scale = minv
    ca = ch.category_axis
    ca.format.line.color.rgb = rgb(PILL)
    ca.tick_labels.font.size = Pt(label_size)
    ca.tick_labels.font.color.rgb = rgb(TXT)
    ca.has_major_gridlines = False
    pl = ch.plots[0]
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.font.size = Pt(label_size)
    dl.font.color.rgb = rgb(TXT)
    try:
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
    except Exception:
        pass


def bars(s, x, y, w, h, cats, series, fmt="0", maxv=None, legend=True, horizontal=False, gap=60, overlap=0,
         point_colors=None, label_size=11):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals, _ in series:
        cd.add_series(name, vals)
    t = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = s.shapes.add_chart(t, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    style_chart(ch, legend=legend, maxv=maxv, fmt=fmt, label_size=label_size)
    pl = ch.plots[0]
    pl.gap_width = gap
    pl.overlap = overlap
    for ser, (_, _, col) in zip(pl.series, series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
        ser.invert_if_negative = False
    if point_colors:
        for i, c in enumerate(point_colors):
            pt = pl.series[0].points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = rgb(c)
    if horizontal:
        ch.category_axis.reverse_order = True
        ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    return ch


def losscheck(name):
    for f in (LG / f"losscheck_{name}.log", LG / "losscheck_first3.log"):
        if f.exists():
            for line in open(f):
                if f"/{name}/last.pth" in line:
                    m = re.search(r"true-label ([0-9.]+)\s+copy-label ([0-9.]+)", line)
                    return float(m.group(1)) - float(m.group(2))
    return None


# 1 ── course divider, exactly as in the shared deck
s = new(notes="Group 24. (Course divider slide, matches the shared deck.)")
text(s, 0.5, 1.95, 9.0, 0.9, "Group 24", size=48, color="000000", align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
text(s, 0.3, 2.95, 9.4, 0.5, "Members: Harshvardhan Aditya, Raghav Mehta, Ishita Srivastava", size=18, color="595959",
     align=PP_ALIGN.CENTER)

# 2 ── title
s = new(notes="We worked on making 3D Diffuser Actor look closer at the part of the object that matters for precise "
              "insertion, and then on finding out what actually makes these precise tasks fail.")
text(s, 0.5, 0.75, 4.6, 0.25, "16-831 · ROBOT LEARNING · FALL 2026", size=10, bold=True, color=BLUE,
     spacing=150)
text(s, 0.5, 1.2, 4.7, 0.8, "PartZoom", size=44, bold=True)
text(s, 0.5, 2.05, 4.5, 1.0, "Looking closer at the part that matters in 3D Diffuser Actor", size=20, color=TXT)
text(s, 0.5, 3.35, 4.5, 0.6, ["Harshvardhan Aditya · Raghav Mehta · Ishita Srivastava", "Group 24"], size=13, color=MUTED,
     para_after=3)
img(s, F / "deck/task_peg.png", 5.3, 0.55, 4.2, 2.85)
img(s, F / "deck/task_sort.png", 5.3, 3.5, 2.05, 1.39)
img(s, F / "deck/task_slide.png", 7.45, 3.5, 2.05, 1.39)

# 3 ── background
s = new(0, "Background", "Precise insertion is where strong policies still fail",
        notes="3D Diffuser Actor is a strong keyframe policy on RLBench. On three precision tasks the released checkpoint "
              "still fails half of insert peg and 60% of sort shape. These need millimetre and degree accuracy at the "
              "part that touches: the ring's hole, the shape's edge.")
for i, (f, name, sr, desc) in enumerate([("task_peg", "Insert peg", "51%", "put the square ring on the spoke"),
                                         ("task_sort", "Sort shape", "40%", "drop the shape into its hole"),
                                         ("task_slide", "Slide block", "98%", "push the block onto a target")]):
    x = 0.5 + i * 3.07
    img(s, F / f"deck/{f}.png", x, 1.25, 2.85, 1.93)
    text(s, x, 3.3, 2.85, 0.3, name, size=14, bold=True)
    text(s, x, 3.58, 2.85, 0.3, desc, size=12, color=MUTED)
    text(s, x, 3.95, 2.85, 0.55, sr, size=30, bold=True, color=RED if i < 2 else GREEN)
    text(s, x, 4.5, 2.85, 0.3, "success, released 3DDA", size=12, color=TXT)
caption(s, "3D Diffuser Actor (Ke et al., 2024), released PerAct checkpoint; RLBench, 100 held-out test scenes per task.")

# 4 ── problem & prior work
s = new(0, "Problem & prior work", "3DDA looks evenly; zoom methods look closer",
        notes="3DDA's trajectory tokens attend to only 819 of the 4096 scene tokens, picked by farthest-point sampling. "
              "Only 11% of them land on the parts. RVT-2 and SAM2Act get millimetre precision by zooming in. Our "
              "question: can 3DDA get part-level detail inside the same token budget?")
cards = [("3D Diffuser Actor", "Ke et al., 2024", "Diffusion over 3D scene tokens. Trajectory tokens attend to 819 of 4096 "
          "tokens, chosen by farthest-point sampling."),
         ("RVT-2", "Goyal et al., 2024", "Coarse-to-fine: re-render a zoomed view around the first prediction for "
          "millimetre precision."),
         ("SAM2Act", "Fang et al., 2025", "SAM2 image features plus coarse-to-fine zoom; 86.8% on RLBench-18.")]
for i, (t, cite, d) in enumerate(cards):
    y = 1.3 + i * 1.18
    rect(s, 0.5, y, 5.3, 1.02, LIGHT)
    text(s, 0.7, y + 0.12, 3.3, 0.3, t, size=14, bold=True)
    text(s, 3.9, y + 0.14, 1.75, 0.3, cite, size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    text(s, 0.7, y + 0.42, 4.95, 0.6, d, size=12, color=TXT)
text(s, 6.2, 1.3, 3.3, 0.8, "11%", size=54, bold=True, color=BLUE)
text(s, 6.2, 2.15, 3.3, 0.8, "of 3DDA's 819 selected tokens fall on the parts that touch (ring, spoke, shape, hole)",
     size=13)
rect(s, 6.2, 3.3, 3.3, 1.2, "E8F0FE")
text(s, 6.4, 3.42, 2.95, 1.0, [[("Our question: ", {"bold": True, "color": BLUE}),
                                ("can 3DDA get part-level detail inside the same token budget?", {})]], size=14,
     anchor=MSO_ANCHOR.MIDDLE)
caption(s, "Token share measured on 260 held-out keyframes over the three tasks.")

# 5 ── SAM2Act re-implementation: zoom works
s = new(0, "Prior work, re-implemented", "Why zoom: our SAM2Act re-implementation",
        notes="To understand coarse-to-fine zoom we re-implemented SAM2Act in plain PyTorch and loaded the official "
              "weights. Zooming in four times cuts the position error from 0.21 to 0.08 cm on open drawer. The memory "
              "variant also solves the ambiguous reopen-drawer step 8 of 8 times, against 2 of 8 without memory.")
img(s, SA / "3_stage1_heatmaps.png", 0.5, 1.2, 3.55, 2.35)
img(s, SA / "4_stage2_heatmaps.png", 4.2, 1.2, 3.55, 2.35)
text(s, 0.5, 3.6, 3.55, 0.3, "Stage 1: whole scene", size=12, bold=True, align=PP_ALIGN.CENTER)
text(s, 4.2, 3.6, 3.55, 0.3, "Stage 2: 4× zoom around stage 1", size=12, bold=True, align=PP_ALIGN.CENTER)
stat(s, 7.95, 1.25, 1.6, "0.21 → 0.08", "cm median position error, stage 1 → stage 2", big_size=20)
stat(s, 7.95, 2.75, 1.6, "8/8 vs 2/8", "ambiguous step solved, with vs without memory", big_size=20, color=TEAL)
text(s, 0.5, 4.1, 7.3, 0.6, "Zooming in on the region that matters buys precision. PartZoom brings that idea into "
     "3DDA's token budget, focused on the object part.", size=13)
caption(s, "Team re-implementation (github.com/ROBO-RHI/SAM2Act) with the official checkpoints; offline, RLBench "
        "open_drawer (3 episodes, 9 keyframes) and MemoryBench reopen_drawer (8 episodes). Green = truth, × = prediction.")

# 6 ── idea
s = new(1, "Our idea", "Spend the token budget on the part that matters",
        notes="Three variants. Part-aware sampling fills up to half of the 819 tokens from the part regions first. Part "
              "zoom re-encodes high-resolution crops around each part into 256 fine tokens. Coarse-to-fine needs no "
              "oracle: it crops around the gripper and the model's own first prediction. Together they move half of the "
              "budget onto the parts.")
img(s, F / "deck/poster_token_focus.png", 0.45, 1.15, 3.6, 3.85)
steps = [("1", "Part-aware sampling", "Fill up to half of the 819 tokens from the part regions first; FPS for the rest."),
         ("2", "Part zoom", "Re-encode 128 × 128 RGB-D crops around each part into 256 fine tokens, in the same 3D frame."),
         ("3", "Coarse-to-fine, no oracle", "Crop around the gripper and the model's own first-pass target; read through "
          "a zero-initialised gated cross-attention.")]
for i, (n, t, d) in enumerate(steps):
    y = 1.2 + i * 0.98
    circle(s, 4.35, y + 0.02, 0.42, BLUE if i < 2 else TEAL, n)
    text(s, 4.95, y, 4.55, 0.3, t, size=15, bold=True)
    text(s, 4.95, y + 0.32, 4.55, 0.6, d, size=12, color=TXT)
rect(s, 4.35, 4.15, 5.15, 0.75, "E8F0FE")
text(s, 4.55, 4.2, 4.85, 0.65, [[("11% → 51%", {"bold": True, "color": BLUE, "size": 20}),
                                 ("   of the 819 tokens on the parts", {"size": 13})]], anchor=MSO_ANCHOR.MIDDLE)
caption(s, "Part regions (1, 2) come from the simulator: oracle, privileged information. Variant 3 uses none. "
        "Left: tokens kept by FPS (11% on the parts) vs ours (48%).")

# 7 ── offline precision
s = new(2, "Results · precision", "Zoom cuts the insertion error by more than half",
        notes="Offline, on held-out demos, part focus plus zoom cuts the insert-peg position error at the insertion "
              "keyframes from 0.63 to 0.23 cm. The same gain appears at every learning rate we trained with.")
bars(s, 0.4, 1.1, 5.9, 3.85, ["lr 1e-4", "lr 2e-5", "lr 1e-5"],
     [("FPS baseline (upstream)", (0.63, 0.74, 0.54), GREY), ("Ours: part sampling + zoom", (0.23, 0.27, 0.27), BLUE)],
     fmt="0.00", maxv=0.85, gap=70)
text(s, 0.5, 1.05, 5.8, 0.3, "Insert-peg position error at insertion keyframes (cm), lower is better", size=12,
     color=MUTED)
stat(s, 6.7, 1.3, 2.8, "−63%", "position error, 0.63 → 0.23 cm (matched lr 1e-4)", big_size=40)
stat(s, 6.7, 2.75, 2.8, "3 / 3", "learning rates with the same gain", big_size=28)
stat(s, 6.7, 3.85, 2.8, "−0.23 cm", "pooled over 3 tasks [95% CI −0.60, −0.01]", big_size=22, color=TXT)
caption(s, "Offline, 20 held-out demos per task × 2 seeds; each bar pair = same data, recipe and 819-token budget. "
        "Insertion keyframes = second half of each episode.")

# 8 ── closed loop vs matched baseline
s = new(2, "Results · closed loop", "Part focus beats its matched baseline",
        notes="In simulation, against the baseline trained with exactly the same data and recipe, all three variants are "
              "ahead: part sampling by 12 points on insert peg and 5 points pooled. With 50 scenes per task these gains "
              "are not yet statistically significant.")
bars(s, 0.4, 1.1, 6.2, 3.85, ["Insert peg", "Sort shape", "Pooled (3 tasks)"],
     [("FPS baseline", (26, 34, 51), GREY), ("Part sampling", (38, 42, 57), BLUE3), ("Part zoom", (34, 34, 55), BLUE2),
      ("Part sampling + zoom", (36, 38, 57), BLUE)], maxv=70, gap=55)
text(s, 0.5, 1.05, 6.0, 0.3, "Success rate (%), 50 test scenes per task", size=12, color=MUTED)
stat(s, 7.0, 1.3, 2.5, "+12 pts", "insert peg, part sampling vs its baseline", big_size=34)
stat(s, 7.0, 2.6, 2.5, "+5.3 pts", "pooled, part sampling and part + zoom", big_size=34)
text(s, 7.0, 3.95, 2.5, 0.8, "Same data, recipe (lr 1e-4) and token budget; only the token choice differs.", size=12,
     color=MUTED)
caption(s, "Paired exact McNemar on the same scenes: p = 0.21–0.50, not yet significant at 50 scenes per task.")

# 9 ── where to zoom
s = new(2, "Ablation", "Where you zoom matters",
        notes="Is it the zoom or where it looks? With the same budget, crops and recipe, zooming on random regions is "
              "the worst model we trained, offline and in closed loop. Zooming on the task-relevant area is clearly "
              "better; whole object and part are about equal.")
bars(s, 0.4, 1.3, 4.4, 3.1, ["Random region", "Part", "Whole object"], [("success", (49, 55, 58), GREY)], maxv=70,
     legend=False, gap=60, point_colors=[GREY, BLUE, BLUE2])
text(s, 0.5, 1.05, 4.3, 0.3, "Closed-loop success, pooled (%)", size=12, color=MUTED)
bars(s, 5.1, 1.3, 4.4, 3.1, ["Random region", "Part", "Whole object"], [("err", (0.71, 0.40, 0.43), GREY)], fmt="0.00",
     maxv=0.85, legend=False, gap=60, point_colors=[GREY, BLUE, BLUE2])
text(s, 5.2, 1.05, 4.3, 0.3, "Position error at insertion keyframes (cm)", size=12, color=MUTED)
rect(s, 0.5, 4.55, 9.0, 0.5, "E8F0FE")
text(s, 0.7, 4.58, 8.7, 0.44, [[("Part vs random zoom: ", {"bold": True, "color": BLUE}),
                                ("+6 pts success, −0.31 cm error (95% CI −0.57, −0.10). Object ≈ part.", {})]], size=13,
     anchor=MSO_ANCHOR.MIDDLE)
caption(s, "All three zoom only (563 FPS + 256 fine tokens), same 8 crops of 128 × 128 and lr 1e-4; only crop placement "
        "differs. 50 scenes per task.", y=5.12)

# 10 ── 100 scenes, stronger baselines
s = new(2, "Results · 100 scenes", "With a gentler fine-tune, the gains split by task",
        notes="Lowering the learning rate made every model stronger, so we re-ran on 100 scenes per task. Part focus "
              "plus zoom gains 7 points on sort shape but loses 17 on insert peg, even though its insert-peg error is "
              "half the baseline's. Pooled, everything is within 2 points of the released checkpoint. So better aim does "
              "not turn into success. Why?")
bars(s, 0.4, 1.1, 6.0, 3.85, ["Insert peg", "Sort shape"],
     [("Released 3DDA", (51, 40), DGREY), ("FPS baseline (lr 1e-5)", (59, 38), GREY),
      ("Ours: part + zoom (lr 1e-5)", (42, 45), BLUE), ("Ours: coarse-to-fine, no oracle", (57, 41), TEAL)],
     maxv=75, gap=60)
text(s, 0.5, 1.05, 5.9, 0.3, "Success rate (%), 100 test scenes per task", size=12, color=MUTED)
stat(s, 6.8, 1.3, 2.7, "+7 pts", "sort shape, part + zoom vs its baseline (p = 0.21)", big_size=32)
stat(s, 6.8, 2.55, 2.7, "−17 pts", "insert peg, despite half the position error", big_size=32, color=RED)
rect(s, 6.8, 3.8, 2.7, 0.95, LIGHT)
text(s, 6.95, 3.85, 2.45, 0.85, "Better aim does not become success. Why do episodes fail?", size=13, bold=True,
     anchor=MSO_ANCHOR.MIDDLE)
caption(s, "Pooled over 3 tasks every model is within 2 points of the released 63% (189/300). Paired exact McNemar.")

# 11 ── failures are jams
s = new(3, "Diagnosis", "Failures are jams, not misses",
        notes="We replayed every failure. The policy aims as well in failures as in successes, about 2 mm. What differs "
              "is how the ring sits in the gripper: rotated by 13 degrees in failures against 4 in successes, so it "
              "jams on the spoke. That happens in 42 of 44 insert-peg failures.")
img(s, F / "deck/jam_fail_insert_onto_square_peg_ep81_fail_ok.png", 0.5, 1.15, 2.9, 2.7)
img(s, F / "deck/jam_ok_insert_onto_square_peg_ep81_fail_ok.png", 3.55, 1.15, 2.9, 2.7)
text(s, 0.5, 3.92, 2.9, 0.5, "Ring rotated in the gripper: jams on the spoke", size=12, bold=True, color=RED,
     align=PP_ALIGN.CENTER)
text(s, 3.55, 3.92, 2.9, 0.5, "Pre-grasp aligned (privileged): slides on", size=12, bold=True, color=GREEN, align=PP_ALIGN.CENTER)
stat(s, 6.85, 1.15, 2.65, "~2 mm", "aim error in failures, the same as in successes", big_size=28, color=TXT)
stat(s, 6.85, 2.3, 2.65, "13° vs 4°", "ring rotated in the hand, failures vs successes", big_size=28, color=RED)
stat(s, 6.85, 3.45, 2.65, "42 / 44", "insert-peg failures stall on the spoke", big_size=28, color=RED)
caption(s, "Simulator replays of baseline_lr1e5 failures, 100 scenes per task (in-hand yaw p = 2×10⁻⁶). Right image: "
        "same scene with the pre-grasp aligned (privileged), for comparison.", y=4.6)

# 12 ── root cause: copied yaw
s = new(3, "Root cause", "The grasp copies the pre-grasp yaw",
        notes="Where does the rotation come from? The policy picks the gripper's yaw at the pre-grasp, from the far "
              "view, about 7 degrees off. Then the grasp step simply keeps that yaw. When we rotate the pre-grasp by 10 "
              "degrees, the grasp follows one to one. And it reads this from the images: the history input carries no "
              "rotation at all.")
img(s, F / "deck/gifs/mechanism_insert_onto_square_peg_ep81_fail_ok.gif", 0.5, 1.12, 9.0, 3.05)
stat(s, 0.5, 4.2, 2.9, "7°", "median pre-grasp yaw error, from the far view", big_size=24)
stat(s, 3.55, 4.2, 2.9, "slope ≈ 1", "rotate the pre-grasp ±10°, the grasp follows", big_size=24)
stat(s, 6.6, 4.2, 2.9, "0.0°", "effect of rotating the history input: the copy is visual", big_size=24, color=TXT)
caption(s, "Left: the policy as trained; right: same scene with only the pre-grasp yaw aligned (privileged).", y=5.25)

# 13 ── upper bound
s = new(3, "Upper bound · privileged", "Fixing one yaw is worth +24 points",
        notes="How much is this worth? If we give the policy the true object pose, either to correct the release or to "
              "align the pre-grasp yaw, insert peg goes from 57 to 81 percent, highly significant. That is the size of "
              "the prize for a fix without the oracle.")
bars(s, 0.4, 1.1, 6.0, 3.85, ["Insert peg", "Sort shape"],
     [("Policy (baseline_lr1e5)", (57, 41), GREY), ("+ release corrected (oracle)", (80, 54), "F9AB00"),
      ("+ pre-grasp yaw aligned (oracle)", (81, 52), AMBER)], maxv=95, gap=60)
text(s, 0.5, 1.05, 5.9, 0.3, "Success rate (%), 100 test scenes per task", size=12, color=MUTED)
stat(s, 6.8, 1.3, 2.7, "57 → 81%", "insert peg, aligned pre-grasp yaw (p = 7×10⁻⁵)", big_size=32, color=AMBER)
stat(s, 6.8, 2.6, 2.7, "41 → 54%", "sort shape, release corrected (p = 0.007)", big_size=32, color=AMBER)
text(s, 6.8, 3.9, 2.7, 0.8, "Amber = uses the true object pose (privileged). It bounds what a real fix can gain.",
     size=12, color=MUTED)
caption(s, "Paired exact McNemar on the same 100 scenes per task.")

# 14 ── DART
dart = [("0", losscheck("baseline_lr1e5")), ("1k", losscheck("fit_x4")), ("2k", losscheck("fit_x4_s2000")),
        ("4k", losscheck("fit_x4_s4000")), ("6k", losscheck("fit_x4_s6000")), ("8k", losscheck("fit_x4_s8000"))]
dart = [(k, round(v, 2)) for k, v in dart if v is not None]
last = dart[-1]
s = new(3, "Next step · no oracle", "Teaching the grasp to re-estimate the yaw",
        notes="Without the oracle, we render the arm at rotated pre-grasps and label them with the true grasp, DART "
              "style. A short fine-tune did not change success. The copying prior is strong, but it does move: the "
              "model's preference for copying shrinks steadily with training. A longer run is in progress.")
for i, (f, lab) in enumerate([("dart_wrist_minus", "−23°"), ("dart_wrist_demo", "demo"), ("dart_wrist_plus", "+22°")]):
    x = 0.5 + i * 1.32
    img(s, F / f"deck/{f}.png", x, 1.25, 1.22, 1.22)
    text(s, x, 2.52, 1.22, 0.3, lab, size=12, bold=True, align=PP_ALIGN.CENTER)
text(s, 0.5, 2.9, 3.9, 0.6, "Rendered pre-grasp views rotated by δ; the label is always the demo's true grasp.",
     size=12, color=TXT)
rect(s, 0.5, 3.65, 3.9, 1.1, LIGHT)
text(s, 0.65, 3.7, 3.65, 1.0, [[("Short fine-tune: ", {"bold": True}), ("194 vs 194 of 300, unchanged. ", {}),
                                ("The copying prior is entrenched, but it moves with more training.", {})]], size=12,
     anchor=MSO_ANCHOR.MIDDLE)
cd = CategoryChartData()
cd.categories = [k for k, _ in dart]
cd.add_series("Preference for copying", [v for _, v in dart])
ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(4.75), Inches(1.4), Inches(4.75), Inches(3.4), cd).chart
style_chart(ch, legend=False, maxv=1.2, fmt="0.00", minv=min(0, min(v for _, v in dart)))
ch.plots[0].data_labels.position = XL_LABEL_POSITION.ABOVE
ser = ch.plots[0].series[0]
ser.format.line.color.rgb = rgb(BLUE)
ser.format.line.width = Pt(2.5)
ser.smooth = False
ser.marker.format.fill.solid()
ser.marker.format.fill.fore_color.rgb = rgb(BLUE)
ser.marker.format.line.color.rgb = rgb(BLUE)
text(s, 4.85, 1.05, 4.65, 0.35, "Loss(true grasp) − loss(copied grasp) on DART views, by training steps", size=12,
     color=MUTED)
caption(s, f"Positive = the model still prefers to copy; 0 = no preference. Fine-tune with ~55% DART frames, lr 1e-5 "
        f"(insert peg + sort shape). {last[0]} steps: {last[1]:.2f}, down from {dart[0][1]:.2f}.")

# 15 ── summary
s = new(4, "Summary & final report", "What we learned",
        notes="To summarise: part focus works where we aimed it, at precision, and beats its matched baseline. The "
              "remaining failures are a rotation in the hand, inherited from a copied pre-grasp yaw, and fixing that "
              "is worth 24 points. For the final report we will finish the long DART run and try a grasp-yaw head and a "
              "stall-and-retry rule. Thank you!")
items = [("4.7× more tokens on the parts; insertion error −63%", "part-aware sampling + part zoom, same 819-token budget",
          BLUE),
         ("Beats its matched baseline in closed loop", "+12 pts insert peg, +5 pooled (n.s.); zoom placement matters", BLUE),
         ("Failures are in-hand rotation, not aim", "the grasp copies a 7°-off pre-grasp yaw; fixing it: +24 pts (oracle)",
          AMBER),
         ("Next: remove the copying without an oracle", "long DART training · grasp-yaw head · stall → lift and retry",
          TEAL)]
for i, (t, d, c) in enumerate(items):
    y = 1.2 + i * 0.86
    circle(s, 0.5, y, 0.46, c, str(i + 1), size=15)
    text(s, 1.15, y - 0.02, 5.2, 0.3, t, size=15, bold=True)
    text(s, 1.15, y + 0.3, 5.2, 0.4, d, size=12, color=MUTED)
rect(s, 6.6, 1.2, 2.9, 2.75, LIGHT)
text(s, 6.8, 1.32, 2.55, 0.3, "FINAL REPORT", size=10, bold=True, color=BLUE, spacing=150)
text(s, 6.8, 1.68, 2.55, 2.5, ["100-scene results for every variant", "DART learning curve to 8k steps + closed loop",
                               "Failure analysis and oracle bounds", "Code, checkpoints, videos: GitHub ROBO-RHI"],
     size=12, para_after=8)
text(s, 0.5, 4.75, 9.0, 0.4, "Thank you! Questions?", size=20, bold=True, color=BLUE)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("wrote", OUT, "slides:", N[0])
