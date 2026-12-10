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
from pptx.chart.data import CategoryChartData, XyChartData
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
V = F / "visuals"
LG = H / "3d_diffuser_actor/logs_partzoom"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "harsh/partzoom_project/final/Group24_PartZoom.pptx"

FONT = "Arial"
TXT, MUTED, LIGHT, PILL = "202124", "5F6368", "F1F3F4", "DADCE0"
BLUE, BLUE2, BLUE3, GREY, DGREY = "1A73E8", "669DF6", "AECBFA", "9AA0A6", "5F6368"
AMBER, RED, GREEN, TEAL = "E37400", "D93025", "1E8E3E", "12A4B8"
SECTIONS = ["BACKGROUND", "IDEA", "RESULTS", "DIAGNOSIS", "FIX", "SUMMARY"]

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
        text(s, 2.75, 0.29, 6.75, 0.22, (kicker or SECTIONS[section]).upper(), size=10, bold=True, color=BLUE, spacing=150)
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

def arrow(s, x, y, w=0.32, h=0.26, color=GREY):
    sh = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(color)
    sh.line.fill.background()
    sh.shadow.inherit = False


def box(s, x, y, w, h, title, body, fill=LIGHT, tcolor=TXT, size=12):
    rect(s, x, y, w, h, fill)
    text(s, x + 0.14, y + 0.1, w - 0.28, h - 0.2, [[(title, {"bold": True, "color": tcolor, "size": size + 1})],
                                                   [(body, {"size": size})]], para_after=2, anchor=MSO_ANCHOR.MIDDLE)


# 6 ── idea (animated: token focus keyframe by keyframe)
s = new(1, "Our idea", "Spend the token budget on the part that matters",
        notes="Three variants. Part-aware sampling fills up to half of the 819 tokens from the part regions first. Part "
              "zoom re-encodes high-resolution crops around each part into 256 fine tokens. Coarse-to-fine needs no "
              "oracle: it crops around the gripper and the model's own first prediction. The animation steps through one "
              "insert-peg episode: the baseline's tokens are spread over the whole scene, ours sit on the ring and spoke.")
img(s, V / "token_focus_insert_onto_square_peg.gif", 0.45, 1.1, 3.6, 3.9)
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
caption(s, "Animation: one held-out insert-peg episode, keyframe by keyframe (cyan = part regions; dots = tokens kept). "
        "11% → 51% is over 260 keyframes. Part regions (1, 2) are oracle, privileged inputs; variant 3 uses none.")

# 7 ── in action (animated closed-loop rollout)
s = new(1, "In action", "Same scene, same seed: what each policy attends to",
        notes="Here are both policies on the same held-out sort-shape scene with the same seed. The small insets show the "
              "tokens each one used at its latest decision: ours concentrates them on the shape and the hole. This is one "
              "illustrative scene, not a success-rate claim; the numbers come next. The cost is small: 8% more time per "
              "step, no extra GPU memory.")
img(s, V / "rollout_place_shape_in_shape_sorter_ep27_fail_ok.gif", 0.5, 1.12, 9.0, 3.05)
stat(s, 0.5, 4.2, 2.9, "819", "tokens for both: same budget, same recipe", big_size=24, color=TXT)
stat(s, 3.55, 4.2, 2.9, "+8%", "time per step (1.86 → 2.01 s on a T4)", big_size=24)
stat(s, 6.6, 4.2, 2.9, "Same", "peak GPU memory", big_size=24, color=TXT)
caption(s, "Insets: front and wrist camera, heat = token density, white ring = predicted next keypose. One illustrative "
        "held-out scene (lr 1e-5 pair); part regions are oracle inputs.", y=5.25)

# 8 ── offline precision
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
        "Rotation is not improved (2–5° for every model).")

# 9 ── closed loop vs matched baseline (lr 1e-4)
s = new(2, "Results · closed loop", "At lr 1e-4, part focus beats its matched baseline",
        notes="In simulation, against the baseline trained with exactly the same data and recipe, all three variants are "
              "ahead: part sampling by 12 points on insert peg and 5 points pooled. With 50 scenes per task these gains "
              "are not significant, and this recipe costs the baseline 14 points against the released checkpoint, so the "
              "next slides retest with a gentler fine-tune.")
bars(s, 0.4, 1.1, 6.2, 3.85, ["Insert peg", "Sort shape", "Pooled (3 tasks)"],
     [("FPS baseline", (26, 34, 51), GREY), ("Part sampling", (38, 42, 57), BLUE3), ("Part zoom", (34, 34, 55), BLUE2),
      ("Part sampling + zoom", (36, 38, 57), BLUE)], maxv=70, gap=55)
text(s, 0.5, 1.05, 6.0, 0.3, "Success rate (%), 50 test scenes per task", size=12, color=MUTED)
stat(s, 7.0, 1.3, 2.5, "+12 pts", "insert peg, part sampling vs its baseline", big_size=34)
stat(s, 7.0, 2.6, 2.5, "+5.3 pts", "pooled, part sampling and part + zoom", big_size=34)
text(s, 7.0, 3.85, 2.5, 0.9, "Same data, recipe and token budget; only the token choice differs. But lr 1e-4 costs the "
     "baseline 14 pts vs released.", size=11, color=MUTED)
caption(s, "Paired exact McNemar on the same scenes: p = 0.21–0.50, not significant at 50 scenes per task.")

# 10 ── where to zoom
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
text(s, 0.7, 4.58, 8.7, 0.44, [[("vs random zoom: ", {"bold": True, "color": BLUE}),
                                ("object +9.3 pts (p = 0.029); part +6 pts, −0.31 cm [−0.57, −0.10]. Object ≈ part.", {})]],
     size=13, anchor=MSO_ANCHOR.MIDDLE)
caption(s, "All three zoom only (563 FPS + 256 fine tokens), same 8 crops of 128 × 128 and lr 1e-4; only crop placement "
        "differs. 50 scenes per task.", y=5.12)

# 11 ── 100 scenes, gentler fine-tune: within noise
s = new(2, "Results · 100 scenes", "With a gentle fine-tune, the gap is within noise",
        notes="With a ten times lower learning rate the baseline no longer regresses, and the gap disappears. On 100 "
              "scenes per task part plus zoom is 3 points behind its baseline pooled, not significant. The insert-peg "
              "drop of 17 looked real, but a re-run of the same two checkpoints gave minus 6: the same checkpoint on the "
              "same scenes agrees on only 73 to 91 percent of episodes. Two more zoom variants and a second training seed "
              "all land within 7 points. So better aim does not turn into success. Why?")
bars(s, 0.4, 1.1, 6.0, 3.85, ["Insert peg", "Sort shape"],
     [("Released 3DDA", (51, 40), DGREY), ("FPS baseline (lr 1e-5)", (59, 38), GREY),
      ("Ours: part + zoom (lr 1e-5)", (42, 45), BLUE), ("Ours: coarse-to-fine, no oracle", (57, 41), TEAL)],
     maxv=75, gap=60)
text(s, 0.5, 1.05, 5.9, 0.3, "Success rate (%), 100 test scenes per task", size=12, color=MUTED)
stat(s, 6.8, 1.2, 2.7, "−3 pts", "pooled, part + zoom vs its baseline (p = 0.33); c2f ties (194 vs 194)", big_size=30,
     color=TXT)
stat(s, 6.8, 2.45, 2.7, "73–91%", "agreement when the same checkpoint is re-run: insert −17 → −6 (p = 0.41)",
     big_size=30, color=AMBER)
rect(s, 6.8, 3.85, 2.7, 0.9, LIGHT)
text(s, 6.95, 3.9, 2.45, 0.8, "Better aim does not become success. Why do episodes fail?", size=13, bold=True,
     anchor=MSO_ANCHOR.MIDDLE)
caption(s, "Also within ±7 pts (n.s.): zoom → cross-attention, grasp-phase zoom, and a 2nd baseline training seed. "
        "Pooled, every model is within 2 pts of the released 63%. Paired exact McNemar.")

# 12 ── failures are jams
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

# 13 ── root cause: copied yaw (animated)
s = new(3, "Root cause", "The grasp copies the approach (pre-grasp) yaw",
        notes="Where does the rotation come from? The policy picks the gripper's yaw at the approach, from the far "
              "view, about 10 degrees off offline. The grasp step then simply keeps that yaw: offline it is off by under "
              "one degree, because in the demos the answer is always 'keep the current yaw'. Rotate the approach by 10 "
              "degrees and the grasp follows one to one. And it reads this from the images: the history input carries no "
              "rotation at all.")
img(s, F / "deck/gifs/mechanism_insert_onto_square_peg_ep81_fail_ok.gif", 0.5, 1.12, 9.0, 3.05)
stat(s, 0.5, 4.2, 2.9, "10.4° vs 0.8°", "offline yaw error: approach vs grasp step", big_size=22)
stat(s, 3.55, 4.2, 2.9, "slope ≈ 1", "rotate the approach ±10°, the grasp follows", big_size=22)
stat(s, 6.6, 4.2, 2.9, "0.0°", "effect of rotating the history input: the copy is visual", big_size=22, color=TXT)
caption(s, "Left: the policy as trained; right: same scene with only the approach yaw aligned (privileged). Offline: "
        "baseline_lr1e5, 20 held-out demos × 2 seeds.", y=5.25)

# 14 ── upper bound
s = new(3, "Upper bound · privileged", "Fixing one yaw is worth +24 points",
        notes="How much is this worth? If we give the policy the true object pose, either to correct the release or to "
              "align the approach yaw, insert peg goes from 57 to 81 percent, highly significant, and an independent "
              "session reproduced it, 56 to 80. That is the size of the prize for a fix without the oracle. And once the "
              "yaw is aligned, extra precision adds nothing: coarse-to-fine zoom ties the baseline at 81, and part focus "
              "drops to 66.")
bars(s, 0.4, 1.1, 6.0, 3.85, ["Insert peg", "Sort shape"],
     [("Policy (baseline_lr1e5)", (57, 41), GREY), ("+ release corrected (oracle)", (80, 54), "F9AB00"),
      ("+ approach yaw aligned (oracle)", (81, 52), AMBER)], maxv=95, gap=60)
text(s, 0.5, 1.05, 5.9, 0.3, "Success rate (%), 100 test scenes per task", size=12, color=MUTED)
stat(s, 6.8, 1.3, 2.7, "57 → 81%", "insert peg, approach yaw aligned (p = 7×10⁻⁵)", big_size=32, color=AMBER)
stat(s, 6.8, 2.5, 2.7, "56 → 80%", "independent session, same checkpoint (p < 0.001)", big_size=24, color=AMBER)
text(s, 6.8, 3.58, 2.7, 0.5, "Amber = true object pose (privileged): bounds what a real fix can gain. Sort: +11–13 pts.",
     size=11, color=MUTED)
rect(s, 6.8, 4.18, 2.7, 0.78, LIGHT)
text(s, 6.9, 4.19, 2.5, 0.76, [[("Yaw aligned, zoom adds nothing: ", {"bold": True}),
                               ("c2f 81 = baseline 81; part+zoom 66 (p = 0.006).", {})]],
     size=11, anchor=MSO_ANCHOR.MIDDLE)
caption(s, "Paired exact McNemar on the same 100 scenes per task.")

# 15 ── the angle is in the tokens
s = new(4, "Is the angle even visible?", "The policy's own tokens already know the angle",
        notes="Before building a fix: does the policy see the ring's angle at all? A linear probe on the policy's own "
              "CLIP tokens from the first observation reads the ring's yaw to 3.4 degrees, three times better than the "
              "policy's own approach. SAM2 features or zoomed crops are not significantly better. Controls with shuffled "
              "labels or only the box geometry fail. So the encoder is not the bottleneck; the policy just does not use "
              "what its tokens contain.")
bars(s, 0.4, 1.35, 5.9, 3.55, ["Policy's own approach", "Probe: policy's CLIP tokens", "Probe: CLIP zoom crop",
                               "Probe: SAM2 zoom crop", "Control: box shape only", "Control: shuffled labels"],
     [("err", (10.4, 3.4, 3.6, 2.5, 9.8, 22.6), GREY)], fmt="0.0\"°\"", maxv=27, legend=False, horizontal=True, gap=45,
     point_colors=[RED, BLUE, BLUE2, BLUE2, GREY, GREY])
text(s, 0.5, 1.05, 5.8, 0.3, "Insert peg, first observation: mean abs. ring-yaw error (°), lower is better", size=12,
     color=MUTED)
stat(s, 6.7, 1.3, 2.8, "3×", "more accurate than the policy's own approach (3.4° vs 10.4°)", big_size=40)
stat(s, 6.7, 2.75, 2.8, "No gain", "from SAM2 or zoom (−1.1° [−2.4, +0.3])", big_size=26, color=TXT)
rect(s, 6.7, 3.85, 2.8, 0.9, "E8F0FE")
text(s, 6.85, 3.9, 2.55, 0.8, "Not an encoder problem: the policy ignores what it sees.", size=13, bold=True,
     anchor=MSO_ANCHOR.MIDDLE)
caption(s, "Frozen features at keyframe 0, ridge regression to sin/cos of the yaw (mod 90°), fit on 100 training demos, "
        "tested on 20 held-out demos.")

# 16 ── probe-guided approach: the non-oracle fix
s = new(4, "Fix · no oracle at test time", "Read the angle out, set the approach: +20 points",
        notes="So we read the angle out. From the first observation we pool the policy's own tokens within 12 cm of its own "
              "predicted approach, apply the linear probe, and set the approach yaw to the estimate. The grasp then copies "
              "a correct yaw. Insert peg goes from 56 to 76 percent with no object box and no simulator information at "
              "test time, close to the oracle's 80. It holds with a shifted box and on a second training seed. Sort shape "
              "does not change, and the next slide shows why.")
flow = [("1  Look", "the policy's own tokens within 12 cm of its predicted approach"),
        ("2  Read", "a linear probe gives the ring's yaw (fit on demos)"),
        ("3  Set", "the approach yaw; the grasp copies it")]
for i, (t, d) in enumerate(flow):
    x = 0.5 + i * 3.1
    box(s, x, 1.12, 2.75, 0.82, t, d, fill="E8F0FE", tcolor=BLUE, size=11)
    if i < 2:
        arrow(s, x + 2.78, 1.4, 0.28, 0.26, BLUE2)
bars(s, 0.4, 2.3, 5.9, 2.65, ["Policy", "Probe-guided, no box", "Probe-guided, object box", "Oracle (privileged)"],
     [("insert", (56, 76, 78, 80), GREY)], maxv=95, legend=False, gap=50, point_colors=[GREY, BLUE, BLUE2, AMBER])
text(s, 0.5, 2.08, 5.8, 0.3, "Insert-peg success (%), 100 test scenes", size=12, color=MUTED)
stat(s, 6.7, 2.15, 2.8, "+20 pts", "insert peg, no box, no simulator info at test (p = 0.001)", big_size=30)
stat(s, 6.7, 3.2, 2.8, "92%", "of the oracle's gain (object box); 80% on a 2nd seed", big_size=30)
text(s, 6.7, 4.25, 2.8, 0.6, "Sort shape: unchanged (46%).", size=12, bold=True, color=TXT)
caption(s, "Paired exact McNemar vs the same checkpoint's control run (56%). Training-time privilege: the probe is fit "
        "with demo labels and the 90° symmetry period. Box shifted by 2 cm: still 78%.")

# 17 ── sort shape
s = new(4, "Why not sort shape?", "Sort shape: symmetric shapes, release ignores the grip",
        notes="Why doesn't sort shape improve? Two things the yaw fix does not touch. The prism fails 22 of 23 times: each "
              "look of a symmetric shape comes with several valid grasp labels, and the policy often lands between them "
              "or on a flipped twin. And the release is always at the demo pose: no training demo ever holds a shape "
              "off-nominal, so the policy never learned to compensate its grip. The shape then rests on the sorter top.")
img(s, F / "deck/gifs/mechanism_place_shape_in_shape_sorter_ep95_fail_ok.gif", 0.5, 1.12, 9.0, 3.05)
stat(s, 0.5, 4.2, 2.9, "1 / 23", "prisms succeed; 38 of 58 prism failures hold a flipped grasp", big_size=22, color=RED)
stat(s, 3.55, 4.2, 2.9, "3 labels", "per prism look: symmetric copies get different grasp labels", big_size=22)
stat(s, 6.6, 4.2, 2.9, "slope ≈ 0", "release yaw vs in-hand yaw: the grip is never compensated", big_size=22,
     color=TXT)
caption(s, "Left: policy, shape rests on the sorter top; right: same scene, approach yaw aligned (privileged). "
        "baseline_lr1e5; 1/23 from one run, 38 of 58 pooled over 3 runs.", y=5.25)

# 18 ── de-copying by training: hard
dart = [("0", losscheck("baseline_lr1e5")), ("1k", losscheck("fit_x4")), ("2k", losscheck("fit_x4_s2000")),
        ("4k", losscheck("fit_x4_s4000")), ("6k", losscheck("fit_x4_s6000")), ("8k", losscheck("fit_x4_s8000"))]
dart = [(k, round(v, 2)) for k, v in dart if v is not None]
last = dart[-1]
s = new(4, "Fix by training?", "Training the copying away is slow",
        notes="Can training remove the copying instead? We render the arm at rotated approaches and label them with the "
              "true grasp, DART style; Ishita trained a similar de-copy model with two seeds. Short fine-tunes change "
              "nothing: success is unchanged and the grasp still copies with slope 0.98. With more than half of the "
              "training on these views the preference for copying shrinks, but slowly, and the rotation accuracy on "
              "ordinary frames gets worse. Pushed to 8000 steps, closed loop drops 16 points on insert peg and the grasp yaw "
              "error more than doubles. The readout from the previous slide is the better route.")
for i, (f, lab) in enumerate([("dart_wrist_minus", "−23°"), ("dart_wrist_demo", "demo"), ("dart_wrist_plus", "+22°")]):
    x = 0.5 + i * 1.32
    img(s, F / f"deck/{f}.png", x, 1.25, 1.22, 1.22)
    text(s, x, 2.52, 1.22, 0.3, lab, size=12, bold=True, align=PP_ALIGN.CENTER)
text(s, 0.5, 2.9, 3.9, 0.6, "Rendered approach views rotated by δ; the label is always the demo's true grasp.",
     size=12, color=TXT)
rect(s, 0.5, 3.6, 3.9, 1.2, LIGHT)
text(s, 0.65, 3.65, 3.65, 1.1, [[("Short fine-tunes: ", {"bold": True}),
                                 ("DART 194 vs 194 of 300; de-copy, 2 seeds: −1 / −1.5 pts; copy slope still 0.98.", {})],
                                [("8k steps: ", {"bold": True}),
                                 ("insert peg 43 vs 59 (p = 0.02); grasp yaw error 14° vs 6°.", {})]],
     size=12, anchor=MSO_ANCHOR.MIDDLE, para_after=4)
# true-scale x axis: one category per 1000 steps, blanks spanned (the checkpoints are not evenly spaced)
vals = {0 if k == "0" else int(k[:-1]): v for k, v in dart}
cd = CategoryChartData()
cd.categories = ["0"] + [f"{t}k" for t in range(1, 9)]
cd.add_series("Preference for copying", [vals.get(t) for t in range(9)])
ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(4.75), Inches(1.4), Inches(4.75), Inches(3.4), cd).chart
style_chart(ch, legend=False, maxv=1.2, fmt="0.00", minv=min(0, min(v for _, v in dart)))
ch.plots[0].data_labels.position = XL_LABEL_POSITION.ABOVE
dba = ch._chartSpace.chart.find(qn("c:dispBlanksAs"))
if dba is None:
    dba = ch._chartSpace.chart.makeelement(qn("c:dispBlanksAs"), {})
    ch._chartSpace.chart.find(qn("c:plotVisOnly")).addnext(dba)
dba.set("val", "span")
ser = ch.plots[0].series[0]
ser.format.line.color.rgb = rgb(BLUE)
ser.format.line.width = Pt(2.5)
ser.smooth = False
ser.marker.format.fill.solid()
ser.marker.format.fill.fore_color.rgb = rgb(BLUE)
ser.marker.format.line.color.rgb = rgb(BLUE)
text(s, 4.85, 1.05, 4.65, 0.35, "Loss(true grasp) − loss(copied grasp) on DART views, by training steps (thousands)", size=12,
     color=MUTED)
caption(s, f"Positive = still prefers to copy. ~55% DART frames, lr 1e-5 (insert peg + sort shape); {last[0]} steps: "
        f"{last[1]:.2f}, down from {dart[0][1]:.2f}, while demo-frame yaw error grows from 1° to 6–12° (8k).")

# 19 ── summary
s = new(5, "Summary & final report", "What we learned",
        notes="To summarise. Part focus works where we aimed it: 4.7 times more tokens on the parts and half the insertion "
              "error, and it beats its matched baseline at lr 1e-4, though with a gentle fine-tune the gap is within "
              "noise. The real failure is a rotation in the hand: the grasp copies an approach yaw that is 10 degrees "
              "off, even though the policy's own tokens know the angle to 3 degrees. Reading that angle out lifts insert "
              "peg from 56 to 76 percent without any oracle. For the final report: build the readout into the policy, and "
              "fix sort shape's symmetric labels and release. Thank you!")
items = [("4.7× more tokens on the parts; insertion error −63%", "part-aware sampling + part zoom, same 819-token budget",
          BLUE),
         ("Beats its matched baseline at lr 1e-4", "+12 pts insert peg, +5 pooled (n.s.); gentle fine-tune: within noise",
          BLUE),
         ("Failures: the grasp copies a 10°-off approach yaw", "fixing it with the oracle: +24 pts on insert peg", AMBER),
         ("Own-token yaw readout: +20 pts, no oracle", "insert peg 56 → 76%; nothing privileged at test time", GREEN)]
for i, (t, d, c) in enumerate(items):
    y = 1.2 + i * 0.86
    circle(s, 0.5, y, 0.46, c, str(i + 1), size=15)
    text(s, 1.15, y - 0.02, 5.3, 0.3, t, size=15, bold=True)
    text(s, 1.15, y + 0.3, 5.3, 0.4, d, size=12, color=MUTED)
rect(s, 6.6, 1.2, 2.9, 2.75, LIGHT)
text(s, 6.8, 1.32, 2.55, 0.3, "FINAL REPORT", size=10, bold=True, color=BLUE, spacing=150)
text(s, 6.8, 1.68, 2.55, 2.5, ["Build the yaw readout into the policy (approach-yaw head)",
                               "Sort shape: symmetry-aware labels, grip-compensating release",
                               "Code, checkpoints, videos on GitHub"], size=12, para_after=8)
text(s, 0.5, 4.75, 9.0, 0.4, "Thank you! Questions?", size=20, bold=True, color=BLUE)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("wrote", OUT, "slides:", N[0])
