"""Simulator renders for the presentation -> results/figs_presentation/.

Frames come from tmux/rc_render.sh (eval_rollouts.py --frames_dir, close-up look-at camera, every physics step) on
test scenes where the same-session control failed and Read & Compensate succeeded, re-run here with the same outcome:
  insert ep 0 : control (baseline_lr1e5) vs (b) approach probe + in-hand release compensation
  sort ep 13  : control vs (f) shape-aware probes (refit) + contact search; the object is the triangular prism
Frame choices (by eye from contact sheets): failure = the clearest frame of the failed state after the release.
  fig5_renders_insert.png, fig6_renders_sort.png   start | baseline failure | Read & Compensate success
  fig7_insert_before_after.gif                     side-by-side control | Read & Compensate, insert ep 0
usage (from code/): python partzoom/make_presentation_renders.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

F = Path("eval_logs/partzoom/renders_close/frames")
OUT = Path("../results/figs_presentation")
ACCENT, BASE, INK, INK2 = "#257de0", "#8c8c8c", "#1f1f1f", "#5c5c5c"
SCENES = {
    "insert": ("insert_onto_square_peg_ep0", 0, 189, 168, "Insert peg (test scene 0)",
               "ring dropped beside the peg", "ring slid down the peg"),
    "sort": ("place_shape_in_shape_sorter_ep13", 0, 284, 239, "Sort shape: triangular prism (test scene 13)",
             "prism jammed at an angle in the slot", "prism dropped into the slot"),
}


def frame(run, scene, i):
    return np.asarray(Image.open(F / run / scene / f"f{i:05d}.png").convert("RGB"))


def stills(name):
    scene, f0, ffail, fok, title, fail_txt, ok_txt = SCENES[name]
    panels = [(frame("control", scene, f0), "Start", "", INK2),
              (frame("control", scene, ffail), "Policy alone: fails", fail_txt, BASE),
              (frame("method", scene, fok), "Read & Compensate: succeeds", ok_txt, ACCENT)]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.3))
    for ax, (img, head, sub, col) in zip(axes, panels):
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(col); s.set_linewidth(5 if col != INK2 else 1.5)
        ax.set_title(head, fontsize=19, fontweight="bold", color=INK, loc="left", pad=26)
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=14.5, color=INK2, va="bottom")
    fig.suptitle(title, x=0.01, ha="left", fontsize=21, fontweight="bold", color=INK, y=1.04)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / f"fig{5 if name == 'insert' else 6}_renders_{name}.png", dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf")):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def gif(name="insert", w=420, step=3, fps=12, hold_s=2.0):
    scene = SCENES[name][0]
    seqs = []
    for run in ("control", "method"):
        n = len(list((F / run / scene).glob("f*.png")))
        seqs.append([Image.open(F / run / scene / f"f{i:05d}.png").convert("RGB").resize((w, w * 3 // 4), Image.LANCZOS)
                     for i in range(0, n, step)])
    L = max(map(len, seqs)) + int(hold_s * fps)
    h, bar, gap = w * 3 // 4, 54, 8
    f1, f2 = font(22), font(17)
    frames = []
    for t in range(L):
        canvas = Image.new("RGB", (2 * w + gap, h + bar), "white")
        d = ImageDraw.Draw(canvas)
        for j, (seq, head, col) in enumerate(zip(seqs, ("Policy alone", "Read & Compensate"), (BASE, ACCENT))):
            x = j * (w + gap)
            canvas.paste(seq[min(t, len(seq) - 1)], (x, bar))
            d.rectangle([x, bar - 8, x + w - 1, bar - 1], fill=col)
            d.text((x + 10, 8), head, fill=INK, font=f1)
            done = t >= len(seq) - 1
            if done:
                d.text((x + w - 10, 14), "failed" if j == 0 else "success", fill=INK2, font=f2, anchor="ra")
        frames.append(canvas)
    pal = frames[len(frames) // 2].quantize(colors=96, method=Image.MEDIANCUT)   # one shared palette
    frames = [f.quantize(palette=pal, dither=Image.NONE) for f in frames]
    out = OUT / "fig7_insert_before_after.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return out, len(frames)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stills("insert"); stills("sort")
    out, n = gif()
    print("saved", out, n, "frames", f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
