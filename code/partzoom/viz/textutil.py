"""Text and video helpers shared by the visual scripts.

text_fit() measures the text with a real TrueType font and shrinks it until it
fits its own box, so labels never run into each other.
"""
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

_FONTS = {}


def _font(size, bold=False):
    key = (size, bold)
    if key not in _FONTS:
        path = font_manager.findfont(font_manager.FontProperties(
            family="DejaVu Sans", weight="bold" if bold else "normal"))
        _FONTS[key] = ImageFont.truetype(path, size)
    return _FONTS[key]


def text_fit(img, txt, x0, x1, y, size=26, col=(20, 20, 20), bold=False, align="left",
             box=None, pad=6):
    """Draw txt inside the horizontal span [x0, x1] with its top at y.
    The font shrinks (down to 10 px) until the text fits. box: background RGB or None."""
    im = Image.fromarray(np.ascontiguousarray(img))
    dr = ImageDraw.Draw(im)
    s = size
    while True:
        f = _font(s, bold)
        l, t, r, b = dr.textbbox((0, 0), txt, font=f)
        if r - l <= (x1 - x0) - 2 * pad or s <= 10:
            break
        s -= 1
    w, h = r - l, b - t
    if align == "center":
        x = x0 + (x1 - x0 - w) // 2
    elif align == "right":
        x = x1 - pad - w
    else:
        x = x0 + pad
    if box is not None:
        dr.rectangle([x - pad, y, x + w + pad, y + h + 2 * pad], fill=tuple(box))
    dr.text((x - l, y + pad - t), txt, font=f, fill=tuple(col))
    return np.asarray(im).copy()


def write_mp4(frames, path, fps=20, crf=20):
    h, w = frames[0].shape[:2]
    h2, w2 = h // 2 * 2, w // 2 * 2
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{w2}x{h2}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                          "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "slow",
                          "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f[:h2, :w2]).tobytes())
    p.stdin.close()
    p.wait()


def write_gif(frames, path, width, ms_per_frame):
    ims = []
    for f in frames:
        s = width / f.shape[1]
        ims.append(Image.fromarray(f).resize((width, int(round(f.shape[0] * s))), Image.LANCZOS))
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms_per_frame, loop=0)
