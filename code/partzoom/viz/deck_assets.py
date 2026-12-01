"""Image assets for the summary deck and README (run in the 3dda env, after the mechanism videos exist).

Writes to ~/harsh/partzoom_project/figs/deck/:
  dart_wrist_{demo,minus,plus}.png / dart_front_*.png  what the policy sees at the pre-grasp: the demo frame and
                                                        two DART alternatives (rotated pre-grasp, same scene)
  task_{peg,sort,slide}.png                             one frame per task from the rollout videos
  jam_{fail,ok}.png, main_{fail,ok}.png                 last frame of a mechanism video: target close-up / main view
  poster_*.png                                          cover frames for the embedded videos
usage: python partzoom/viz/deck_assets.py
"""
import glob
import pickle
from pathlib import Path

import blosc
import cv2
import numpy as np

P = Path.home() / "harsh/partzoom_project"
OUT = P / "figs/deck"
V = P / "figs/visuals"
CAMS = ["left_shoulder", "right_shoulder", "wrist", "front"]


def frames(path):
    v = cv2.VideoCapture(str(path)); fr = []
    while True:
        ok, f = v.read()
        if not ok:
            return fr
        fr.append(f)


def save(name, img, scale=1.0):
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(OUT / name), img)


def dart():
    # the peg demo with the largest pair of offsets, for a visible difference
    best = None
    for f in glob.glob(str(Path.home() / "3d_diffuser_actor/data/partzoom/dart/insert_onto_square_peg+*/ep*.dat")):
        alts = pickle.loads(blosc.decompress(open(f, "rb").read()))["alts"]
        ds = sorted(a["delta"] for a in alts)
        if len(ds) == 2 and ds[0] < 0 < ds[1]:
            score = min(-ds[0], ds[1])
            if best is None or score > best[0]:
                best = (score, f, alts)
    _, f, alts = best
    var_ep = f.split("/")[-2], Path(f).name
    demo = pickle.loads(blosc.decompress(open(Path.home() / "3d_diffuser_actor/data/partzoom/packaged/train" / var_ep[0] / var_ep[1], "rb").read()))
    alts = sorted(alts, key=lambda a: a["delta"])
    views = {"demo": demo[1][1], "minus": alts[0]["state"], "plus": alts[1]["state"]}
    for k, st in views.items():
        for cam, i in (("wrist", 2), ("front", 3)):
            rgb = np.clip((st[i, 0].transpose(1, 2, 0) / 2 + 0.5) * 255, 0, 255).astype(np.uint8)
            save(f"dart_{cam}_{k}.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 2.0)
    (OUT / "dart_deltas.txt").write_text(f"{var_ep[0]}/{var_ep[1]} minus {alts[0]['delta']:.1f} plus {alts[1]['delta']:.1f}\n")
    print("dart:", var_ep, [round(a["delta"], 1) for a in alts])


def tasks():
    for key, pat in (("peg", "rollout_insert_onto_square_peg_ep11_*.mp4"), ("sort", "rollout_place_shape_in_shape_sorter_ep0_*.mp4"),
                     ("slide", "rollout_slide_block_to_color_target_ep0_*.mp4")):
        fr = frames(sorted(glob.glob(str(V / "videos" / pat)))[0])
        f = fr[int(len(fr) * 0.35)]
        save(f"task_{key}.png", f[118 + 46:118 + 480, 0:640])
        save(f"poster_rollout_{key}.png", fr[int(len(fr) * 0.35)])
    fr = frames(V / "videos/token_focus_insert_onto_square_peg.mp4")
    save("poster_token_focus.png", fr[len(fr) // 3])


def mechanism():
    for mp4 in sorted(glob.glob(str(V / "mechanism/mechanism_*fail_ok.mp4"))):
        stem = Path(mp4).stem.replace("mechanism_", "")
        fr = frames(mp4)
        last = fr[-1]
        H = 120; VW, IN, SEP = 640, 240, 12
        xr = VW + IN + SEP
        save(f"jam_fail_{stem}.png", last[H + IN + 22:H + 2 * IN, VW + 4:VW + IN], 2.0)
        save(f"jam_ok_{stem}.png", last[H + IN + 22:H + 2 * IN, xr + VW + 4:xr + VW + IN], 2.0)
        save(f"main_fail_{stem}.png", last[H + 48:H + 480 - 6, 6:VW - 6])
        save(f"main_ok_{stem}.png", last[H + 48:H + 480 - 6, xr + 6:xr + VW - 6])
        save(f"poster_mechanism_{stem}.png", fr[int(len(fr) * 0.55)])
        print("mechanism:", stem, len(fr), "frames")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    dart(); tasks(); mechanism()
