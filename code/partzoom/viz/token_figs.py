"""Static visuals of *where each method spends its 819-token budget*.

Outputs (PNG, 16:9-friendly, 200 dpi) into --out (default ~/harsh/partzoom_project/figs/visuals):
  tokens_<task>.png     one held-out keyframe, 3 cameras x [scene + oracle parts | upstream FPS |
                        part-aware sampling | part-aware + zoom | zoom crops]; dots = selected
                        tokens, heat = their density, cyan = oracle part regions, star = gripper
  token_focus_<task>.gif  the same per-camera heatmaps over every keyframe of one demo (FPS vs ours)
  token_distance.png    CDF of selected-token distance to the end effector over all val keyframes,
                        + fraction of budget within 5/10 cm of the end effector and inside parts
  token_distance.json   the numbers behind that plot

Selection only needs the encoder (no diffusion), so this runs in ~2-3 minutes on a T4.
usage: python partzoom/viz/token_figs.py [--episodes_per_task 20]
"""
import argparse
import glob
import json
import pickle
import sys
from pathlib import Path

import blosc
import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa
from matplotlib.patches import Patch  # noqa
from matplotlib.lines import Line2D  # noqa

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from partzoom.eval_rollouts import build_model  # noqa
from utils.common_utils import get_gripper_loc_bounds  # noqa

TASKS = {"insert_onto_square_peg": "insert peg",
         "place_shape_in_shape_sorter": "sort shape",
         "slide_block_to_color_target": "slide block"}
CAMS = ["left_shoulder", "right_shoulder", "wrist", "front"]
SHOW_CAMS = [3, 0, 2]          # front, left shoulder, wrist
T = REPO / "train_logs/partzoom"
METHODS = [  # name, label, ckpt, token_mode, zoom, colour
    ("fps", "upstream FPS\n(baseline_lr1e5)", T / "baseline_lr1e5/last.pth", "fps", 0, "#f2c14e"),
    ("part", "part-aware sampling\n(part)", T / "part/last.pth", "part", 0, "#f78154"),
    ("both", "part-aware + part zoom\n(both_lr1e5)", T / "both_lr1e5/last.pth", "part", 1, "#e5446d"),
]
FINE_COL = "#7df9ff"
REGION_COL = (0, 230, 255)
H = W = 256
TOK = 8   # coarse token stride (32x32 grid at 256 px)


# ---------------------------------------------------------------- model glue
def load(method, bounds):
    name, _, ck, tm, zm, _ = method
    m = build_model(argparse.Namespace(checkpoint=str(ck), token_mode=tm, zoom=zm,
                                       zoom_tokens=256, rel_cap=0.5, crop_size=128,
                                       crop_margin=0.25), bounds)
    m.keep_debug = True
    return m


@torch.no_grad()
def select(model, rgb, pcd, instr, grip, regions):
    """Run only the encoder + token selection exactly as compute_trajectory does."""
    r = regions.clone().float()
    r[:, :, 0] -= model.region_pad
    r[:, :, 1] += model.region_pad
    model._regions = model.normalize_pos(r)
    pcd_n = torch.permute(model.normalize_pos(torch.permute(pcd, [0, 1, 3, 4, 2])),
                          [0, 1, 4, 2, 3])
    g = grip.clone()
    g[..., :3] = model.normalize_pos(g[..., :3])
    g = model.convert_rot(g)
    model.encode_inputs(rgb, pcd_n, instr, g)
    d = {k: v for k, v in model.debug.items()}
    out = {"coarse_idx": d["idx_c"][0].cpu().numpy(),
           "coarse_pos": model.unnormalize_pos(
               torch.gather(d["context_pos"], 1, d["idx_c"][..., None].expand(-1, -1, 3)))[0].cpu().numpy(),
           "rel_all": d["rel"][0].cpu().numpy(),
           "all_pos": model.unnormalize_pos(d["context_pos"])[0].cpu().numpy()}
    if "idx_f" in d:
        out["fine_idx"] = d["idx_f"][0].cpu().numpy()
        out["fine_pos"] = model.unnormalize_pos(
            torch.gather(d["f_pos"], 1, d["idx_f"][..., None].expand(-1, -1, 3)))[0].cpu().numpy()
        out["fine_rel"] = torch.gather(d["f_rel"], 1, d["idx_f"])[0].cpu().numpy()
        out["theta"] = d["theta"][0].cpu().numpy()      # (R, ncam, 2, 3)
        out["valid"] = d["valid"][0].cpu().numpy()      # (R, ncam)
    out["coarse_rel"] = out["rel_all"][out["coarse_idx"]]
    return out


def coarse_pixels(idx):
    cam = idx // 1024
    y, x = np.divmod(idx % 1024, 32)
    return cam, x * TOK + TOK / 2, y * TOK + TOK / 2


def fine_pixels(idx, theta, ncam=4, side=16):
    n = idx // (side * side)
    r, cam = np.divmod(n, ncam)
    y, x = np.divmod(idx % (side * side), side)
    u = (x + 0.5) / side * 2 - 1
    v = (y + 0.5) / side * 2 - 1
    th = theta[r, cam]
    xn = th[:, 0, 0] * u + th[:, 0, 2]
    yn = th[:, 1, 1] * v + th[:, 1, 2]
    return cam, (xn + 1) / 2 * W, (yn + 1) / 2 * H


# ---------------------------------------------------------------- data
def load_episode(path):
    ep = pickle.loads(blosc.decompress(open(path, "rb").read()))
    st = torch.as_tensor(ep[1])                      # T, ncam, 2, 3, H, W
    rgb = (st[:, :, 0] / 2 + 0.5).clamp(0, 1)
    pcd = st[:, :, 1]
    grip = torch.stack([torch.as_tensor(g[0]) for g in ep[4]])   # T, 8
    hist = torch.stack([grip[[max(0, i - 2), max(0, i - 1), i]] for i in range(len(grip))])[..., :7]
    regions = torch.as_tensor(np.stack(ep[6])).float()           # T, 2, 2, 3
    return rgb, pcd, grip, hist, regions


def inputs_at(ep, t, instr):
    rgb, pcd, grip, hist, regions = ep
    return (rgb[t:t + 1].cuda(), pcd[t:t + 1].cuda(), instr, hist[t:t + 1].cuda(),
            regions[t:t + 1].cuda())


def region_mask(pcd_cam, regions_t, pad=0.01):
    """pcd_cam (3,H,W) world; regions (R,2,3) -> bool mask (H,W) of pixels inside any part box."""
    p = pcd_cam.permute(1, 2, 0).numpy()
    m = np.zeros(p.shape[:2], bool)
    for lo, hi in regions_t.numpy():
        m |= np.all((p >= lo - pad) & (p <= hi + pad), -1)
    return m


def gripper_pixel(pcd_cam, xyz):
    p = pcd_cam.permute(1, 2, 0).numpy()
    d = np.linalg.norm(p - xyz[None, None], axis=-1)
    y, x = np.unravel_index(np.argmin(d), d.shape)
    return x, y, d[y, x]


# ---------------------------------------------------------------- drawing
def heat(points_xy, sigma=10):
    hm = np.zeros((H, W), np.float32)
    for x, y in points_xy:
        xi, yi = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
        hm[yi, xi] += 1
    hm = cv2.GaussianBlur(hm, (0, 0), sigma)
    return hm


def overlay(img, hm, vmax):
    import matplotlib.cm as cm
    h = np.clip(hm / max(vmax, 1e-6), 0, 1)
    col = cm.inferno(h)[..., :3]
    a = (0.75 * h)[..., None]
    return img * (1 - a) + col * a


def draw_regions(img, mask):
    out = img.copy()
    tint = np.array(REGION_COL) / 255.0
    out[mask] = out[mask] * 0.55 + tint * 0.45
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c8 = (out * 255).astype(np.uint8).copy()
    cv2.drawContours(c8, cnts, -1, REGION_COL, 1)
    return c8 / 255.0


def method_points(sel, cam):
    cc, cx, cy = coarse_pixels(sel["coarse_idx"])
    pts = [(x, y) for c, x, y in zip(cc, cx, cy) if c == cam]
    fpts = []
    if "fine_idx" in sel:
        fc, fx, fy = fine_pixels(sel["fine_idx"], sel["theta"])
        fpts = [(x, y) for c, x, y in zip(fc, fx, fy) if c == cam]
    return pts, fpts


def pick_keyframe(ep):
    """Keyframe where the gripper is closest to the receiving part (the interaction)."""
    _, _, grip, _, regions = ep
    c = regions[:, 1].mean(1)          # receiving-part centre per keyframe
    d = (grip[:, :3] - c).norm(dim=-1)
    return int(torch.argmin(d[1:]) + 1) if len(d) > 1 else 0


def token_figure(task, path, models, instr, out_dir):
    ep = load_episode(path)
    t = pick_keyframe(ep)
    rgb, pcd, grip, _, regions = ep
    sels = [select(m, *inputs_at(ep, t, instr)) for m in models]
    ncol = 2 + len(METHODS)
    fig, axes = plt.subplots(len(SHOW_CAMS), ncol, figsize=(3.0 * ncol, 3.1 * len(SHOW_CAMS) + 0.9),
                             gridspec_kw=dict(wspace=0.03, hspace=0.06))
    fig.patch.set_facecolor("white")
    for ri, cam in enumerate(SHOW_CAMS):
        img = rgb[t, cam].permute(1, 2, 0).numpy()
        mask = region_mask(pcd[t, cam], regions[t])
        gx, gy, gd = gripper_pixel(pcd[t, cam], grip[t, :3].numpy())
        ax = axes[ri, 0]
        ax.imshow(draw_regions(img, mask))
        if gd < 0.05:
            ax.plot(gx, gy, marker="*", ms=13, mec="black", mfc="white")
        ax.set_ylabel(CAMS[cam].replace("_", " "), fontsize=11)
        hms = []
        for (name, label, *_ , col), sel in zip(METHODS, sels):
            pts, fpts = method_points(sel, cam)
            hms.append(heat(pts + fpts))
        vmax = max(h.max() for h in hms)
        for mi, ((name, label, *_ , col), sel) in enumerate(zip(METHODS, sels)):
            ax = axes[ri, 1 + mi]
            pts, fpts = method_points(sel, cam)
            ax.imshow(overlay(draw_regions(img, mask) * 0.85, hms[mi], vmax))
            if pts:
                p = np.array(pts)
                ax.scatter(p[:, 0], p[:, 1], s=4, c=col, linewidths=0, alpha=0.9)
            if fpts:
                p = np.array(fpts)
                ax.scatter(p[:, 0], p[:, 1], s=2.5, c=FINE_COL, linewidths=0, alpha=0.9)
            if ri == 0:
                frac = (sel["coarse_rel"].sum() + sel.get("fine_rel", np.zeros(0)).sum()) / 819
                ax.set_title(f"{label}\n{100*frac:.0f}% of 819 tokens on the parts", fontsize=10)
        # zoom crops for this camera (both model)
        ax = axes[ri, -1]
        sel = sels[-1]
        crops = []
        for r in range(2):
            th = sel["theta"][r, cam]
            grid = torch.nn.functional.affine_grid(torch.as_tensor(th)[None].float(),
                                                   (1, 3, 128, 128), align_corners=False)
            c = torch.nn.functional.grid_sample(rgb[t:t + 1, cam], grid, align_corners=False)[0]
            c = c.permute(1, 2, 0).numpy()
            if not sel["valid"][r, cam]:
                c = c * 0.35
            crops.append(np.pad(c, ((2, 2), (2, 2), (0, 0)), constant_values=1))
        ax.imshow(np.concatenate(crops, 0))
        if ri == 0:
            ax.set_title("zoom crops (128 px)\nmanipulated / receiving part", fontsize=10)
    axes[0, 0].set_title("scene + oracle part regions\n(☆ = gripper)", fontsize=10)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    handles = [Patch(color=np.array(REGION_COL) / 255, label="oracle part regions (privileged)"),
               Line2D([], [], ls="", marker="o", color=METHODS[0][-1], label="coarse token kept"),
               Line2D([], [], ls="", marker="o", color=FINE_COL, label="fine (zoom) token"),
               Patch(color="#f98e09", label="token density")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle(f"{TASKS[task]}: where the 819 self-attention tokens go (held-out demo, keyframe {t})",
                 fontsize=13, y=0.995)
    out = out_dir / f"tokens_{task}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out, ep, t


def focus_gif(task, ep, models, instr, out_dir):
    """Per keyframe: front + wrist token maps, upstream FPS (left) vs ours (right).
    Writes token_focus_<task>.gif (README) and .mp4 (slides)."""
    from textutil import text_fit, write_mp4, write_gif
    rgb, pcd, grip, _, regions = ep
    pair = [0, 2]   # fps, both
    S, gap = 2, 10
    nkf = rgb.shape[0]
    frames = []
    for t in range(nkf):
        sels = [select(models[i], *inputs_at(ep, t, instr)) for i in pair]
        rows = []
        for cam in [3, 2]:
            img = rgb[t, cam].permute(1, 2, 0).numpy()
            mask = region_mask(pcd[t, cam], regions[t])
            pts_all = [method_points(s_, cam) for s_ in sels]
            hms = [heat(p + f) for p, f in pts_all]
            vmax = max(h.max() for h in hms)
            tiles = []
            for (pts, fpts), hm, meth in zip(pts_all, hms, [METHODS[i] for i in pair]):
                tile = overlay(draw_regions(img, mask) * 0.85, hm, vmax)
                tile = cv2.resize((np.clip(tile, 0, 1) * 255).astype(np.uint8), None, fx=S, fy=S,
                                  interpolation=cv2.INTER_CUBIC)
                c = tuple(int(meth[-1][i:i + 2], 16) for i in (1, 3, 5))
                for x, y in pts:
                    cv2.circle(tile, (int(x * S), int(y * S)), 2, c, -1, cv2.LINE_AA)
                for x, y in fpts:
                    cv2.circle(tile, (int(x * S), int(y * S)), 2, (125, 249, 255), -1, cv2.LINE_AA)
                tiles.append(tile)
            rows.append(np.concatenate([tiles[0], np.full((H * S, gap, 3), 255, np.uint8), tiles[1]], 1))
        body = np.concatenate([rows[0], np.full((gap, rows[0].shape[1], 3), 255, np.uint8), rows[1]], 0)
        Wt = body.shape[1]
        half = (Wt - gap) // 2
        f_fps = sels[0]["coarse_rel"].sum() / 819
        f_our = (sels[1]["coarse_rel"].sum() + sels[1]["fine_rel"].sum()) / 819
        bar = np.full((96, Wt, 3), 255, np.uint8)
        bar = text_fit(bar, "Upstream FPS (baseline)", 0, half, 6, 30, bold=True, align="center")
        bar = text_fit(bar, "Ours (part-aware + zoom)", half + gap, Wt, 6, 30,
                       bold=True, align="center")
        bar = text_fit(bar, f"{100*f_fps:.0f}% of the 819 tokens on the parts", 0, half, 52, 22,
                       col=(105, 105, 105), align="center")
        bar = text_fit(bar, f"{100*f_our:.0f}% of the 819 tokens on the parts", half + gap, Wt, 52, 22,
                       col=(105, 105, 105), align="center")
        foot = np.full((44, Wt, 3), 255, np.uint8)
        foot = text_fit(foot, f"{TASKS[task]}  ·  keyframe {t + 1} of {nkf}  ·  top: front camera, "
                        "bottom: wrist camera  ·  cyan = oracle part regions", 0, Wt, 6, 20,
                        col=(90, 90, 90), align="center")
        frames.append(np.concatenate([bar, body, foot], 0))
    gif = out_dir / f"token_focus_{task}.gif"
    write_gif(frames, gif, width=780, ms_per_frame=1400)
    write_mp4([f for f in frames for _ in range(28)], out_dir / f"token_focus_{task}.mp4")
    return gif


def distance_study(models, instructions, n_eps, out_dir):
    """Distance of every selected token to the current end-effector position, over val keyframes."""
    names = [m[0] for m in METHODS] + ["all 4096 scene tokens"]
    dist = {n: [] for n in names}
    inpart = {n: [] for n in names}
    for task in TASKS:
        files = sorted(glob.glob(str(REPO / f"data/partzoom/packaged/val/{task}+*/ep*.dat")))[:n_eps]
        for f in files:
            var = int(f.split("+")[-1].split("/")[0])
            instr = instructions[task][var][0][None].cuda()
            ep = load_episode(f)
            rgb, pcd, grip, _, regions = ep
            for t in range(rgb.shape[0]):
                ee = grip[t, :3].numpy()
                for m, (name, *_) in zip(models, METHODS):
                    s = select(m, *inputs_at(ep, t, instr))
                    pos = s["coarse_pos"]
                    rel = s["coarse_rel"]
                    if "fine_pos" in s:
                        pos = np.concatenate([pos, s["fine_pos"]])
                        rel = np.concatenate([rel, s["fine_rel"]])
                    dist[name].append(np.linalg.norm(pos - ee, axis=-1))
                    inpart[name].append(rel.mean())
                dist[names[-1]].append(np.linalg.norm(s["all_pos"] - ee, axis=-1))
                inpart[names[-1]].append(float(s["rel_all"].mean()))
    stats = {}
    for n in names:
        d = np.concatenate(dist[n])
        stats[n] = {"median_cm": float(np.median(d) * 100),
                    "within_5cm": float((d < 0.05).mean()),
                    "within_10cm": float((d < 0.10).mean()),
                    "in_part_regions": float(np.mean(inpart[n])),
                    "n_keyframes": len(dist[n])}
    json.dump(stats, open(out_dir / "token_distance.json", "w"), indent=1)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    cols = {"fps": METHODS[0][-1], "part": METHODS[1][-1], "both": METHODS[2][-1],
            names[-1]: "#9a9a9a"}
    labels = {"fps": "upstream FPS", "part": "part-aware sampling",
              "both": "part-aware + part zoom", names[-1]: "all 4096 scene tokens"}
    xs = np.linspace(0, 0.6, 300)
    for n in names:
        d = np.sort(np.concatenate(dist[n]))
        a1.plot(xs * 100, np.searchsorted(d, xs) / len(d), color=cols[n], lw=2.4 if n != names[-1] else 1.6,
                ls="-" if n != names[-1] else "--", label=labels[n])
    a1.set_xlabel("distance from token to the end effector (cm)")
    a1.set_ylabel("fraction of selected tokens")
    a1.set_title("Selected tokens sit closer to the end effector")
    a1.grid(alpha=0.3); a1.legend(frameon=False, loc="lower right")
    a1.set_xlim(0, 60); a1.set_ylim(0, 1)
    order = ["fps", "part", "both"]
    w = 0.26
    groups = [("within 5 cm of EE", "within_5cm"), ("within 10 cm of EE", "within_10cm"),
              ("inside oracle parts", "in_part_regions")]
    for i, n in enumerate(order):
        vals = [100 * stats[n][k] for _, k in groups]
        b = a2.bar(np.arange(3) + (i - 1) * w, vals, w, color=cols[n], label=labels[n])
        a2.bar_label(b, fmt="%.0f%%", fontsize=8, padding=2)
    a2.set_xticks(np.arange(3)); a2.set_xticklabels([g for g, _ in groups])
    a2.set_ylabel("% of the 819-token budget")
    a2.set_title("Budget spent near the interaction")
    a2.legend(frameon=False, fontsize=9); a2.grid(axis="y", alpha=0.3)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    n_kf = stats["fps"]["n_keyframes"]
    fig.suptitle(f"Token budget vs. distance to the end effector ({n_kf} held-out keyframes, 3 tasks)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "token_distance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(Path.home() / "harsh/partzoom_project/figs/visuals"))
    p.add_argument("--episodes_per_task", type=int, default=20)
    p.add_argument("--demo_index", type=int, default=0, help="which val demo to draw per task")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    bounds = get_gripper_loc_bounds(str(REPO / "tasks/18_peract_tasks_location_bounds.json"),
                                    buffer=0.04, task=None)
    models = [load(m, bounds) for m in METHODS]
    instructions = pickle.load(open(REPO / "instructions/peract/instructions.pkl", "rb"))
    for task in TASKS:
        f = sorted(glob.glob(str(REPO / f"data/partzoom/packaged/val/{task}+*/ep*.dat")))[a.demo_index]
        var = int(f.split("+")[-1].split("/")[0])
        instr = instructions[task][var][0][None].cuda()
        png, ep, t = token_figure(task, f, models, instr, out)
        gif = focus_gif(task, ep, models, instr, out)
        print("wrote", png, gif, flush=True)
    stats = distance_study(models, instructions, a.episodes_per_task, out)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
