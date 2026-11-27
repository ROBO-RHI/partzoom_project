"""Linear probe: is the grasped object's yaw linearly readable from frozen encoder features?

Stage `extract` (GPU): for every packaged train/val episode of insert peg and sort shape, at
  kf "kf0"  = the initial observation (gripper far away; no gripper leakage). This is the
              observation the policy predicts the approach (pre-grasp) pose from, where the
              closed-loop yaw error is made (diag_approach_yaw.md): the headline keyframe.
  kf "pre"  = the pre-grasp keyframe (gripper open, hovering above the object at the demo grasp
              yaw; the demo action closes the gripper; kf 1 in every episode): secondary, since
              the visible gripper can leak the answer.
pool features over tokens whose 3D point lies inside the grasped object's box (object region 0,
+1 cm pad as the model's region_pad) for:
  clip_coarse : 3DDA's coarse context tokens after vision-language attention (what the policy reads)
  clip_zoom   : 3DDA's zoom-crop tokens (encode_crops, 128-px crops of the object box)
  clip_zoom_ms: all FPN levels of the same crops (multi-scale control, before VL attention)
  sam2 / sam2act : SAM2 Hiera-B+ trunk, multi-scale outputs (strides 4/8/16/32) of the *same crop
                   windows* resampled at 256 px; plain SAM2 weights, and SAM2Act's RLBench-tuned
                   encoder (trunk + LoRA). The encoder is vendored in partzoom/third_party/sam2/
                   (SAM2Act's minimal SAM2 module, Apache-2.0, with explicit attention for torch 1.13).
Pooling: mean over in-box tokens, and mean per 8 angular sectors (world xy) around the box centre.
Controls: box extents (the AABB itself changes with yaw), geometry-only sector counts/heights.

Stage `probe` (CPU): ridge regression to [sin, cos](2 pi theta / P) on train, tested on val; plus
5-fold CV over train+val. theta = yaw of the demo grasp keypose (= the object's grasp frame,
rigid to the object) about the vertical, wrapped modulo the symmetry period P (grasp_metrics.py);
cylinder excluded.

usage (from code/):
  python partzoom/probe_yaw.py extract --out eval_logs/partzoom/diag/probe/features.npz
  python partzoom/probe_yaw.py probe --features eval_logs/partzoom/diag/probe/features.npz \
      --out ../results/diag_probe_yaw.md
"""
import argparse
import glob
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.grasp_metrics import period_deg, target_and_ref, twist_tilt_deg, wrap  # noqa

TASKS = ["insert_onto_square_peg", "place_shape_in_shape_sorter"]
SHORT = {"insert_onto_square_peg": "insert peg", "place_shape_in_shape_sorter": "sort shape"}
PAD = 0.01
NSEC = 8
CKPT = Path(__file__).resolve().parents[2] / "checkpoints" / "sam2"
REF_DOWN = None  # fixed top-down reference frame, set in main


# ----------------------------------------------------------------------------- SAM2
def load_sam2(which):
    from partzoom.third_party.sam2.sam2_backbone import SAM2Backbone
    if which == "sam2":
        m = SAM2Backbone(lora_r=0)
        sd = torch.load(CKPT / "sam2_hiera_base_plus.pt", map_location="cpu")["model"]
    else:
        m = SAM2Backbone(lora_r=16)
        sd = torch.load(CKPT / "sam2act_rlbench_model_89.pth", map_location="cpu")["model_state"]
        sd = {k[len("sam2."):]: v for k, v in sd.items() if k.startswith("sam2.")}
    own = m.state_dict()
    trunk = [k for k in own if k.startswith("image_encoder.trunk.")]
    keep = {k: v for k, v in sd.items() if k in own}
    miss = [k for k in trunk if k not in keep]
    assert not miss, f"{which}: missing trunk keys {miss[:5]}"
    m.load_state_dict(keep, strict=False)
    print(f"{which}: loaded {len(keep)} tensors, all {len(trunk)} trunk keys present")
    return m.cuda().eval()


IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------------------- pooling
def pool(feats, pos, box, centre):
    """feats (N, C), pos (N, 3) world, box (2, 3) padded. Mean in box, sector means, count."""
    inb = ((pos >= box[0]) & (pos <= box[1])).all(-1)
    n = int(inb.sum())
    C = feats.shape[1]
    if n == 0:  # fall back to the 8 tokens nearest the box centre
        inb = torch.zeros_like(inb)
        inb[torch.topk(-(pos - centre).norm(dim=-1), min(8, len(pos))).indices] = True
    f, p = feats[inb], pos[inb]
    ang = torch.atan2(p[:, 1] - centre[1], p[:, 0] - centre[0])
    sec = ((ang + math.pi) / (2 * math.pi) * NSEC).long().clamp(0, NSEC - 1)
    sm = torch.zeros(NSEC, C, device=feats.device)
    cnt = torch.zeros(NSEC, device=feats.device)
    sm.index_add_(0, sec, f)
    cnt.index_add_(0, sec, torch.ones_like(sec, dtype=torch.float))
    sm = sm / cnt.clamp(min=1)[:, None]
    hz = torch.zeros(NSEC, device=feats.device).index_add_(0, sec, p[:, 2] - centre[2]) / cnt.clamp(min=1)
    return f.mean(0), sm.flatten(), n, torch.cat([cnt / cnt.sum().clamp(min=1), hz])


def interp_pos(pcd_w, hw):
    """pcd_w (M, 3, H, W) world -> (M*h*w, 3) at feature resolution, bilinear like encode_images."""
    p = F.interpolate(pcd_w, hw, mode="bilinear")
    return p.permute(0, 2, 3, 1).reshape(-1, 3)


# ----------------------------------------------------------------------------- extract
@torch.no_grad()
def coarse_tokens(m, rgb, pcd_w, instr):
    """All CLIP coarse tokens after vision-language attention and their world positions:
    (N, C), (N, 3). Same tokens as coarse_feature, before pooling."""
    enc = m.encoder
    pcd_n = m.normalize_pos(pcd_w.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)
    instr_feats, _ = enc.encode_instruction(instr)
    fp, _ = enc.encode_images(rgb, pcd_n)
    cf = fp[0].permute(0, 1, 3, 4, 2).reshape(1, -1, fp[0].shape[2])
    cf = enc.vision_language_attention(cf, instr_feats)[0]
    return cf, interp_pos(pcd_w[0], fp[0].shape[-2:])


def radius_pool(feats, pos, centre, r):
    """Mean of the tokens within r (m) of centre (falls back to the 8 nearest); returns (mean, count)."""
    d = (pos - centre).norm(dim=-1)
    inb = d <= r
    n = int(inb.sum())
    if n == 0:
        inb = torch.zeros_like(inb)
        inb[torch.topk(-d, min(8, len(d))).indices] = True
    return feats[inb].mean(0), n


@torch.no_grad()
def coarse_feature(m, rgb, pcd_w, box, instr):
    """CLIP coarse tokens after vision-language attention (what the policy reads), mean-pooled over
    tokens inside the padded object box. rgb (1, ncam, 3, H, W) in [0, 1]; pcd_w world (1, ncam, 3, H, W);
    box (2, 3) padded; instr (1, L, 512). Used by `extract` and by eval_rollouts.py's probe-guided mode."""
    enc = m.encoder
    pcd_n = m.normalize_pos(pcd_w.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)
    instr_feats, _ = enc.encode_instruction(instr)
    fp, _ = enc.encode_images(rgb, pcd_n)
    cf = fp[0].permute(0, 1, 3, 4, 2).reshape(1, -1, fp[0].shape[2])
    cf = enc.vision_language_attention(cf, instr_feats)[0]
    cpos = interp_pos(pcd_w[0], fp[0].shape[-2:])
    return pool(cf, cpos, box, box.mean(0)), pcd_n, instr_feats, fp


def grasp_yaw(q_xyzw, P):
    from scipy.spatial.transform import Rotation
    tw = twist_tilt_deg(REF_DOWN, Rotation.from_quat(q_xyzw).as_matrix())[0]
    return wrap(tw, P)


@torch.no_grad()
def extract(a):
    from partzoom.eval_rollouts import build_model
    from utils.common_utils import get_gripper_loc_bounds
    import blosc
    torch.backends.cudnn.benchmark = False
    bounds = get_gripper_loc_bounds("tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
    instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
    clip_models = {}
    for name, ck in [("baseline_lr1e5", a.ckpt_baseline), ("both_lr1e5", a.ckpt_both)]:
        ns = argparse.Namespace(checkpoint=ck, token_mode="part", zoom=1, zoom_tokens=256, rel_cap=0.5,
                                crop_size=128, crop_margin=0.25)
        clip_models[name] = build_model(ns, bounds)
    sams = {w: load_sam2(w) for w in ("sam2", "sam2act")}
    out = {}
    meta = []
    for split in ("train", "val"):
        for task in TASKS:
            for f in sorted(glob.glob(f"data/partzoom/packaged/{split}/{task}+*/ep*.dat")):
                var = int(f.split("+")[-1].split("/")[0])
                obj = target_and_ref(task, var)[0]
                P = period_deg(obj)
                if P is None:
                    continue  # cylinder
                ep = pickle.loads(blosc.decompress(open(f, "rb").read()))
                grip = torch.stack([g[0] for g in ep[4]])
                gt = torch.stack([x[0] for x in ep[2]]).numpy()
                kg = np.where((grip[:, 7].numpy() > 0.5) & (gt[:, 7] < 0.5))[0]
                if len(kg) == 0:
                    continue
                kg = int(kg[0])
                theta = grasp_yaw(gt[kg, 3:7], P)
                st = torch.as_tensor(ep[1])
                for kname, k in (("pre", kg), ("kf0", 0)):
                    rgb = (st[k:k + 1, :, 0] / 2 + 0.5).cuda()   # (1, ncam, 3, H, W)
                    pcd_w = st[k:k + 1, :, 1].cuda()
                    box = torch.as_tensor(np.array(ep[7][k])[0]).float().cuda()
                    box = torch.stack([box[0] - PAD, box[1] + PAD])
                    centre = box.mean(0)
                    instr = list(instructions[task][var])[0][None].cuda()
                    rec = {}
                    for mname, m in clip_models.items():
                        enc = m.encoder
                        # coarse (what the policy reads)
                        (mu, sec, n, geo), pcd_n, instr_feats, fp = coarse_feature(m, rgb, pcd_w, box, instr)
                        rec[f"{mname}/clip_coarse/mean"], rec[f"{mname}/clip_coarse/sector"] = mu, sec
                        rec[f"{mname}/clip_coarse/n"] = torch.tensor(float(n))
                        rec["geo_coarse"] = geo
                        # crop windows of the object box (same as encode_crops)
                        reg_n = m.normalize_pos(box[None, None])  # (1, 1, 2, 3)
                        theta_c, valid, _ = m.crop_boxes(pcd_n, reg_n)
                        th = theta_c.reshape(-1, 2, 3)
                        crops = {}
                        for cs in (128, 256):
                            grid = F.affine_grid(th, (th.shape[0], 3, cs, cs), align_corners=False)
                            crops[cs] = (F.grid_sample(rgb[0], grid, mode="bilinear", align_corners=False),
                                         F.grid_sample(pcd_w[0], grid, mode="nearest", align_corners=False))
                        rc, pc = crops[128]
                        pc_n = m.normalize_pos(pc.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                        feats_pyr, _ = enc.encode_images(rc[None], pc_n[None])
                        zf = feats_pyr[0].permute(0, 1, 3, 4, 2).reshape(1, -1, feats_pyr[0].shape[2])
                        zf = zf + m.fine_level_embed
                        zf = enc.vision_language_attention(zf, instr_feats)[0]
                        zpos = interp_pos(pc, feats_pyr[0].shape[-2:])
                        mu, sec, n, _ = pool(zf, zpos, box, centre)
                        rec[f"{mname}/clip_zoom/mean"], rec[f"{mname}/clip_zoom/sector"] = mu, sec
                        rec[f"{mname}/clip_zoom/n"] = torch.tensor(float(n))
                        rec[f"{mname}/clip_zoom_all/mean"] = zf.mean(0)
                        # multi-scale control: every FPN output, before VL attention
                        x = enc.normalize(rc)
                        fpn = enc.feature_pyramid(enc.backbone(x))
                        ms = []
                        for lvl in sorted(fpn):
                            fl = fpn[lvl]
                            ms.append(pool(fl.permute(0, 2, 3, 1).reshape(-1, fl.shape[1]),
                                           interp_pos(pc, fl.shape[-2:]), box, centre)[0])
                        rec[f"{mname}/clip_zoom_ms/mean"] = torch.cat(ms)
                    # SAM2 on the same crop windows at 256 px
                    rc, pc = crops[256]
                    x = (rc - IMNET_MEAN.cuda()) / IMNET_STD.cuda()
                    for w, sm in sams.items():
                        levels = sm.image_encoder.trunk(x)  # strides 4, 8, 16, 32
                        mus, secs = [], []
                        for li, fl in enumerate(levels):
                            mu, sec, n, _ = pool(fl.permute(0, 2, 3, 1).reshape(-1, fl.shape[1]),
                                                 interp_pos(pc, fl.shape[-2:]), box, centre)
                            rec[f"{w}/s{li}/mean"] = mu
                            mus.append(mu)
                            secs.append(sec)
                        rec[f"{w}/ms/mean"] = torch.cat(mus)
                        rec[f"{w}/ms/sector"] = torch.cat(secs)
                    rec["box_extent"] = torch.cat([box[1] - box[0], centre])
                    for kk, v in rec.items():
                        out.setdefault(f"{kname}|{kk}", []).append(v.float().cpu().numpy())
                    if kname == "pre":
                        meta.append({"split": split, "task": task, "variation": var, "episode": int(Path(f).stem[2:]),
                                     "object": obj, "period": P, "theta": theta, "kf_pre": kg})
                print(split, task, Path(f).parent.name, Path(f).stem, f"theta={theta:+.1f}/P={P:.0f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **{k: np.stack(v) for k, v in out.items()})
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta))
    print("saved", a.out, len(meta), "episodes,", len(out), "feature arrays")


@torch.no_grad()
def pca_fig(a):
    """False-colour PCA (3 components) of CLIP zoom and SAM2 crop features on the first val insert-peg
    episode at kf 0, for the camera crop with the most object pixels."""
    import blosc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from partzoom.eval_rollouts import build_model
    from utils.common_utils import get_gripper_loc_bounds
    bounds = get_gripper_loc_bounds("tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
    ns = argparse.Namespace(checkpoint=a.ckpt_baseline, token_mode="part", zoom=1, zoom_tokens=256, rel_cap=0.5,
                            crop_size=128, crop_margin=0.25)
    m = build_model(ns, bounds)
    sams = {w: load_sam2(w) for w in ("sam2", "sam2act")}
    f = sorted(glob.glob("data/partzoom/packaged/val/insert_onto_square_peg+*/ep*.dat"), key=lambda x: int(Path(x).stem[2:]))[0]
    ep = pickle.loads(blosc.decompress(open(f, "rb").read()))
    st = torch.as_tensor(ep[1])
    rgb, pcd_w = (st[0:1, :, 0] / 2 + 0.5).cuda(), st[0:1, :, 1].cuda()
    box = torch.as_tensor(np.array(ep[7][0])[0]).float().cuda()
    box = torch.stack([box[0] - PAD, box[1] + PAD])
    pcd_n = m.normalize_pos(pcd_w.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)
    th = m.crop_boxes(pcd_n, m.normalize_pos(box[None, None]))[0].reshape(-1, 2, 3)
    crops = {}
    for cs in (128, 256):
        grid = F.affine_grid(th, (th.shape[0], 3, cs, cs), align_corners=False)
        crops[cs] = (F.grid_sample(rgb[0], grid, align_corners=False),
                     F.grid_sample(pcd_w[0], grid, mode="nearest", align_corners=False))
    inb = ((crops[256][1].permute(0, 2, 3, 1) >= box[0]) & (crops[256][1].permute(0, 2, 3, 1) <= box[1])).all(-1)
    c = int(inb.flatten(1).sum(1).argmax())
    rc, pc = crops[128]
    pc_n = m.normalize_pos(pc.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    fp, _ = m.encoder.encode_images(rc[None], pc_n[None])
    maps = {"CLIP zoom (policy level, 128 px)": fp[0][0, c]}
    x = (crops[256][0] - IMNET_MEAN.cuda()) / IMNET_STD.cuda()
    for w, sm in sams.items():
        lv = sm.image_encoder.trunk(x)
        maps[f"{'SAM2' if w == 'sam2' else 'SAM2Act'} stride 8 (256 px)"] = lv[1][c]
        maps[f"{'SAM2' if w == 'sam2' else 'SAM2Act'} stride 16 (256 px)"] = lv[2][c]

    def pca3(fm):
        C, H, W = fm.shape
        X = fm.reshape(C, -1).T.float()
        X = X - X.mean(0)
        U, S, V = torch.pca_lowrank(X, q=3)
        Y = X @ V[:, :3]
        Y = (Y - Y.min(0).values) / (Y.max(0).values - Y.min(0).values + 1e-8)
        return Y.reshape(H, W, 3).cpu().numpy()
    n = 1 + len(maps)
    fig, ax = plt.subplots(1, n, figsize=(3 * n, 3.3))
    ax[0].imshow(crops[256][0][c].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    ax[0].set_title(f"crop ({['left_shoulder','right_shoulder','wrist','front'][c]}), kf 0", fontsize=8)
    for i, (k, fm) in enumerate(maps.items(), 1):
        ax[i].imshow(pca3(fm), interpolation="nearest")
        ax[i].set_title(k, fontsize=8)
    for x_ in ax:
        x_.axis("off")
    fig.suptitle(f"PCA false colour (3 components) of crop features; val {Path(f).parent.name}/{Path(f).stem}", fontsize=9)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print("saved", a.out)


# ----------------------------------------------------------------------------- probe
def fit_predict(Xtr, ytr, Xte):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    r = RidgeCV(alphas=np.logspace(-2, 6, 17)).fit(sc.transform(Xtr), ytr)
    return r.predict(sc.transform(Xte)), float(r.alpha_)


def target(theta, P):
    a = 2 * np.pi * theta / P
    return np.stack([np.sin(a), np.cos(a)], 1)


def decode_err(pred, theta, P):
    th = np.arctan2(pred[:, 0], pred[:, 1]) * P / (2 * np.pi)
    return np.array([wrap(x, p) for x, p in zip(th - theta, P)])


def boot(x, stat, n=5000, seed=0):
    rs = np.random.RandomState(seed)
    s = [stat(x[rs.randint(0, len(x), len(x))]) for _ in range(n)]
    return np.percentile(s, [2.5, 97.5])


def probe(a):
    D = np.load(a.features)
    meta = json.loads(Path(a.features).with_suffix(".meta.json").read_text())
    split = np.array([m["split"] for m in meta])
    task = np.array([m["task"] for m in meta])
    theta = np.array([m["theta"] for m in meta])
    P = np.array([m["period"] for m in meta])
    obj = np.array([m["object"] for m in meta])
    sets = [  # (label, key, headline?)
        ("CLIP coarse (policy tokens), mean", "baseline_lr1e5/clip_coarse/mean", True),
        ("CLIP zoom, mean", "baseline_lr1e5/clip_zoom/mean", True),
        ("SAM2 zoom (Hiera multi-scale), mean", "sam2/ms/mean", True),
        ("CLIP coarse, sectors", "baseline_lr1e5/clip_coarse/sector", False),
        ("CLIP zoom, sectors", "baseline_lr1e5/clip_zoom/sector", False),
        ("SAM2 zoom, sectors", "sam2/ms/sector", False),
        ("CLIP zoom, all crop tokens", "baseline_lr1e5/clip_zoom_all/mean", False),
        ("CLIP zoom, all FPN levels (multi-scale control)", "baseline_lr1e5/clip_zoom_ms/mean", False),
        ("SAM2 stride 4", "sam2/s0/mean", False), ("SAM2 stride 8", "sam2/s1/mean", False),
        ("SAM2 stride 16", "sam2/s2/mean", False), ("SAM2 stride 32", "sam2/s3/mean", False),
        ("SAM2Act (RLBench LoRA) zoom, mean", "sam2act/ms/mean", False),
        ("SAM2Act (RLBench LoRA) zoom, sectors", "sam2act/ms/sector", False),
        ("both_lr1e5 CLIP coarse, mean", "both_lr1e5/clip_coarse/mean", False),
        ("both_lr1e5 CLIP zoom, mean", "both_lr1e5/clip_zoom/mean", False),
        ("control: box extents + centre", "box_extent", False),
        ("control: geometry only (sector point share + height)", "geo_coarse", False),
        ("control: CLIP zoom, shuffled train labels", "SHUFFLE:baseline_lr1e5/clip_zoom/mean", False),
    ]
    L = ["# Linear probe of object yaw from frozen encoders\n",
         "Generated by `code/partzoom/probe_yaw.py` from packaged train (fit) and val (test) demos. Target: "
         "yaw of the demo grasp (the object's grasp frame) about the vertical, modulo symmetry P (ring and cube "
         "90°, prism 60°, star 36°, moon 180°; cylinder excluded). Features pooled over tokens inside the "
         "grasped object's box (+1 cm). Ridge regression to sin/cos(2πθ/P), alpha by leave-one-out on train. "
         "Error = decoded angle − θ, wrapped mod P. Chance: normalised error 0.5 (mean |err| = P/4, 22.5° for the ring). "
         "*kf0* = initial observation (gripper far away): the observation the policy predicts the approach pose "
         "from, where the closed-loop yaw error is made, so it is the headline. *pre* = pre-grasp keyframe "
         "(gripper hovering above the object at the demo grasp yaw, so features near the object can see it and "
         "copy it): secondary. CIs: 95% bootstrap over val episodes. CV = 5-fold over train ∪ val. "
         "Headline encoders in bold: CLIP coarse = the policy's own tokens; CLIP zoom = 3DDA's encoder on "
         "128-px crops of the object box; SAM2 zoom = SAM2 Hiera-B+ multi-scale trunk features of the same crop "
         "windows at 256 px (vendored encoder, `partzoom/third_party/sam2/`).\n"]
    J = {}
    from sklearn.model_selection import KFold
    ref = {}
    rp = Path(a.approach_json)
    if rp.exists():
        aj = json.loads(rp.read_text())
        ref = {t: aj.get(f"offline/baseline_lr1e5/{t}") for t in TASKS}
    for kf in ("kf0", "pre"):
        if kf == "kf0":
            L += ["# A. Headline: keyframe 0 (initial observation; the approach prediction is made from it)\n"]
        else:
            L += ["# B. Secondary: pre-grasp keyframe (gripper hovering at the demo grasp yaw; can leak the answer)\n"]
        for t in TASKS:
            tr, te = (task == t) & (split == "train"), (task == t) & (split == "val")
            allm = task == t
            L += [f"## {SHORT[t]}, keyframe {kf} (train n = {tr.sum()}, val n = {te.sum()})\n"]
            if kf == "kf0" and ref.get(t):
                r_ = ref[t]
                L += [f"Policy reference (same val demos, `baseline_lr1e5`, 2 seeds): its approach keypose predicted from "
                      f"this observation is off by {r_['pre_vs_grasp']:.1f}° mean abs yaw vs the demo grasp "
                      f"(grasp step, from the hovering observation: {r_['grasp_step']:.1f}°; `diag_approach_yaw.md`).\n"]
            L += [
                  "| features | dim | val mean abs err (°) [95% CI] | val median abs err (°) [95% CI] | val aligned ≤P/8 | val normalised | CV mean abs err (°) [95% CI] (n) |",
                  "|---|---|---|---|---|---|---|"]
            errs = {}
            for label, key, head in sets:
                shuffle = key.startswith("SHUFFLE:")
                k = key.split(":")[-1]
                X = D[f"{kf}|{k}"]
                ytr = target(theta[tr], P[tr])
                if shuffle:
                    ytr = ytr[np.random.RandomState(0).permutation(len(ytr))]
                pr, alpha = fit_predict(X[tr], ytr, X[te])
                e = decode_err(pr, theta[te], P[te])
                ae = np.abs(e)
                errs[key] = ae
                lo, hi = boot(ae, np.mean)
                mlo, mhi = boot(ae, np.median)
                # 5-fold CV over train+val
                idx = np.where(allm)[0]
                cv = np.zeros(len(idx))
                for a_, b_ in KFold(5, shuffle=True, random_state=0).split(idx):
                    yy = target(theta[idx[a_]], P[idx[a_]])
                    if shuffle:
                        yy = yy[np.random.RandomState(1).permutation(len(yy))]
                    cv[b_] = np.abs(decode_err(fit_predict(X[idx[a_]], yy, X[idx[b_]])[0], theta[idx[b_]], P[idx[b_]]))
                clo, chi = boot(cv, np.mean)
                al = np.mean(ae <= P[te] / 8)
                nm = np.mean(ae / (P[te] / 2))
                J[f"{kf}/{t}/{key}"] = {"val_mean": float(ae.mean()), "val_mean_ci": [float(lo), float(hi)],
                                        "val_median": float(np.median(ae)), "val_median_ci": [float(mlo), float(mhi)],
                                        "aligned": float(al), "norm": float(nm), "cv_mean": float(cv.mean()),
                                        "cv_ci": [float(clo), float(chi)], "alpha": alpha, "dim": int(X.shape[1])}
                b = "**" if head else ""
                L.append(f"| {b}{label}{b} | {X.shape[1]} | {b}{ae.mean():.1f}{b} [{lo:.1f}, {hi:.1f}] | {np.median(ae):.1f} [{mlo:.1f}, {mhi:.1f}] | "
                         f"{100*al:.0f}% | {nm:.2f} | {cv.mean():.1f} [{clo:.1f}, {chi:.1f}] ({len(cv)}) |")
            # paired differences on the same val episodes
            L += ["", "Paired differences on the same val episodes (mean abs error, A − B; 95% bootstrap CI):\n"]
            for A_, B_ in [("sam2/ms/mean", "baseline_lr1e5/clip_zoom/mean"),
                           ("sam2/ms/mean", "baseline_lr1e5/clip_coarse/mean"),
                           ("baseline_lr1e5/clip_zoom/mean", "baseline_lr1e5/clip_coarse/mean"),
                           ("sam2/ms/mean", "baseline_lr1e5/clip_zoom_ms/mean"),
                           ("sam2/ms/sector", "baseline_lr1e5/clip_zoom/sector")]:
                d = errs[A_] - errs[B_]
                lo, hi = boot(d, np.mean)
                J[f"{kf}/{t}/diff/{A_}-{B_}"] = [float(d.mean()), float(lo), float(hi)]
                L.append(f"- `{A_}` − `{B_}`: {d.mean():+.1f}° [{lo:+.1f}, {hi:+.1f}]")
            if t == TASKS[1]:
                L += ["", "Per shape (val mean abs err, °; headline encoders):\n",
                      "| shape | n | P | CLIP coarse | CLIP zoom | SAM2 zoom |", "|---|---|---|---|---|---|"]
                for s in sorted(set(obj[te])):
                    msk = obj[te] == s
                    L.append(f"| {s} | {msk.sum()} | {P[te][msk][0]:.0f}° | "
                             + " | ".join(f"{errs[k][msk].mean():.1f}" for k in
                                          ("baseline_lr1e5/clip_coarse/mean", "baseline_lr1e5/clip_zoom/mean", "sam2/ms/mean")) + " |")
            L.append("")
    n_empty = {k: int((D[k] == 0).sum()) for k in D.files if k.endswith("/n")}
    L.append("In-box token counts of 0 (fallback to the 8 tokens nearest the box centre): "
             + ", ".join(f"{k}: {v}" for k, v in n_empty.items()) + ".")
    Path(a.out).write_text("\n".join(L) + "\n")
    Path(a.out).with_suffix(".json").write_text(json.dumps(J, indent=1))
    print("\n".join(L))


def export(a):
    """Fit the kf-0 CLIP-coarse probe on train only (per task) and save it for eval_rollouts.py
    --oracle_grasp_yaw 3 (probe-guided approach). Also reports its val error (must match the table)."""
    D = np.load(a.features)
    meta = json.loads(Path(a.features).with_suffix(".meta.json").read_text())
    split = np.array([m["split"] for m in meta]); task = np.array([m["task"] for m in meta])
    theta = np.array([m["theta"] for m in meta]); P = np.array([m["period"] for m in meta])
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    X = D["kf0|baseline_lr1e5/clip_coarse/mean"]
    out = {}
    for t in TASKS:
        tr, te = (task == t) & (split == "train"), (task == t) & (split == "val")
        sc = StandardScaler().fit(X[tr])
        r = RidgeCV(alphas=np.logspace(-2, 6, 17)).fit(sc.transform(X[tr]), target(theta[tr], P[tr]))
        e = np.abs(decode_err(r.predict(sc.transform(X[te])), theta[te], P[te]))
        print(f"{t}: train n={tr.sum()} alpha={r.alpha_:g} val mean abs err {e.mean():.2f} deg (n={te.sum()})")
        out.update({f"{t}/mean": sc.mean_, f"{t}/scale": sc.scale_, f"{t}/coef": r.coef_,
                    f"{t}/intercept": r.intercept_, f"{t}/alpha": np.array(r.alpha_),
                    f"{t}/val_mean_abs_err": np.array(e.mean())})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print("saved", a.out)


def probe_predict(params, task, feat, P):
    """theta (deg, wrapped mod P) from a pooled coarse feature (C,), with an exported probe."""
    x = (np.asarray(feat, np.float64) - params[f"{task}/mean"]) / params[f"{task}/scale"]
    y = params[f"{task}/coef"] @ x + params[f"{task}/intercept"]
    return wrap(float(np.degrees(np.arctan2(y[0], y[1]))) * P / 360.0, P)


def main():
    global REF_DOWN
    from scipy.spatial.transform import Rotation
    REF_DOWN = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["extract", "probe", "check", "pca", "export"])
    p.add_argument("--out")
    p.add_argument("--features")
    p.add_argument("--approach_json", default="../results/diag_approach_yaw.json",
                   help="approach_yaw.py output; gives the policy's own kf0 approach error as reference")
    p.add_argument("--ckpt_baseline", default=str(Path.home() / "3d_diffuser_actor/train_logs/partzoom/baseline_lr1e5/last.pth"))
    p.add_argument("--ckpt_both", default=str(Path.home() / "3d_diffuser_actor/train_logs/partzoom/both_lr1e5/last.pth"))
    a = p.parse_args()
    if a.stage == "check":
        from partzoom.third_party.sam2.sam2_backbone import _attention
        q, k, v = (torch.randn(2, 4, 64, 32, dtype=torch.float64) for _ in range(3))
        w = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(32)
        ref = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(w, -1), v)
        print("vendored attention vs einsum reference, max diff:", float((_attention(q, k, v) - ref).abs().max()))
        for w in ("sam2", "sam2act"):
            m = load_sam2(w)
            outs = m.image_encoder.trunk(torch.randn(2, 3, 256, 256).cuda())
            print(w, [tuple(o.shape) for o in outs])
        return
    if a.stage == "pca":
        return pca_fig(a)
    if a.stage == "export":
        return export(a)
    extract(a) if a.stage == "extract" else probe(a)


if __name__ == "__main__":
    main()
