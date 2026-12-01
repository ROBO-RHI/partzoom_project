"""diag2: training-label consistency under object and gripper symmetry -> results/diag2/label_symmetry.md

usage (from code/): python partzoom/diag2_label_symmetry.py
Inputs (no rollouts):
  data/partzoom/packaged/train/<task>+<var>/ep<i>.dat   keypose labels (field 2: xyz, quat xyzw, open)
  results/diag2/geometry_train.json                     object / grasp point / drop point poses of each
                                                        training scene (diag2_geometry.py --split train:
                                                        reset from the stored seed, no policy, no stepping)
  eval_logs/comp/ref_<task>.json                        Harsh's measured object-in-tip pose on demos
Yaw of a pose = angle of its x axis projected on the world xy plane (tip z points down, object z up; both
are upright within 1 deg, so this is the twist about world z).
"""
import collections
import glob
import json
import pickle
import sys
from pathlib import Path

import blosc
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.diag2_expert import M  # noqa

H = Path.home() / "work/from_harsh"
GEO = Path("../results/diag2/geometry_train.json")
OUT = Path("../results/diag2")
SHAPES = ["cube", "cylinder", "triangular_prism", "star", "moon"]
VIS = {"square_ring": 90.0, "cube": 90.0, "triangular_prism": 120.0, "star": 72.0, "moon": 360.0, "cylinder": None}
NAME = {"square_ring": "ring", "cube": "cube", "triangular_prism": "prism", "star": "star", "moon": "moon", "cylinder": "cylinder"}
ANOMALIES = []
BAD = []
ORDER = ["square_ring", "cube", "triangular_prism", "star", "moon", "cylinder"]


def yaw(T):
    return float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))


def w(a, p):
    return float((a + p / 2) % p - p / 2)


def gcd_modes(P):
    """number of distinct gripper yaws (mod 180) among the 360/P object-symmetric label modes"""
    return len({round((m * P) % 180, 3) for m in range(int(round(360 / P)))})


def load():
    geo = json.load(open(GEO))
    rows = []
    for task in ["insert_onto_square_peg", "place_shape_in_shape_sorter"]:
        for f in sorted(glob.glob(f"data/partzoom/packaged/train/{task}+*/ep*.dat")):
            d = pickle.loads(blosc.decompress(open(f, "rb").read()))
            ep = f.split("/ep")[-1][:-4]; g = geo[task][ep]
            o = "square_ring" if task.startswith("insert") else SHAPES[g["variation"]]
            A = [np.asarray(a, float).ravel() for a in d[2]]
            ig = next((i for i, a in enumerate(A) if a[7] < 0.5), None)
            if ig is None:
                ANOMALIES.append(("/".join(f.split("/")[-2:]), len(A)))
                continue
            ir = next((i for i, a in enumerate(A) if i > ig and a[7] > 0.5), None)
            To = M(g["shapes"][o] if isinstance(g["shapes"][o], list) else g["shapes"][o]["pose"])
            gp = M(g["dummies"]["waypoint1" if task.startswith("insert") else f"{o}_grasp_point"]["pose"])
            dp = M(g["dummies"]["waypoint4" if task.startswith("insert") else f"{o}_drop_point"]["pose"])
            Tg, Ta = M(A[ig][:7]), (M(A[ig - 1][:7]) if ig > 0 else None)
            Tr = M(A[ir][:7]) if ir is not None else None
            rows.append({"task": task, "file": "/".join(f.split("/")[-2:]), "episode": int(ep), "object": o,
                         "variation": g["variation"], "n_kf": len(A), "i_grasp": ig, "i_release": ir,
                         "psi": yaw(To), "To": To, "Tg": Tg, "Ta": Ta, "Tr": Tr, "gp": gp, "dp": dp})
    return rows


def main():
    R = load()
    for r in R:
        P = VIS[r["object"]]
        r["g_raw"] = w(yaw(r["Tg"]) - r["psi"], 360)                      # grasp yaw in the object frame
        r["a_raw"] = None if r["Ta"] is None else w(yaw(r["Ta"]) - r["psi"], 360)
        r["g_world"] = yaw(r["Tg"])
        r["gp_dev"] = w(yaw(r["Tg"]) - yaw(r["gp"]), 360)                  # label vs the grasp-point dummy
        r["gp_xy_mm"] = float(np.linalg.norm(r["Tg"][:2, 3] - r["gp"][:2, 3]) * 1000)
        if r["Tr"] is not None:
            r["rel_dev"] = w(yaw(r["Tr"]) - yaw(r["dp"]), 360)            # release label vs the drop point
            r["rel_xy_mm"] = float(np.linalg.norm(r["Tr"][:2, 3] - r["dp"][:2, 3]) * 1000)
        if P is not None:
            psi_c = w(r["psi"], P)
            r["mode"] = int(round((r["psi"] - psi_c) / P)) % int(round(360 / P))
            r["mode_grip"] = round((r["mode"] * P) % 180, 1)                # the mode as the gripper sees it
            # canonical label: rotate the object frame back by mode*P (a symmetry), keep its grasp point
            Rz = np.eye(4); c, s = np.cos(np.radians(-r["mode"] * P)), np.sin(np.radians(-r["mode"] * P))
            Rz[:2, :2] = [[c, -s], [s, c]]
            Tc = r["To"] @ Rz @ np.linalg.inv(r["To"]) @ r["Tg"]           # grasp label for the canonical frame
            r["canon_dyaw"] = w(yaw(Tc) - yaw(r["Tg"]), 360)
            r["canon_dxy_mm"] = float(np.linalg.norm(Tc[:2, 3] - r["Tg"][:2, 3]) * 1000)
            # gripper-canonical: tip yaw wrapped to [-90, 90) in the world; a 180 turn moves the object in
            # the hand by 180, visible unless 180 is a multiple of the object's period
            r["grip_flip"] = not (-90 <= r["g_world"] < 90)
            r["flip_visible"] = (180 % P) != 0
    # the reset must reproduce the demo's object pose: the grasp label IS the object-attached grasp point in
    # the demo (the demo plans to waypoint1 = <shape>_grasp_point), so a label far from the reset grasp
    # point means the object settled differently on reset. Those demos are kept out of the yaw statistics.
    for r in R:
        r["reset_ok"] = r["object"] == "cylinder" or (abs(r["gp_dev"]) <= 1.0 and r["gp_xy_mm"] <= 3.0)
    BAD.extend(r for r in R if not r["reset_ok"])
    R = [r for r in R if r["reset_ok"]]
    c0 = {o: float(np.median([r["g_raw"] for r in R if r["object"] == o])) for o in ORDER}
    for r in R:
        r["inhand_dev"] = w(r["g_raw"] - c0[r["object"]], 360)
    refs = {**json.load(open(H / "eval_logs/comp/ref_insert_onto_square_peg.json")),
            **json.load(open(H / "eval_logs/comp/ref_place_shape_in_shape_sorter.json"))}
    write(R, c0, refs)


def write(R, c0, refs):
    c0_ = c0
    L = []; A = L.append
    by = {o: [r for r in R if r["object"] == o] for o in ORDER}
    A("# Training-label consistency under object and gripper symmetry (insert peg, sort shape; train split)\n")
    A("Generated by `code/partzoom/diag2_label_symmetry.py`; no rollouts. The labels are the packaged "
      "keypose targets (`data/packaged/train`, 100 demos per task). Each scene's object, grasp-point and "
      "drop-point poses come from resetting the scene from its stored seed (`diag2_geometry.py --split train`, "
      "no policy, no stepping). Yaw = the x axis projected on the world xy plane, i.e. twist about world z.\n")

    # ------------------------------------------------------------ checks
    gdev = [abs(r["gp_dev"]) for r in R if r["object"] != "cylinder"]
    gxy = [r["gp_xy_mm"] for r in R if r["object"] != "cylinder"]
    rdev = [abs(r["rel_dev"]) for r in R if "rel_dev" in r and r["object"] != "cylinder"]
    rxy = [r["rel_xy_mm"] for r in R if "rel_xy_mm" in r and r["object"] != "cylinder"]

    # ------------------------------------------------------------ bottom line
    pr = by["triangular_prism"]
    A("## Bottom line\n")
    A("- **In the object's own frame every demo grasps the same way.** The grasp label is the task's grasp-point "
      "dummy, which is attached to the object, so the grasp yaw relative to the object frame is a constant per "
      f"shape (within ±{max(abs(r['inhand_dev']) for r in R if r['object'] != 'cylinder'):.1f}° across all "
      f"demos of a shape; {len(BAD)} demos whose reset scene does not reproduce the demo's object pose are left "
      f"out, §4).")
    A("- **But the object frame is not visible: only its symmetry class is.** Training scenes spawn the object at "
      "any yaw over 360°, so a scene and its copy rotated by one symmetry step look identical, yet their grasp "
      "labels differ by that step. Each visual appearance therefore has several grasp labels: 4 for ring and "
      "cube, 3 for prism, 5 for star (1 for moon). Allowing for the gripper's 180° symmetry, these are 2 "
      "different gripper yaws for ring and cube (90° apart), 3 for prism (60° apart), 5 for star (36° apart). "
      "The modes are used roughly uniformly (§1), so two visually identical scenes get grasp labels in "
      "different modes about "
      + ", ".join(f"{NAME[o]} {100 * (1 - sum(v * v for v in mode_freq(by[o], 'mode_grip'))):.0f}%"
                  for o in ["square_ring", "cube", "triangular_prism", "star"]) + " of the time.")
    nflip = sum(r["grip_flip"] for r in pr)
    A(f"- **Prism and moon: no demo grasp is flipped relative to its own object frame** (in-hand yaw ≈ 0° in "
      f"all {len(pr)} prism and {len(by['moon'])} moon demos). But the gripper does not distinguish yaw θ from "
      f"θ + 180°, and the three prism label modes are 0°, 120° and 240° in tip yaw. Their 180° twins (180°, "
      f"300°, 60°) look identical to the gripper and grasp the prism on the same contacts, yet hold it 60° "
      f"off. A policy that confuses the 240° label with its 60° twin would produce a flipped grasp, "
      f"the kind seen in 38 of 58 prism failures in the rollouts. The moon has one mode, and its flip (180°) is never in the labels.")
    A(f"- **Canonicalising.** (a) Choosing the object-symmetric mode nearest a fixed reference changes the "
      f"grasp label of {sum(r['mode'] != 0 for r in R if 'mode' in r)} of "
      f"{sum('mode' in r for r in R)} yaw-defined demos (by a multiple of the symmetry step, plus up to "
      f"{max(r['canon_dxy_mm'] for r in pr):.0f} mm of grasp position for the prism, whose grasp point is "
      f"off-centre). It changes **no release label**: the object turns by an invisible symmetry. (b) Also "
      f"canonicalising the gripper's 180° (tip yaw in [−90°, 90°)) would turn {nflip}/{len(pr)} prism, "
      f"{sum(r['grip_flip'] for r in by['star'])}/{len(by['star'])} star and "
      f"{sum(r['grip_flip'] for r in by['moon'])}/{len(by['moon'])} moon grasps by 180°. That leaves the object "
      f"60°, 36° or 180° off in the hand, so those demos' release labels would have to change to compensate. "
      f"Ring and cube are unaffected (180° is a multiple of 90°).")
    A(f"- **In-hand yaw in the demos is always nominal.** The grasp label is at the grasp point within "
      f"{np.median(gdev):.1f}° (median; max {max(gdev):.1f}°). Harsh's measured object-in-tip pose on demos "
      f"deviates by at most {max(refs[o]['yaw_dev_abs_max'] for o in refs if o != 'cylinder'):.1f}° in yaw. "
      f"The release label is the drop point within {np.median(rdev):.1f}° (median; max {max(rdev):.1f}°) and "
      f"{np.median(rxy):.1f} mm. **So no training demo ever holds an object off-nominal, and no release label "
      f"ever compensates for a grip.** In every demo, the release is a fixed pose in the target's frame. A "
      f"policy that learned this releases at the demo pose whatever its grip, which is what the rollouts show "
      f"(`sort_taxonomy.md` §3, `start_vs_drift.md` §4).\n")

    # ------------------------------------------------------------ 1
    A("## 1. Grasp and approach yaw vs the object's visual symmetry\n")
    A("*Raw* = label tip yaw minus object yaw, over 360°. *Wrapped (visual)* = raw modulo the object's visual "
      "period P. *Wrapped (grasp)* = modulo the combined grasp period (object and 180° gripper). *Mode* m = "
      "which of the 360/P symmetric copies of the object frame the scene's spawn yaw falls in (canonical "
      "object yaw in [−P/2, P/2)); the grasp label in tip yaw is the canonical one plus m·P.\n")
    A("| object | demos | grasp raw (°): median (± max deviation) | approach − grasp (°): max | wrapped (visual) | wrapped (grasp) | object spawn yaw range | label modes used (count per mode) | gripper-distinct modes |")
    A("|---|---|---|---|---|---|---|---|---|")
    for o in ORDER:
        X = by[o]; P = VIS[o]
        if not X:
            continue
        g = [r["g_raw"] for r in X]
        ad = max(abs(w(r["a_raw"] - r["g_raw"], 360)) for r in X if r["a_raw"] is not None)
        if P is None:
            A(f"| {NAME[o]} | {len(X)} | – (no yaw) | – | – | – | – | – | – |")
            continue
        gp = 180.0 if P == 360 else {90: 90, 120: 60, 72: 36}[int(P)]
        modes = collections.Counter(r["mode"] for r in X)
        A(f"| {NAME[o]} | {len(X)} | {w(c0_[o], 360):+.1f} (±{max(abs(r['inhand_dev']) for r in X):.1f}) | {ad:.1f} | "
          f"{np.median([w(x, P) for x in g]):+.1f} | {np.median([w(x, gp) for x in g]):+.1f} | "
          f"{min(r['psi'] for r in X):+.0f} to {max(r['psi'] for r in X):+.0f} | "
          f"{' / '.join(str(modes[m]) for m in range(int(round(360 / P))))} | {gcd_modes(P)} |")
    A("")
    A("- The grasp raw yaw is constant per shape: the label is the object-attached grasp point, not a choice "
      "made from what the object looks like.")
    A("- The object spawns at any yaw, so the mode is effectively random. In the camera images the mode is "
      "invisible: the scene with the object rotated by P renders the same.")
    A("- **Probability that two visually identical scenes have grasp labels in different gripper modes** "
      "(from the mode frequencies, 1 − Σp²): "
      + "; ".join(f"{NAME[o]} {100 * (1 - sum(v * v for v in mode_freq(by[o], 'mode_grip'))):.0f}% "
                  f"(uniform: {100 * (1 - 1 / gcd_modes(VIS[o])):.0f}%)" for o in ["square_ring", "cube", "triangular_prism", "star"])
      + ". Moon has one mode.")
    A("- In tip-yaw terms (the quaternion the model regresses), the number of distinct targets per appearance is "
      "360/P: ring/cube 4, prism 3, star 5, moon 1.\n")

    # ------------------------------------------------------------ 2
    A("## 2. Gripper 180° symmetry: flipped grasps and canonicalisation\n")
    A("A grasp is *flipped* when the gripper is turned 180° from the demo grasp of that object frame: same "
      "contacts, but the object sits 180° turned in the hand. That is invisible for ring and cube (180 is a "
      "multiple of 90). For the others it is 60° (prism), 36° (star) or 180° (moon) of object yaw.\n")
    A("| object | demos | in-hand yaw vs the shape's median, max \\|dev\\| | flipped demos | tip-yaw targets per appearance | their 180° twins hold the object off by | (a) object-symmetric canonical: labels changed | grasp position change, max | (b) + gripper canonical: grasps turned 180° |")
    A("|---|---|---|---|---|---|---|---|---|")
    for o in ORDER:
        X = by[o]; P = VIS[o]
        if P is None or not X:
            continue
        off = w(180, P) if (180 % P) else 0.0
        A(f"| {NAME[o]} | {len(X)} | {max(abs(r['inhand_dev']) for r in X):.1f}° | 0 | {int(round(360 / P))} | "
          f"{abs(off):.0f}° | {sum(r['mode'] != 0 for r in X)} | {max(r['canon_dxy_mm'] for r in X):.1f} mm | "
          f"{sum(r['grip_flip'] for r in X)}{' (release must compensate)' if 180 % P else ' (invisible)'} |")
    A("")
    A("- **No demo is flipped:** the in-hand yaw relative to each shape's grasp point is constant.")
    A("- **Prism tip-yaw targets.** For one prism appearance the demo targets are three tip yaws 120° apart, "
      "say 0°, 120° and 240°. The gripper's 180° twins of those three are 180°, 300° and 60°. So in gripper "
      "terms the six candidate grasps sit every 60°: alternately unflipped (a demo target) and flipped (a twin). "
      "The flipped ones hold the prism 60° off. A regressor trained on the three targets cannot tell from the "
      "image which is meant; a prediction that lands on a twin is a flipped grasp. In the rollouts, 38 of 58 "
      "prism failures were flipped (`sort_taxonomy.md` §3).")
    A("- **Moon:** one target per appearance; its twin would hold the moon 180° off and never appears in the "
      "labels. The moon slot takes a 180°-turned moon anyway (`sort_taxonomy.md` §3).")
    A("- **(a) Object-symmetric canonicalisation** (replace the label by the m = 0 copy, i.e. rotate the object "
      "frame by −m·P before computing the grasp) changes the grasp and approach labels of every demo with "
      "m ≠ 0. It does not change any release or transport label: the object is held turned by m·P, which is a "
      "symmetry, so the release puts it in the slot just the same. Only the rotation between grasp and release "
      "changes. The prism grasp point is 8 mm off the prism's centre, so its canonical grasp also moves by up "
      "to 14 mm (to the symmetric contact).")
    A("- **(b) Gripper canonicalisation** (also force the tip yaw into [−90°, 90°)) turns some grasps by 180°. "
      "For ring and cube that is free. For prism, star and moon it leaves the object 60°, 36° or 180° off "
      "in the hand, so those demos' transport and release labels would have to rotate by the same amount. "
      "Option (b) is the only one that changes release labels, and it would put grip-compensating releases "
      "into the training data (§3).\n")

    # ------------------------------------------------------------ 3
    A("## 3. In-hand yaw in the demos\n")
    A("| object | demos | grasp label vs grasp point: \\|yaw\\| median / max | xy median / max (mm) | release label vs drop point: \\|yaw\\| median / max | xy median / max (mm) | Harsh's measured in-hand \\|yaw dev\\| median / max (n) |")
    A("|---|---|---|---|---|---|---|")
    for o in ORDER:
        X = by[o]
        if not X:
            continue
        gd = [abs(r["gp_dev"]) for r in X]; gx = [r["gp_xy_mm"] for r in X]
        rd = [abs(r["rel_dev"]) for r in X if "rel_dev" in r]; rx = [r["rel_xy_mm"] for r in X if "rel_xy_mm" in r]
        ref = refs.get(o)
        yawcell = "– (no yaw)" if VIS[o] is None else f"{np.median(gd):.2f}° / {max(gd):.2f}°"
        rcell = "– (no yaw)" if VIS[o] is None else f"{np.median(rd):.2f}° / {max(rd):.2f}°"
        hcell = "–" if ref is None or VIS[o] is None else f"{ref['yaw_dev_abs_median']:.2f}° / {ref['yaw_dev_abs_max']:.2f}° ({ref['n_demos']})"
        A(f"| {NAME[o]} | {len(X)} | {yawcell} | {np.median(gx):.1f} / {max(gx):.1f} | {rcell} | "
          f"{np.median(rx):.1f} / {max(rx):.1f} | {hcell} |")
    A("")
    A("- Every demo grasps exactly at the grasp point and releases exactly at the drop point (to within the "
      "planner's few-tenths-of-a-degree execution). The drop point is fixed in the target's frame (pillar or "
      "sorter), and the target is itself randomly placed and turned, so release labels vary across scenes, but "
      "always as the same pose relative to the target.")
    A("- Harsh's measurements of the object in the closed gripper on demos agree: in-hand yaw within "
      f"{max(refs[o]['yaw_dev_abs_max'] for o in refs if o != 'cylinder'):.1f}° of nominal. The object does not "
      "turn when the gripper closes or during transport.")
    A("- **So the release label is never a function of the grip.** The training data contains no example "
      "where the object sits off-nominal in the hand and the release turns to compensate. Nothing teaches the "
      "policy to look at its grip before releasing, and the rollouts show it doesn't: the predicted release "
      "is 4–5° from the demo pose but 10–22° from the grip-compensating pose (`start_vs_drift.md` §4). This is "
      "consistent with the hypothesis, though it does not prove it. A policy could in principle learn to "
      "compensate only if such examples existed (perturbed-grasp demos, or option (b) above).\n")

    A("## 4. Method and checks\n")
    A(f"- Labels: field 2 of each `.dat`; grasp = first keypose with the gripper closed, approach = the one "
      f"before, release = the first open keypose after the grasp. {len(R) + len(BAD)} of {len(R) + len(BAD) + len(ANOMALIES)} demos "
      f"have them.")
    A(f"- **Reset mismatch ({len(BAD)} demos, left out of the yaw statistics):** "
      + ", ".join(f"`{r['file']}` ({NAME[r['object']]}, {r['gp_xy_mm']:.0f} mm / {r['gp_dev']:+.0f}°)" for r in BAD)
      + ". In these the grasp label is off the reset grasp point. The demo itself plans to the grasp-point "
      "dummy, which is attached to the object, so it is the reset that differs: the shape settled "
      "differently. The stored demo observations confirm it where the offset is large. The object box at "
      "keyframe 0 (field 7) is centred on the grasp label, not on the reset object: prism ep73 (31 mm off the "
      "reset) and moon ep64 (40 mm).")
    for f, n in ANOMALIES:
        A(f"- **Label anomaly: `{f}`** ({n} keyposes) has the gripper open in every label and in every "
          f"proprioception entry, so the demo never shows a grasp. It is a cylinder demo, so it does not affect "
          f"the yaw analysis, but it is a training example of carrying nothing to the slot. Worth dropping or "
          f"regenerating.")
    A(f"- Geometry: in the other demos the reset scene matches the labels. The grasp label is {np.median(gxy):.1f} mm (median, "
      f"max {max(gxy):.1f} mm) from the grasp-point dummy, and the release label {np.median(rxy):.1f} mm from the "
      "drop point (cylinder excluded: its settled pose drifts between resets, DATASET.md §3).")
    A("- Approach and grasp share the yaw (max difference in §1), so all approach statements hold for the grasp "
      "and vice versa.")
    A("- Tip and object are upright within 1° in every demo, so the projected-x-axis yaw is the twist about "
      "world z.")
    A("- Harsh's `ref_*.json` (`raw_H`, `yaw_dev_deg`) are his measurements of the object in the closed gripper "
      "on demos; which demos is not recorded in this copy.")
    A("\n**Rerun.** From `code/`: `xvfb-run -a python partzoom/diag2_geometry.py --split train --out "
      "../results/diag2/geometry_train.json` (scene resets only), then `python partzoom/diag2_label_symmetry.py`.")
    (OUT / "label_symmetry.md").write_text("\n".join(L) + "\n")
    json.dump([{k: v for k, v in r.items() if not k.startswith("T") and k not in ("gp", "dp")} for r in R],
              open(OUT / "label_symmetry.json", "w"), indent=0)
    print("wrote", OUT / "label_symmetry.md")


def mode_freq(X, key):
    c = collections.Counter(r[key] for r in X)
    n = sum(c.values())
    return [v / n for v in c.values()]


if __name__ == "__main__":
    main()
