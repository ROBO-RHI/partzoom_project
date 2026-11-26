# Vendored SAM2 (Hiera-B+) image encoder

`sam2_backbone.py` is the image-encoder module that `code/partzoom/probe_yaw.py` uses for the SAM2 linear probe.

## Source
- **Copied from:** `~/SAM2Act/sam2act/sam2_backbone.py` (a minimal SAM2Act re-implementation), on 2026-11-26.
- **Original sha256:** `9b1b524aac8b0b946d90035468db41996593626b06ea158b8ae06c67a7899761`.
- **Header of the original:** "Adapted from https://github.com/facebookresearch/sam2 (Apache-2.0) and https://github.com/sam2act/sam2act."
- **Credit line in the original repo's README:** "All credit for the method goes to the SAM2Act authors: Fang, Grotz, Pumacay, Wang, Fox, Krishna, Duan. Code is adapted from SAM2Act, RVT/RVT-2 (NVIDIA Source Code License), SAM2 (Apache-2.0) and PerAct."

## Licence
- **~/SAM2Act has no licence file.** On 2026-11-26, neither `raw.githubusercontent.com/sam2act/sam2act/main/LICENSE` nor the GitHub licence API for that repo returned one (404).
- **This file derives from SAM2.** `LICENSE` in this folder is therefore SAM2's Apache-2.0 licence, from `raw.githubusercontent.com/facebookresearch/sam2/main/LICENSE`, retrieved 2026-11-26.

## Modification (Apache-2.0 §4(b))
- **What changed:** inside `MultiScaleAttention.forward`, the call to `F.scaled_dot_product_attention(q, k, v)` (torch ≥ 2.0) is replaced by a local function, `_attention(q, k, v) = softmax(q kᵀ / √d) v`.
  - This matches the default behaviour of the torch function: no mask, no dropout, not causal.
  - The change lets the encoder run on this project's torch 1.13.
- **What did not change:** the rest of the file, apart from a provenance note added to the docstring.

## Weights
The weights are not stored in git; they live in `~/ishita_work/checkpoints/sam2/`:

| file | source | size | sha256 (prefix) |
|---|---|---|---|
| `sam2_hiera_base_plus.pt` | `facebook/sam2-hiera-base-plus` (Hugging Face) | 323,493,298 B | `d0bb7f23…` |
| `sam2act_rlbench_model_89.pth` | `hqfang/sam2act-models`, `sam2act_rlbench/model_89.pth` | 599,745,530 B | `9abefbac…` |
