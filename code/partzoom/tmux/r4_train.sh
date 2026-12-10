#!/bin/bash
# Round 4, window "r4train": coarse-to-fine zoom (no oracle), matched to baseline_lr1e5.
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
source <(sed -n '/^train() {/,/^}/p' ~/3d_diffuser_actor/partzoom/tmux/train_queue.sh)
echo "waiting for R4SYM_DONE (keeps the GPU free for the offline runs)"; until has R4SYM_DONE; do sleep 30; done
train c2f_lr1e5 --token_mode fps --use_regions 0 --c2f 1 --lr 1e-5 --new_param_lr 1e-4
mark R4TRAIN_DONE
exec bash
