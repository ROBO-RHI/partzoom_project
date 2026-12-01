#!/bin/bash
# Rebuild the deck and export README figures: slide images (figs/deck/slides) and compact GIFs (figs/deck/gifs).
set -e
P=$HOME/harsh/partzoom_project; SK=$(ls -d $HOME/.claude/skills/synced/*/pptx | head -1)
cd ~/3d_diffuser_actor
~/deck_env/bin/python partzoom/viz/build_deck.py
T=$(mktemp -d); mkdir -p $P/figs/deck/slides $P/figs/deck/gifs
~/deck_env/bin/python $SK/scripts/office/soffice.py --headless --convert-to pdf $P/deck/PartZoom_findings.pptx --outdir $T >/dev/null 2>&1
pdftoppm -jpeg -jpegopt quality=88 -r 110 $T/PartZoom_findings.pdf $P/figs/deck/slides/slide
rm -rf $T
# compact GIFs for the README (the full-size ones stay in figs/visuals)
for f in $P/figs/visuals/mechanism/mechanism_*_fail_ok.mp4; do
  b=$(basename $f .mp4)
  ffmpeg -loglevel error -y -i $f -vf "fps=10,scale=1100:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" $P/figs/deck/gifs/$b.gif
done
ls -la $P/figs/deck/gifs $P/figs/deck/slides | awk '{print $5, $9}'
