#!/usr/bin/env bash
# NSD data loader, stages 1-6. Usage: bash run_pipeline.sh subj01 1   (subject, number of sessions)
set -euo pipefail
cd "$(dirname "$0")"
S=${1:-subj01}; N=${2:-1}; PY=${PY:-../.venv/bin/python}

$PY make_subjmri.py --subject $S --sessions $N                       # 1-3 betas, trial->image, ROI + split
$PY img2feat_sd.py --subject $S                                      # 4a  z, c per image
for f in init_latent c; do for u in each ave; do
  $PY make_subjstim.py --featname $f --use_stim $u --subject $S      # 4b  Y aligned to X rows
done; done
$PY ridge.py --target init_latent --roi early --subject $S           # 5   early -> z
$PY ridge.py --target c --roi ventral --subject $S                   # 5   ventral -> c
$PY make_sd_inputs.py --subject $S                                   # 6   SD sampler inputs
