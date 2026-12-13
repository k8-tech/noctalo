#!/usr/bin/env bash
# Download the external datasets that do not fit in the project folder (limit about 10 GB).
# Run from the NOCTALO repo root on the Mac: bash fetch_on_mac.sh [small|large|all]
# small: AP-10K (2.8 GB), DLC_Horse (1.6 GB), HAF 2024 (0.2 GB), VOC2012 for Animal-Pose (2 GB)
# large: + APTv2 images (27.6 GB), SuperAnimal-Quadruped-80K (45.9 GB)
set -euo pipefail
MODE=${1:-small}
OUT=data/external; mkdir -p "$OUT"; cd "$OUT"

mkdir -p ap10k_yolo && curl -L -C - -o ap10k_yolo/ap10k-pose.zip \
  https://huggingface.co/datasets/LibreYOLO/ap10k-pose/resolve/main/ap10k-pose.zip
[ -d dlc_horse_gait ] || { git clone --depth 1 https://github.com/NarimanNiknejad/DLC_Horse dlc_horse_gait && rm -rf dlc_horse_gait/.git; }
mkdir -p haf2024 && curl -L -C - -o haf2024/Pain_and_NoPain.zip \
  "https://zenodo.org/api/records/14541977/files/Pain%20and%20NoPain.zip/content"
mkdir -p voc2012 && curl -L -C - -o voc2012/VOCtrainval_11-May-2012.tar \
  http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar

if [ "$MODE" = large ] || [ "$MODE" = all ]; then
  mkdir -p aptv2 && curl -L -C - -o aptv2/APTv2.zip \
    https://huggingface.co/datasets/DenisKochetov/APTv2/resolve/main/APTv2.zip
  mkdir -p superanimal_q80k && curl -L -C - -o superanimal_q80k/Quadruped80K_20240925.tar.gz \
    "https://zenodo.org/api/records/14016777/files/Quadruped80K_20240925.tar.gz/content"
fi

shasum -a 256 ap10k_yolo/ap10k-pose.zip haf2024/Pain_and_NoPain.zip
# expected: 8060c9a94ece83d35a4b62f528291ba7274f17080b5d1ebcb5ccc5bf55ac8a79  ap10k-pose.zip
#           80cc331f6a673da2cbe20f2a7769995a73560196566812e53adf9df498594bd8  Pain_and_NoPain.zip
