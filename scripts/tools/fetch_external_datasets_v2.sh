#!/usr/bin/env bash
# fetch_external_v2.sh: download the external horse datasets for NOCTALO-22 (D1/D2/D3) on the Mac.
# Run from the repo root:  bash fetch_external_v2.sh [small|large|all|list]   (default: small)
#   small : about 8 GB (AP-10K 2.8, VOC2012 2, Horse-30 0.8, DLC_Horse 1.6, annotations, small sets, git repos)
#   large : APTv2 images 27.6 GB, Mu2020 horse 4.4 GB, Showground horse 3.6 GB, MegaKPT animal_pose 4.7 GB,
#           SuperAnimal-Q80K ~46 GB, AwA2 ~13 GB, KABR ~60 GB (huggingface-cli)
#   all   : small + large
# Layout: data/external/<name>/ (same folder names as datasets/fetch_on_mac.sh and tonight's download).
# Existing complete files are skipped: sha256 match where known, otherwise a <file>.done marker or the expected size.
# Partial files are resumed (curl -L -C -). Archives are unpacked once (marker <file>.unpacked).
# Manual sources (Roboflow, Mendeley, Google Drive folders, Dataverse) are only listed at the end.
# Manifest with licences: research/d1/sources_v2.csv.
set -uo pipefail
MODE=${1:-small}
OUT=data/external
mkdir -p "$OUT"
SUMMARY=()
FAIL=0

sha_of() { shasum -a 256 "$1" 2>/dev/null | awk '{print $1}' || sha256sum "$1" | awk '{print $1}'; }
size_of() { stat -f %z "$1" 2>/dev/null || stat -c %s "$1"; }

# fetch <folder> <url> <file> <sha256|-> <size|-> [unpack: zip|tar|targz|txz|-]
fetch() {
  local dir="$OUT/$1" url="$2" file="$3" sha="$4" size="$5" unpack="${6:--}" f
  mkdir -p "$dir"; f="$dir/$file"
  if [ -f "$f" ]; then
    if [ "$sha" != "-" ] && [ "$(sha_of "$f")" = "$sha" ]; then SUMMARY+=("SKIP ok   $1/$file"); do_unpack "$dir" "$file" "$unpack"; return; fi
    if [ "$sha" = "-" ] && { [ -f "$f.done" ] || { [ "$size" != "-" ] && [ "$(size_of "$f")" = "$size" ]; }; }; then
      SUMMARY+=("SKIP done $1/$file"); do_unpack "$dir" "$file" "$unpack"; return; fi
  fi
  echo ">>> $1/$file  <- $url"
  if ! curl -L --fail --retry 3 -C - -o "$f" "$url"; then SUMMARY+=("FAIL dl   $1/$file"); FAIL=1; return; fi
  if [ "$sha" != "-" ]; then
    local got; got=$(sha_of "$f")
    if [ "$got" != "$sha" ]; then SUMMARY+=("FAIL sha  $1/$file ($got)"); FAIL=1; return; fi
    SUMMARY+=("OK  sha   $1/$file")
  else
    SUMMARY+=("OK  nosha $1/$file ($(sha_of "$f"))")
  fi
  touch "$f.done"
  do_unpack "$dir" "$file" "$unpack"
}

do_unpack() {
  local dir="$1" file="$2" how="$3"
  [ "$how" = "-" ] && return
  [ -f "$dir/$file.unpacked" ] && return
  # already unpacked by another session (dir holds more than archives and markers): do not unpack again
  if [ -n "$(ls -A "$dir" | grep -v -E '\.(zip|tar|gz|xz|done|unpacked|part[0-9]+)$' | head -1)" ]; then
    touch "$dir/$file.unpacked"; SUMMARY+=("SKIP unp  ${dir#$OUT/}/$file (dir not empty)"); return; fi
  case "$how" in
    zip) (cd "$dir" && unzip -q -n "$file") ;;
    tar) (cd "$dir" && tar xf "$file") ;;
    targz) (cd "$dir" && tar xzf "$file") ;;
    txz) (cd "$dir" && tar xJf "$file") ;;
  esac && touch "$dir/$file.unpacked" && SUMMARY+=("UNPACK    ${dir#$OUT/}/$file")
}

clone() {  # clone <folder> <repo>
  local dir="$OUT/$1"
  if [ -d "$dir/.git" ] || [ -f "$dir/.cloned" ]; then SUMMARY+=("SKIP git  $1"); return; fi
  if [ -d "$dir" ] && [ -n "$(ls -A "$dir" 2>/dev/null)" ]; then SUMMARY+=("SKIP dir  $1 (not empty)"); return; fi
  if git clone --depth 1 "$2" "$dir"; then
    (cd "$dir" && git rev-parse HEAD > .cloned_commit); rm -rf "$dir/.git"; touch "$dir/.cloned"; SUMMARY+=("OK  git   $1")
  else SUMMARY+=("FAIL git  $1"); FAIL=1; fi
}

HF=https://huggingface.co
small() {
  fetch ap10k_yolo "$HF/datasets/LibreYOLO/ap10k-pose/resolve/main/ap10k-pose.zip" ap10k-pose.zip \
    8060c9a94ece83d35a4b62f528291ba7274f17080b5d1ebcb5ccc5bf55ac8a79 2775699155 zip
  fetch horse30 "$HF/datasets/mwmathis/Horse-30/resolve/main/horse10.tar.xz" horse10.tar.xz \
    562c172a608a8459def729e760a40bdd744c2b40e96bfe8b484ac7f4136be068 806263192 txz
  fetch aptv2 "$HF/datasets/DenisKochetov/APTv2/resolve/main/APTv2_annotations.zip" APTv2_annotations.zip \
    504bb3b826413f5b4dd0679e6e7e3da4d618715fbcc9b9f466c39cd47b1d7996 133626141 zip
  fetch animal_pose https://download.openmmlab.com/mmpose/datasets/animalpose_annotations.tar animalpose_annotations.tar - - tar
  fetch voc2012 http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar VOCtrainval_11-May-2012.tar - - tar
  fetch haf2024 "https://zenodo.org/api/records/14541977/files/Pain%20and%20NoPain.zip/content" Pain_and_NoPain.zip \
    80cc331f6a673da2cbe20f2a7769995a73560196566812e53adf9df498594bd8 - zip
  fetch mu2020_synthetic_horse "$HF/datasets/JitengMu/CVPR2020_Learning_from_Synthetic_Animals_release/resolve/main/seleted_imgs.zip" \
    seleted_imgs.zip 92dc070ffcba355533dfcd5dcdf1e3b162dbe0ef49ad40b60d2de3a9b0d7404b 75506916 -
  for f in README.md LICENSES.md SHA256SUMS sources.json; do
    fetch showground_horse_meta "$HF/rhodriguerrier/CEFFYL/resolve/main/showground_benchmark/$f" "$f" - - -
  done
  fetch hoofed_animals https://web.engr.oregonstate.edu/~sinisa/data/HoofedAnimals.zip HoofedAnimals.zip - - zip
  fetch horse_donkey_irt "https://zenodo.org/records/4085075/files/hdthermal_dataset.zip?download=1" hdthermal_dataset.zip - - zip
  fetch mammalps https://zenodo.org/records/15040901/files/mammalps_dense_annotations.zip mammalps_dense_annotations.zip - - zip
  clone dlc_horse_gait https://github.com/NarimanNiknejad/DLC_Horse
  clone awa_pose https://github.com/prinik/AwA-Pose
}

large() {
  fetch mu2020_synthetic_horse "$HF/datasets/JitengMu/CVPR2020_Learning_from_Synthetic_Animals_release/resolve/main/synthetic_animal/horse_combineds5r5_texture.zip" \
    horse_combineds5r5_texture.zip f60e0454c2e771a0e387263cd526f576a683f00c0bf6fb52564f58c2895e80a1 4398507373 -
  fetch showground_horse "$HF/rhodriguerrier/CEFFYL/resolve/main/showground_benchmark/horse.tar" horse.tar \
    bb11f1172f8f6ec2f5d1270d0c40e39d88a17bed58338f91053e25e0370cfd11 3586826240 tar
  fetch megakpt "$HF/datasets/changshenglu/MegaKPT/resolve/main/animal_pose.zip" animal_pose.zip \
    14c135b2d1c9efbf7bc078b0dcd09786989cc1c9c33a742ef7f2fd68e5b06c41 4698307943 -
  fetch aptv2 "$HF/datasets/DenisKochetov/APTv2/resolve/main/APTv2.zip" APTv2.zip \
    7303c86d5365c1b314b2f55585668b72c7cbc7603f4767b41a87a11718224df6 27586595010 -
  fetch superanimal_q80k "https://zenodo.org/api/records/14016777/files/Quadruped80K_20240925.tar.gz/content" \
    Quadruped80K_20240925.tar.gz - - -
  # AwA2 images (~13 GB; file name not verified from the container): open https://cvml.ist.ac.at/AwA2/ if this fails
  fetch awa_pose https://cvml.ist.ac.at/AwA2/AwA2-data.zip AwA2-data.zip - - -
  if command -v huggingface-cli >/dev/null; then
    [ -f "$OUT/kabr/.done" ] && SUMMARY+=("SKIP done kabr") || \
      { huggingface-cli download imageomics/KABR --repo-type dataset --local-dir "$OUT/kabr" && touch "$OUT/kabr/.done" && SUMMARY+=("OK  hf    kabr"); }
  else SUMMARY+=("TODO      kabr: pip install huggingface_hub; huggingface-cli download imageomics/KABR --repo-type dataset"); fi
}

manual() {
  cat <<'EOF'
Manual (browser / account), put into data/external/<folder>/:
  roboflow_dai_behaivor_hor      https://universe.roboflow.com/dai-agrwq/behaivor_hor            (CC BY 4.0, 345 imgs, foraging/recumbent/standing)
  roboflow_bataai_horsekeypoint  https://universe.roboflow.com/bataai/horsekeypoint-f9dwq        (CC BY 4.0, keypoints, schema not stated)
  roboflow_watchorse_2           https://universe.roboflow.com/dlabequicare/watchorse_2          (CC BY 4.0)
  roboflow_* (BMG equine-posture, DAI duple, horsescreening, tods horse-pose): see research/08 section 4 -> Download Dataset -> YOLOv8
  horse30_audit                  https://data.mendeley.com/datasets/3sdbkt7wcp/1                 (CC BY 4.0, 0.7 MB)
  fm_treadmill                   https://data.mendeley.com/datasets/bwfkyvy593                   (CC BY 4.0, treadmill gait clips)
  varenposer                     https://drive.google.com/drive/folders/1P6ZKnnl2FXhkeCkMQUyRE3MdF2DuBxFA (videov4_tar_with_intrinsics.tar)
  animal_pose keypoints.json + self-collected images: project folder datasets/animal_pose/ (Google Drive folder 1xxm6ZjfsDSmv6C9JvbgiGrmHktrUjV5x)
  pferd                          already in the project folder (Dataverse doi:10.7910/DVN/2EXONE, no redistribution)
EOF
}

case "$MODE" in
  small) small ;;
  large) large ;;
  all) small; large ;;
  list) manual; exit 0 ;;
  *) echo "usage: $0 [small|large|all|list]"; exit 2 ;;
esac

echo; echo "===== summary ($MODE) ====="
printf '%s\n' "${SUMMARY[@]}"
echo; du -sh "$OUT"/* 2>/dev/null | sort -h | tail -30
echo; manual
exit $FAIL
