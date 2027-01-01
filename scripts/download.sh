#!/bin/bash
# Download the Mip-NeRF 360, Tanks and Temples and Deep Blending scenes to data/.
#   bash scripts/download.sh [FOLDER]
# The archives take about 14 GB. They stay in FOLDER/archives and can be deleted afterwards.
set -euo pipefail
data=${1:-data}
mkdir -p "$data/archives"
cd "$data"

fetch() {
    [[ -f archives/$(basename "$1") ]] && return
    curl --fail --location --continue-at - --output "archives/$(basename "$1").part" "$1"
    mv "archives/$(basename "$1").part" "archives/$(basename "$1")"
}

mipnerf360=https://storage.googleapis.com/gresearch/refraw360
fetch $mipnerf360/360_v2.zip
fetch $mipnerf360/360_extra_scenes.zip
fetch https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip

for scene in bicycle garden stump; do
    unzip -qn archives/360_v2.zip "$scene/images_4/*" "$scene/sparse/0/*"
done
for scene in bonsai counter kitchen room; do
    unzip -qn archives/360_v2.zip "$scene/images_2/*" "$scene/sparse/0/*"
done
for scene in flowers treehill; do
    unzip -qn archives/360_extra_scenes.zip "$scene/images_4/*" "$scene/sparse/0/*"
done
for scene in tandt/train tandt/truck db/playroom db/drjohnson; do
    [[ -d $(basename $scene) ]] && continue
    unzip -qn archives/tandt_db.zip "$scene/images/*" "$scene/sparse/0/*"
    mv "$scene" .
done
rm -rf tandt db
