#!/bin/bash
# Train and score every scene in the README, one after another.
#   bash scripts/run_all.sh NAME [OPTIONS]     results go to runs/NAME/SCENE
# Set SCENES to run some of them only, and DATA if the scenes are not in data/.
set -euo pipefail
name=${1:?Name this set of runs}
shift
scenes=${SCENES:-bicycle bonsai counter garden kitchen room stump flowers treehill playroom drjohnson train truck}
for scene in $scenes; do
    out=runs/$name/$scene
    [[ -f $out/results.json ]] && continue
    python -m contrags.train --data "${DATA:-data}/$scene" --out "$out" "$@"
done
python scripts/table.py "runs/$name"/*
