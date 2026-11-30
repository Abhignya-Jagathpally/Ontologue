#!/usr/bin/env bash
set -euo pipefail
REPO=$(realpath "${1:?GOAlpha source dir}")
MODEL=$(realpath "${2:?CAFA6_model extracted dir}")
OUT=${3:?new output dir}
[[ $(git -C "$REPO" rev-parse HEAD) == 5d4f035d5033522095bab9f1f7f0794a45b4d9b0 ]] || { echo 'Wrong source revision'; exit 1; }
git -C "$REPO" diff --quiet HEAD -- || { echo 'Modified GOAlpha source'; exit 1; }
[[ -f "$MODEL/test/test_sequences.fasta" ]] || { echo 'Missing published demo FASTA'; exit 1; }
[[ ! -e "$OUT" ]] || { echo 'Output already exists'; exit 1; }
mkdir -p "$OUT"; OUT=$(realpath "$OUT")
# Prepared sample files explicitly documented by the original repository.
for f in esm2 pdb_files species.txt interpro.out; do
  [[ -e "$MODEL/test_prepared/$f" ]] || { echo "Missing demo prepared input $f"; exit 1; }
done
docker build -t goalpha:5d4f035 "$REPO"
docker run --gpus all --rm -v "$REPO":/app/GOAlpha -v "$MODEL":/app/CAFA6_model -v "$MODEL/model/cache":/root/.cache/torch/hub/checkpoints -v "$OUT":/output -w /app/GOAlpha goalpha:5d4f035 --input_fasta /app/CAFA6_model/test/test_sequences.fasta --model_dir /app/CAFA6_model --output_dir /output --structure_dir /app/CAFA6_model/test_prepared/pdb_files --embedding_dir /app/CAFA6_model/test_prepared/esm2 --species_file /app/CAFA6_model/test_prepared/species.txt --interpro_out /app/CAFA6_model/test_prepared/interpro.out --save_component_results
[[ -s "$OUT/result.txt" ]] || { echo 'Missing native result'; exit 1; }
sha256sum "$OUT/result.txt" > "$OUT/result.sha256"
echo '[GOAlpha] native demo output; not a matched scientific comparison'
