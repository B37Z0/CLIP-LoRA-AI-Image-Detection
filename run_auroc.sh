#!/usr/bin/env bash
# Run eval_auroc.py on every seed-42 checkpoint folder.
# Output in auroc_results/<folder>.log and <folder>.csv.
mkdir -p auroc_results/seed42

run() { # run <folder> [extra flags]
    local dir=$1; shift
    echo "=== $dir ==="
    python eval_auroc.py "$dir"/epoch_*.pt "$@" --csv "auroc_results/$dir.csv" \
        2>&1 | tee "auroc_results/$dir.log"
}

run seed42/checkpoints_frozen --no-lora
run seed42/checkpoints_lora
run seed42/checkpoints_lora_null
run seed42/checkpoints_lora_nojpeg --jpeg-quality none
run seed42/checkpoints_lora_null_gradprotect

echo "All done."