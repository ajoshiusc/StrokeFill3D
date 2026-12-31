#!/usr/bin/env bash
# Whole-brain hierarchical RF (v2): build the mask bank, train all three stages
# from random initialization, then benchmark against the published release.
# Every step resumes or skips when its output already exists.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
SOURCE_BANK="${SOURCE_BANK:?set SOURCE_BANK to the packed 10-cohort bank (train/val/test)}"
V2_BANK="${V2_BANK:?set V2_BANK to the output directory of the whole-brain mask bank}"
RUN="${RUN:?set RUN to the training run directory}"
WORKERS="${WORKERS:-12}"
COARSE_STEPS="${COARSE_STEPS:-20000}"
STAGE2_STEPS="${STAGE2_STEPS:-20000}"
STAGE3_STEPS="${STAGE3_STEPS:-60000}"
EXTRA_MASKS=()   # e.g. EXTRA_MASK=tbi=/path/mask_MNI.nii.gz
if [[ -n "${EXTRA_MASK:-}" ]]; then EXTRA_MASKS=(--extra-mask "$EXTRA_MASK"); fi

"$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU is not available"; print(torch.cuda.get_device_name(0))'
mkdir -p "$RUN"

if [[ ! -f "$V2_BANK/bank.json" ]]; then
  "$PY" "$HERE/remask_bank.py" --source-bank "$SOURCE_BANK" --output "$V2_BANK" --workers "$WORKERS"
fi
"$PY" "$HERE/verify_bank.py" --bank-root "$V2_BANK"

resume() { [[ -f "$1/latest.pt" ]] && echo "--resume $1/latest.pt" || true; }
done_steps() {  # prints the step of latest.pt, or 0
  "$PY" -c "import sys,torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['step'])" "$1/latest.pt" 2>/dev/null || echo 0
}

if [[ "$(done_steps "$RUN/coarse")" -lt "$COARSE_STEPS" ]]; then
  "$PY" "$HERE/train_coarse.py" --bank-root "$V2_BANK" --run-dir "$RUN/coarse" \
    --steps "$COARSE_STEPS" --batch-size 2 --validate-every 500 --workers "$WORKERS" \
    $(resume "$RUN/coarse") 2>&1 | tee -a "$RUN/coarse.log"
fi
if [[ "$(done_steps "$RUN/stage2")" -lt "$STAGE2_STEPS" ]]; then
  "$PY" "$HERE/train_stage2.py" --bank-root "$V2_BANK" --run-dir "$RUN/stage2" \
    --coarse-checkpoint "$RUN/coarse/best.pt" \
    --steps "$STAGE2_STEPS" --validate-every 1000 --workers "$WORKERS" \
    $(resume "$RUN/stage2") 2>&1 | tee -a "$RUN/stage2.log"
fi
if [[ "$(done_steps "$RUN/stage3")" -lt "$STAGE3_STEPS" ]]; then
  "$PY" "$HERE/train_stage3.py" --bank-root "$V2_BANK" --run-dir "$RUN/stage3" \
    --coarse-checkpoint "$RUN/coarse/best.pt" --stage2-checkpoint "$RUN/stage2/best.pt" \
    --steps "$STAGE3_STEPS" --validate-every 2000 --workers "$WORKERS" \
    $(resume "$RUN/stage3") 2>&1 | tee -a "$RUN/stage3.log"
fi

mkdir -p "$RUN/bundle"/{coarse,stage2,stage3}
for stage in coarse stage2 stage3; do ln -sfn "$RUN/$stage/best.pt" "$RUN/bundle/$stage/best.pt"; done

"$PY" "$HERE/evaluate_regions.py" --bank-root "$V2_BANK" --split test --subjects "${EVAL_SUBJECTS:-30}" \
  --output "$RUN/benchmark" \
  --bundle published=hf --bundle v2="$RUN/bundle" \
  --variant default=contralateral_mode:whole \
  --variant component=contralateral_mode:component \
  --variant full=contralateral_mode:whole,stage3_endpoint_step:20,stage2_endpoint_step:19 \
  --variant component_full=contralateral_mode:component,stage3_endpoint_step:20,stage2_endpoint_step:19 \
  "${EXTRA_MASKS[@]}" 2>&1 | tee -a "$RUN/benchmark.log"
echo "Done. Bundle: $RUN/bundle   Benchmark: $RUN/benchmark/summary.md"
