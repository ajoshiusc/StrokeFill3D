#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${STROKEFILL_DATA_ROOT:-$HERE/../../data}"
BANK="${STROKEFILL_HIER_BANK:-$DATA_ROOT/hierarchical_rf_v1_bank}"
RUN="${STROKEFILL_HIER_RUN:-$HERE/../../runs/hierarchical_rf_v1}"
BASE="${STROKEFILL_BASE_CHECKPOINT:-$DATA_ROOT/checkpoints/rf96_base.pt}"

test -f "$BASE" || { echo "Base 96-cube checkpoint not found: $BASE (set STROKEFILL_BASE_CHECKPOINT)" >&2; exit 2; }
test -f "$BASE" || { echo "Base 96-cube checkpoint not found: $BASE" >&2; exit 2; }
test -f "$BANK/bank.json" || { echo "Prepared bank not found: $BANK; run prepare_bank.py first" >&2; exit 2; }
python "$HERE/verify_bank.py" --bank-root "$BANK"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU is not available"; print(torch.cuda.get_device_name(0))'

mkdir -p "$RUN"
coarse_resume=()
if [[ -f "$RUN/coarse/latest.pt" ]]; then coarse_resume=(--resume "$RUN/coarse/latest.pt"); fi
python "$HERE/train_coarse.py" \
  --steps 12000 --validate-every 300 --checkpoint-every 300 --val-examples 32 \
  --bank-root "$BANK" --run-dir "$RUN/coarse" \
  "${coarse_resume[@]}"

stage2_resume=()
if [[ -f "$RUN/stage2/latest.pt" ]]; then stage2_resume=(--resume "$RUN/stage2/latest.pt"); fi
python "$HERE/train_stage2.py" \
  --steps 12000 --validate-every 500 --val-examples 32 \
  --bank-root "$BANK" --coarse-checkpoint "$RUN/coarse/best.pt" --run-dir "$RUN/stage2" \
  "${stage2_resume[@]}"

stage3_resume=()
if [[ -f "$RUN/stage3/latest.pt" ]]; then stage3_resume=(--resume "$RUN/stage3/latest.pt"); fi
python "$HERE/train_stage3.py" \
  --steps 20000 --validate-every 500 --val-examples 16 \
  --bank-root "$BANK" --coarse-checkpoint "$RUN/coarse/best.pt" \
  --stage2-checkpoint "$RUN/stage2/best.pt" --base-checkpoint "$BASE" --run-dir "$RUN/stage3" \
  "${stage3_resume[@]}"

if [[ ! -f "$RUN/final_holdout_evaluation.json" ]]; then
  python "$HERE/evaluate_holdout.py" --bank-root "$BANK" --run-dir "$RUN" --base-checkpoint "$BASE"
else
  echo "Final holdout was already evaluated; skipping it to keep it reserved."
fi

echo "Training finished. Best checkpoints are under $RUN/{coarse,stage2,stage3}/best.pt"
