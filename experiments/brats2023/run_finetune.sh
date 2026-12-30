#!/usr/bin/env bash
set -euo pipefail

PROJECT="$HOME/Projects/StrokeFill3D"
DATA_ROOT="/deneb_disk/data/brats/brats2023/training"
BANK="$DATA_ROOT/hierarchical_bank"
RUN="/deneb_disk/strokefill-runs/brats2023_hierarchical_rf_v1"
PRETRAINED="/deneb_disk/strokefill-runs/hierarchical_rf_v1"
SCRIPT_DIR="/deneb_disk/data/brats/brats2023/training_project"

cd "$PROJECT"
export STROKEFILL_DOMAINS=brats
export PYTHONUNBUFFERED=1

test -f "$BANK/train/manifest.json" || { echo "Training bank is not ready; run prepare_all.sh first." >&2; exit 2; }
test -f "$PRETRAINED/coarse/best.pt" || { echo "Missing coarse checkpoint: $PRETRAINED/coarse/best.pt" >&2; exit 2; }
test -f "$PRETRAINED/stage2/best.pt" || { echo "Missing stage2 checkpoint: $PRETRAINED/stage2/best.pt" >&2; exit 2; }
test -f "$PRETRAINED/stage3/best.pt" || { echo "Missing stage3 initialization: $PRETRAINED/stage3/best.pt" >&2; exit 2; }

python "$SCRIPT_DIR/verify_bank.py" --data-root "$DATA_ROOT" --bank-root "$BANK"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
/usr/lib/wsl/lib/nvidia-smi

mkdir -p "$RUN"
resume=()
if [[ -f "$RUN/latest.pt" ]]; then resume=(--resume "$RUN/latest.pt"); fi
python experiments/hierarchical_rf_v1/train_stage3.py \
  --steps 20000 --seed 20261219 --validate-every 500 --val-examples 16 \
  --bank-root "$BANK" --run-dir "$RUN" \
  --coarse-checkpoint "$PRETRAINED/coarse/best.pt" \
  --stage2-checkpoint "$PRETRAINED/stage2/best.pt" \
  --init-checkpoint "$PRETRAINED/stage3/best.pt" \
  "${resume[@]}"
python "$SCRIPT_DIR/evaluate_holdout.py" \
  --project-root "$PROJECT" --bank-root "$BANK" \
  --initial-checkpoint "$PRETRAINED/stage3/best.pt" \
  --fine-tuned-checkpoint "$RUN/best.pt" \
  --output "$RUN/final_holdout_comparison.json"
echo "BraTS stage3 fine-tuning finished; selected checkpoint: $RUN/best.pt"
