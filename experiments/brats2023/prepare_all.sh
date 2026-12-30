#!/usr/bin/env bash
set -euo pipefail

PROJECT="$HOME/Projects/StrokeFill3D"
DATA_ROOT="/deneb_disk/data/brats/brats2023/training"
BANK="$DATA_ROOT/hierarchical_bank"
SCRIPT_DIR="/deneb_disk/data/brats/brats2023/training_project"

cd "$PROJECT"
export STROKEFILL_DOMAINS=brats

python "$SCRIPT_DIR/prepare_dataset.py" \
  --workers "${BRATS_PREP_WORKERS:-6}" \
  --threads "${BRATS_PREP_THREADS:-1}"

if [[ -e "$BANK" && ! -f "$BANK/bank.json" ]]; then
  echo "Incomplete bank exists at $BANK; inspect/remove it before retrying." >&2
  exit 2
fi
if [[ ! -f "$BANK/bank.json" ]]; then
  python experiments/hierarchical_rf_v1/prepare_bank.py \
    --data "$DATA_ROOT" --output "$BANK" --workers "${BRATS_BANK_WORKERS:-8}" \
    --holdout-per-domain 3
fi

python "$SCRIPT_DIR/verify_bank.py" --data-root "$DATA_ROOT" --bank-root "$BANK"
echo "BraTS training bank is ready at $BANK"
