#!/usr/bin/env bash
set -euo pipefail

PROJECT="$HOME/Projects/StrokeFill3D"
SCRIPT_DIR="/deneb_disk/data/brats/brats2023/training_project"
PREP_PID_FILE="$SCRIPT_DIR/preparation.pid"
PREP_LOG="$SCRIPT_DIR/preparation.log"
RUN="/deneb_disk/strokefill-runs/brats2023_hierarchical_rf_v1"

test -f "$PREP_PID_FILE" || { echo "Missing preparation PID file" >&2; exit 2; }
prep_pid="$(cat "$PREP_PID_FILE")"
echo "Watching preprocessing PID $prep_pid"
while kill -0 "$prep_pid" 2>/dev/null; do sleep 30; done

if ! grep -Fq "BraTS training bank is ready at" "$PREP_LOG"; then
  echo "Preparation did not finish with a ready-bank message; inspect $PREP_LOG" >&2
  exit 1
fi

mkdir -p "$RUN"
if pgrep -af "experiments/hierarchical_rf_v1/train_stage3.py.*$RUN" >/dev/null; then
  echo "BraTS stage3 training is already running"
  exit 0
fi
cd "$PROJECT"
source .venv/bin/activate
nohup bash "$SCRIPT_DIR/run_finetune.sh" > "$RUN/train.log" 2>&1 < /dev/null &
echo $! > "$RUN/train.pid"
echo "Started BraTS stage3 fine-tuning with PID $(cat "$RUN/train.pid")"
