# Hierarchical 3D rectified-flow run

This run trains a 4 mm anatomy prior, a 2 mm RF refinement model, and a 1 mm RF refiner conditioned on generated 2 mm guides. The 1 mm stage starts from the existing 120k mixed-data checkpoint. All stages use the same four-domain training bank and apply the same mild bias-field and monotonic intensity augmentation before generating cascade guides.

## Data and split policy

The source CSVs contain 1,501 training subjects (1,157 primary stroke cohort, 159 external validation cohort, 78 external clinical cohort, and 107 external surgical cohort), 126 validation subjects, and 236 test subjects. Their subject IDs are disjoint. The earlier 56-subject bank was only for the pilot.

`prepare_bank.py` writes a separate bank under `$STROKEFILL_HIER_BANK`.

- Every subject in the training CSV is attempted; unusable subjects are recorded in `train/failures.json`.
- All validation subjects are prepared separately.
- Three fresh test subjects per domain are reserved under `final_holdout/`. Previously inspected synthetic test subjects are excluded. Training and validation scripts never read this directory.
- Training subjects can have two or three viable mask shapes; samplers draw only from each subject's available masks. Validation and final-holdout subjects require all three.

Expected storage is roughly 30 GB. The builder refuses to overwrite a nonempty bank unless `--overwrite` is supplied.

## Prepare the bank

On the training computer, set the data, run, and base-checkpoint locations for that machine. The run uses the same environment variables on any host:

```bash
cd /path/to/StrokeFill3D
source .venv/bin/activate
export STROKEFILL_DATA_ROOT=/path/to/private_data
export STROKEFILL_MIXED_DATA="$STROKEFILL_DATA_ROOT/mixed_rf_v2"
export STROKEFILL_HIER_BANK="$STROKEFILL_DATA_ROOT/hierarchical_rf_v1_bank"
export STROKEFILL_HIER_RUN=/path/to/training_runs/hierarchical_rf_v1
export STROKEFILL_BASE_CHECKPOINT=/path/to/checkpoints/rf96_base.pt
if [ ! -f "$STROKEFILL_HIER_BANK/bank.json" ]; then
  python experiments/hierarchical_rf_v1/prepare_bank.py --workers 8
else
  echo "Hierarchical training bank is already prepared."
fi
```

The bank build can be interrupted and restarted with `--overwrite`; successful `.npy` files are deterministic by subject path and can be regenerated. Check the accepted subject counts in `bank.json` and each split's `manifest.json` before training. For a fresh final holdout, an optional private newline-delimited exclusion file can be supplied with `STROKEFILL_PREVIOUS_TEST_SUBJECTS_FILE`; keep that file outside Git.

Before any GPU updates, `run_longrun.sh` runs `verify_bank.py`. It checks all manifests, file shapes, actual mask-slot labels, subject disjointness, the fresh holdout membership, and the source row counts. It stops before training if the bank is incomplete or malformed.

## Train

The run directory is isolated at `$STROKEFILL_HIER_RUN`. The script trains all three stages in order and resumes each from its latest checkpoint if restarted:

```bash
cd /path/to/StrokeFill3D
source .venv/bin/activate
nvidia-smi
bash experiments/hierarchical_rf_v1/run_longrun.sh
```

The default targets are 12,000 updates at 4 mm, 12,000 at 2 mm, and 20,000 at 1 mm. Validation runs every 300 or 500 updates, balanced across the four domains. Each stage writes `latest.pt` for exact resume and `best.pt` selected by its validation metric. Logs and `validation.json` stay with each stage.

The run is foregrounded so its output is visible. To keep it alive after disconnecting from SSH:

```bash
nohup bash experiments/hierarchical_rf_v1/run_longrun.sh > "$STROKEFILL_HIER_RUN/train.log" 2>&1 &
```

Restart the same command after interruption; it resumes from the latest checkpoint for the current stage. Do not change the bank, checkpoint, or run directory mid-run.

## Checkpoints and final holdout

The stage dependencies are:

```text
coarse/best.pt → stage2/best.pt → stage3/best.pt
```

Only `train/` and `val/` are used during fitting and checkpoint selection. `final_holdout/` is reserved for one final comparison after selecting the model. The current pilot panel has already been used repeatedly during development, so it should not be treated as a fresh final test.

## Environment

The scripts use the installed project environment: PyTorch, MONAI, NumPy, SciPy, and NiBabel. They do not require ANTs or another external registration program; data are already on the 1 mm MNI grid.

## Run a trained model on a T1 and mask

The project-level command loads these three best checkpoints as a single
hierarchical model. See the [user guide](../../docs/HIERARCHICAL_RF.md) for
installation, preprocessing, Hub downloads, QC, output space, and limits.

```bash
strokefill-inpaint --image /path/to/T1.nii.gz \
  --lesion-mask /path/to/lesion_mask.nii.gz --labels 1 \
  --model-dir "$STROKEFILL_HIER_RUN" \
  --output /path/to/inpainted_MNI_T1.nii.gz
```

The public bundle is downloaded automatically when available. Pass `--model-dir`
with the local three-stage checkpoint directory to work offline.
