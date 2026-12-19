# Hierarchical 3D rectified-flow training

This directory supports the default three-stage 4 mm → 2 mm → 1 mm run and direct fine-tuning of the 1 mm stage. MRI, masks, manifests, and checkpoints remain outside Git.

## Training data and masks

The bank builder reads `train.csv`, `val.csv`, and `test.csv` from a source directory. Each row identifies a subject, a domain label, a T1 target, a brain mask, and an exclusion mask. T1 images and masks must use the model's 1 mm MNI grid. Known lesion voxels and a surrounding margin are excluded from normal-tissue targets. The bank builder creates irregular synthetic masks only in eligible brain tissue and stores a separate subject-disjoint final holdout.

`prepare_bank.py` uses the configured domains from the source CSVs. For direct stage3 fine-tuning, the sampler balances across the configured domain values. The default set is used when `STROKEFILL_DOMAINS` is unset. To select a subset for stage3 fine-tuning, set `STROKEFILL_DOMAINS` to a comma-separated list of values that exactly match the CSV. Review source splits, bank manifests, and any preparation failures before training.

## Prepare a bank

Set the paths for the training computer. The source directory contains the three split CSV files.

```bash
cd /path/to/StrokeFill3D
source .venv/bin/activate
export STROKEFILL_DATA_ROOT=/path/to/private_data
export STROKEFILL_MIXED_DATA=/path/to/source_csv_directory
export STROKEFILL_HIER_BANK="$STROKEFILL_DATA_ROOT/hierarchical_rf_bank"
export STROKEFILL_HIER_RUN=/path/to/training_runs/hierarchical_rf
export STROKEFILL_BASE_CHECKPOINT=/path/to/checkpoints/rf96_base.pt
python experiments/hierarchical_rf_v1/prepare_bank.py \
  --data "$STROKEFILL_MIXED_DATA" --output "$STROKEFILL_HIER_BANK" --workers 8
python experiments/hierarchical_rf_v1/verify_bank.py --bank-root "$STROKEFILL_HIER_BANK"
```

The default full run requires a compatible base checkpoint for its final stage. The bank builder refuses to overwrite a nonempty output directory unless `--overwrite` is supplied. Keep source files, manifests, checkpoints, and exclusion lists outside Git.

## Train all three stages

The default full run trains each stage in sequence, resumes from `latest.pt`, and selects `best.pt` using validation metrics:

```bash
cd /path/to/StrokeFill3D
source .venv/bin/activate
bash experiments/hierarchical_rf_v1/run_longrun.sh
```

The default targets are 12,000 updates at 4 mm, 12,000 at 2 mm, and 20,000 at 1 mm. Training and validation use the corresponding split directories; the final holdout remains unused until the run is selected.

## Fine-tune the 1 mm stage

When a compatible hierarchical 1 mm checkpoint already exists, initialize directly from it with `--init-checkpoint`. The checkpoint must have the matching seven-channel hierarchical stage3 architecture. Coarse and stage2 checkpoints are supplied as frozen guides; this command updates stage3 only.

```bash
cd /path/to/StrokeFill3D
source .venv/bin/activate
export STROKEFILL_DOMAINS=domain_a
python experiments/hierarchical_rf_v1/train_stage3.py \
  --steps 20000 --bank-root /path/to/hierarchical_rf_bank \
  --run-dir /path/to/a_new_stage3_run \
  --coarse-checkpoint /path/to/coarse/best.pt \
  --stage2-checkpoint /path/to/stage2/best.pt \
  --init-checkpoint /path/to/stage3/best.pt
```

Use a new run directory for a new data bank or initialization checkpoint. `latest.pt` contains optimizer and random-state data for exact resume; `best.pt` is selected by validation masked MAE. Validation and final holdout must remain subject-disjoint from training.

## Environment and inference

The project environment supplies PyTorch, MONAI, NumPy, SciPy, NiBabel, and SimpleITK for preprocessing. ANTs and other external registration programs are not required. For inference options, preprocessing checks, output space, and limits, see the [user guide](../../docs/HIERARCHICAL_RF.md).
