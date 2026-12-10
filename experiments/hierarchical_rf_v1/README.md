# Hierarchical 3D rectified-flow run

This run trains a 4 mm anatomy prior, a 2 mm RF refinement model, and a 1 mm RF refiner conditioned on generated 2 mm guides. The 1 mm stage starts from the existing 120k mixed-data checkpoint. All stages use the same four-domain training bank and apply the same mild bias-field and monotonic intensity augmentation before generating cascade guides.

## Data and split policy

The source CSVs contain 1,501 training subjects (1,157 ATLAS, 159 ARC, 78 Epibios, and 107 Episurge), 126 validation subjects, and 236 test subjects. Their subject IDs are disjoint. The earlier 56-subject bank was only for the pilot.

`prepare_bank.py` writes a separate bank to `/deneb_disk/data/stroke_inpainting/hierarchical_rf_v1_bank`:

- Every subject in the training CSV is attempted; unusable subjects are recorded in `train/failures.json`.
- All validation subjects are prepared separately.
- Three fresh test subjects per domain are reserved under `final_holdout/`. Previously inspected synthetic test subjects are excluded. Training and validation scripts never read this directory.
- Training subjects can have two or three viable mask shapes; samplers draw only from each subject's available masks. Validation and final-holdout subjects require all three.

Expected storage is roughly 30 GB. The builder refuses to overwrite a nonempty bank unless `--overwrite` is supplied.

## Prepare the bank

On the training machine, with `/deneb_disk` mounted and the existing StrokeFill3D Python environment active:

```bash
cd ~/Projects/StrokeFill3D
if [ ! -f /deneb_disk/data/stroke_inpainting/hierarchical_rf_v1_bank/bank.json ]; then
  python experiments/hierarchical_rf_v1/prepare_bank.py --workers 8
else
  echo "Hierarchical RF bank is already prepared on /deneb_disk."
fi
```

The bank build can be interrupted and restarted with `--overwrite`; successful `.npy` files are deterministic by subject path and can be regenerated. Check the accepted subject counts in `bank.json` and each split's `manifest.json` before training.

Before any GPU updates, `run_longrun.sh` runs `verify_bank.py`. It checks all manifests, file shapes, actual mask-slot labels, subject disjointness, the fresh holdout membership, and the source row counts. It stops before training if the bank is incomplete or malformed.

## Train

The run directory is isolated at `/deneb_disk/strokefill-runs/hierarchical_rf_v1`. The script trains all three stages in order and resumes each from its latest checkpoint if restarted:

```bash
cd ~/Projects/StrokeFill3D
source .venv/bin/activate
nvidia-smi
bash experiments/hierarchical_rf_v1/run_longrun.sh
```

The default targets are 12,000 updates at 4 mm, 12,000 at 2 mm, and 20,000 at 1 mm. Validation runs every 300 or 500 updates, balanced across the four domains. Each stage writes `latest.pt` for exact resume and `best.pt` selected by its validation metric. Logs and `validation.json` stay with each stage.

The run is foregrounded so its output is visible. To keep it alive after disconnecting from SSH:

```bash
nohup bash experiments/hierarchical_rf_v1/run_longrun.sh > /deneb_disk/strokefill-runs/hierarchical_rf_v1/train.log 2>&1 &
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
