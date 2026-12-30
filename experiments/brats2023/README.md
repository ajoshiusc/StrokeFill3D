# BraTS 2023 fine-tuning run

This experiment fine-tunes the hierarchical RF stage3 model on BraTS GLI T1.
Tumor segmentation labels 1, 2, and 3 are excluded from normal-tissue targets.
Irregular synthetic masks are placed only in tumor-free brain tissue. The
source subjects are split deterministically into train, validation, and a
reserved test set; the previously inspected examples remain in the test split.

Preprocessing uses the T1 nonzero support as a supplied brain mask, then runs
the project's N4 correction and affine MNI preprocessing. The one-case pilot
matched the SynthStrip brain mask at Dice 0.986 after accounting for NIfTI
orientation, and affine registration QC reported brain-mask/template Dice
0.942 with no tumor voxels outside the registered brain.

## Prepare data and masks

Run on big_gpu from the project environment:

```bash
cd ~/Projects/StrokeFill3D
source .venv/bin/activate
bash /deneb_disk/data/brats/brats2023/training_project/prepare_all.sh
```

Preprocessing is resumable: completed subjects are skipped. The prepared
volumes and mask bank live in `/deneb_disk/data/brats/brats2023/training`.
The final held-out set is never used by training or validation.

## Fine-tune

After `prepare_all.sh` reports a ready bank, start the isolated stage3 run:

```bash
cd ~/Projects/StrokeFill3D
source .venv/bin/activate
nohup bash /deneb_disk/data/brats/brats2023/training_project/run_finetune.sh \
  > /deneb_disk/strokefill-runs/brats2023_hierarchical_rf_v1/train.log 2>&1 &
```

The run starts from the existing hierarchical checkpoints, keeps the coarse
and stage2 models fixed, and fine-tunes stage3 for 20,000 updates. Checkpoints
are selected by validation masked MAE, with exact resume state in `latest.pt`.
The run directory is separate from earlier stroke runs.

The held-out scores estimate performance on synthetic healthy-tissue masks.
They cannot provide a voxelwise normal-tissue ground truth inside real tumor
regions.
