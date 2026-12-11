# Data staging

MRI data, masks, manifests, and checkpoints stay outside Git. The training pipeline accepts local manifests that identify T1 images, exclusion masks, and donor lesion masks. Set `STROKEFILL_DATA_ROOT` to the private data directory on the training computer, then use the manifest-preparation tools to create subject-level training, validation, and test splits.

Use only data that the operator is authorized to access. Keep each source's license, access terms, attribution requirements, and preprocessing record in a private provenance file. Before sharing derived weights or example images, confirm that the applicable terms permit it. Never commit scans, masks, identifying manifests, credentials, or local paths.

The training CLI accepts an `--manifest` with `healthy_t1` and `exclude_mask` columns, plus a `--mask-manifest` with a `lesion_mask` column. Target patches must avoid known lesions and a surrounding margin. Donor mask shapes are transferred to nonlesional patches; cortical training can oversample outer-brain targets and anchor masks near cortical or sulcal boundaries. Donor placement is randomized, not subject-specific anatomical registration.

## Suggested layout

```text
$STROKEFILL_DATA_ROOT/
  healthy_t1/       # authorized, defaced T1 NIfTI files
  masks_stroke/     # authorized masks, optional
  manifests/        # train/validation/test CSVs
  checkpoints/      # model weights
```

Use subject-level and, when possible, site-level splits. Keep a final test set untouched until model selection is finished.
