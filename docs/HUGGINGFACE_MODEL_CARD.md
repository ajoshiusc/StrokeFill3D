---
license: apache-2.0
pipeline_tag: image-to-image
tags:
  - medical-imaging
  - brain-mri
  - 3d-inpainting
  - rectified-flow
---

# StrokeFill3D Hierarchical Rectified Flow

StrokeFill3D estimates normal-appearing tissue in missing regions of T1-weighted brain MRI. The three-stage 3D rectified-flow pipeline builds a broad anatomical guide at 4 mm, refines it at 2 mm, and generates a 1 mm fill conditioned on the guide and surrounding image context.

## Checkpoints

- `coarse/best.pt`: 4 mm context model, 12,000 updates.
- `stage2/best.pt`: 2 mm guide-refinement model, 12,000 updates.
- `stage3/best.pt`: 1 mm guided-fill model, selected at update 19,000 of a 20,000-update training run.

The 1 mm fine stage was trained using 4,080 training scans from 10 cohorts. Its checkpoint was selected using a held-out validation set of 40 scans. The coarse and middle stages use the established earlier checkpoints. Only inference weights and required model configuration are included; optimizer state, subject-level files, and machine-specific paths are excluded.

## Use

Install StrokeFill3D with its preprocessing dependencies, then run:

```bash
strokefill-inpaint --image T1.nii.gz --lesion-mask lesion_mask.nii.gz --output filled_T1.nii.gz
```

When no complete local bundle is present, StrokeFill3D downloads these three files from this repository on first use. The T1 and lesion mask must be aligned in physical space. See the [project user guide](https://github.com/ajoshiusc/StrokeFill3D/blob/main/docs/HIERARCHICAL_RF.md) for preprocessing, output-space details, and offline setup.

## Limitations

The fill is a plausible anatomical estimate, not a reconstruction of a patient's known pre-injury anatomy. The software is intended for research and is not validated for diagnosis or treatment decisions. Inspect preprocessing, registration, mask placement, and outputs carefully.

## License

Apache-2.0.
