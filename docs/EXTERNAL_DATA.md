# Inpainting a T1 scan from another dataset

The default `strokefill-inpaint` command runs the hierarchical 4 mm → 2 mm → 1 mm rectified-flow model. Preprocessing is performed in Python; no ANTs, FreeSurfer, FSL, BrainSuite, or Docker installation is needed. SimpleITK provides N4 bias correction and affine registration, and PyTorch runs the SynthStrip v1 brain-extraction model.

The software supports research evaluation on external T1 MRI. Automatic preprocessing does not establish anatomical accuracy on a new dataset, and cortical recovery remains an estimate.

## Install

From the repository checkout, activate an environment with CUDA-enabled PyTorch and run:

```bash
python -m pip install -e '.[preprocess]'
```

The preprocessing extra installs SimpleITK from pip. The MNI152NLin2009aSym 1 mm template, its brain mask, and SynthStrip weights download on first use and are cached with checksum verification. To fetch them ahead of time:

```bash
strokefill-download-assets --cache-dir /path/to/asset_cache
```

These preprocessing assets are separate from the three hierarchical model checkpoints. The checkpoints are found locally or fetched from the configured Hugging Face model repository when available. See [hierarchical inference](HIERARCHICAL_RF.md#checkpoints).

## Run on a T1 and lesion mask

The T1 and lesion mask must align in physical space. A mask drawn on another sequence must first be registered to the T1 and resampled with nearest-neighbor interpolation. Copying a header does not align a mask.

```bash
strokefill-inpaint \
  --image /path/to/T1.nii.gz \
  --lesion-mask /path/to/lesion_mask.nii.gz \
  --labels 1 \
  --output /path/to/inpainted_MNI_T1.nii.gz
```

For a multilabel mask, pass all labels to fill, for example `--labels 1 2`. A reviewed native brain mask on the T1 grid can be supplied with `--brain-mask`. This skips SynthStrip.

The command performs brain extraction, lesion-excluded N4 correction, and affine alignment to the model template. It saves preparation outputs beside the result in a `.prepared` directory. Inspect `t1_brain_training.nii.gz`, `lesion_training.nii.gz`, `brain_mask_training.nii.gz`, and `preprocessing.json` before interpreting the generated anatomy. Pass `--prepared-dir /path/to/prepared_case` to choose this directory; a matching completed preparation can be reused.

The output stays on the MNI template grid in N4-corrected source intensity units. The sidecar `.mask.nii.gz` contains the effective mask after default two-voxel dilation and brain-mask restriction. Voxels outside the effective mask equal the prepared T1 exactly. This does not mean voxels outside the mask in the original native scan are unchanged; native export is not performed.

Use the optional `--template` and `--template-mask` together for an offline/custom cache setup. The template must be the model's MNI152NLin2009aSym RAS 1 mm grid. A reviewed registration remains essential; numerical overlap checks cannot certify anatomical alignment, particularly around damaged cortex or a craniectomy.

## Previous model commands

`strokefill-inpaint` now loads the hierarchical model by default. The older latent normal-prior model is available through `strokefill-inpaint-normal-prior`. The mixed RF96 checkpoint can still be run with `python -m strokefill3d.mixed_rf.infer`. Those interfaces do not load the hierarchical three-stage bundle.

## References

- [SynthStrip model, weights, and licensing](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/)
- [SimpleITK](https://simpleitk.org/)
- [TemplateFlow MNI152NLin2009aSym](https://github.com/templateflow/tpl-MNI152NLin2009aSym)
- [Third-party notices](../NOTICE)
