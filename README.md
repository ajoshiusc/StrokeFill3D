# StrokeFill3D

StrokeFill3D is research software for estimating missing tissue in 3D T1 brain MRI. Its default method is a **three-scale 3D rectified-flow model**: a 4 mm model proposes broad anatomy, a 2 mm model refines that guide, and a 1 mm model fills the lesion using the guide and surrounding T1 context. The observed image is copied back outside the fill mask.

The output is an anatomical estimate. A real stroke hides the healthy tissue needed to know the patient's exact pre-stroke folds, so plausible gyri and sulci are not proof of their original anatomy. This research software is not validated for clinical decisions.

## Model

![Three-scale hierarchical rectified-flow architecture](docs/images/hierarchical_rf_pipeline.svg)

The coarse and middle stages predict low-resolution structure from visible context and lesion location. The fine stage uses the upsampled guide, the masked T1, coordinates in template space, and a rectified-flow trajectory to generate 1 mm detail. Overlapping 96³ windows cover larger masks; each masked voxel is written once, without averaging predictions across windows.

## Quick start

Install the Python package and preprocessing support in the model's environment:

```bash
python -m pip install -e '.[preprocess]'
```

Then supply a 3D T1 NIfTI and an aligned binary or labeled lesion mask:

```bash
strokefill-inpaint \
  --image /path/to/T1.nii.gz \
  --lesion-mask /path/to/lesion_mask.nii.gz \
  --labels 1 \
  --output /path/to/inpainted_MNI_T1.nii.gz
```

The command runs brain extraction, N4 bias correction, affine alignment to the model's MNI template, and inpainting. It keeps the preparation and quality-control files beside the output in `inpainted_MNI_T1.nii.gz.prepared/`. Inspect the prepared T1 and mask before using the fill. The output is in MNI template space. The default expands the mask by two voxels; voxels outside that expanded mask are preserved from the prepared T1.

The command first checks local checkpoint locations, then downloads the three files from the configured Hugging Face model repository. Use `--model-dir` to point to a local checkpoint directory when working offline. See the [hierarchical inpainting guide](docs/HIERARCHICAL_RF.md) for model setup, offline use, mask requirements, and output files.

## Simulated-lesion examples

These are synthetic cortical masks placed on an external validation cohort T1 scan. Because the tissue was intact before masking, the original scan provides a known reference for the simulated region. The figure compares that reference, the masked input, the earlier RF96 checkpoint, the hierarchical model, and an external comparator in three planes. It is a development validation example used during model selection, not an independent final test.

![Simulated cortical lesion: reference, masked input, RF96 baseline, hierarchical RF, and external comparator](docs/images/hierarchical_simulated_example.png)

No subject identifier or raw NIfTI is included in this repository. See [validation example notes](docs/HIERARCHICAL_RF.md#example-and-validation-notes).

## Training and previous methods

The hierarchical training pipeline and its checkpoints are documented in [experiments/hierarchical_rf_v1](experiments/hierarchical_rf_v1/README.md). The earlier mixed-data RF96 and latent-prior workflows remain available for comparison; they are no longer the default `strokefill-inpaint` method. See the [mixed RF guide](docs/MIXED_RF_4090.md) and [normal-prior training guide](docs/NORMAL_PRIOR_4090.md).

## Data and model availability

MRI, masks, manifests, and checkpoints are not stored in Git. The [public model bundle](https://huggingface.co/ajoshimlmodels/strokefill3d-hierarchical-rf-v1) is downloaded from Hugging Face on first use; use `--model-dir` for a local copy when working offline.

Licensed under Apache-2.0. See [data handling notes](docs/DATA.md) and [hierarchical inference guide](docs/HIERARCHICAL_RF.md).
