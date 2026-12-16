# Run hierarchical StrokeFill3D

The default `strokefill-inpaint` command runs the latest hierarchical 3D rectified-flow model. Its cascade uses 4 mm context, a 2 mm refinement guide, and a 1 mm fill model. The guide supplies coarse anatomy to the fine model so its 96³ windows use information beyond the local lesion edge.

## Installation

Use the project's Python environment with CUDA-enabled PyTorch installed, then install StrokeFill3D and its preprocessing dependency:

```bash
python -m pip install -e '.[preprocess]'
```

On first use, preprocessing downloads and checksum-verifies the MNI template, brain mask, and SynthStrip weights. These assets are cached separately from the inpainting model.

## Run from a T1 and mask

```bash
strokefill-inpaint \
  --image /path/to/T1.nii.gz \
  --lesion-mask /path/to/lesion_mask.nii.gz \
  --labels 1 \
  --output /path/to/inpainted_MNI_T1.nii.gz
```

For a binary mask, positive voxels are selected by `--labels 1`. For a labeled mask, list every lesion label to fill, such as `--labels 1 2`. A reviewed brain mask can be supplied with `--brain-mask /path/to/brain_mask.nii.gz`; it must be on the original T1 grid.

The T1 and lesion mask must align in physical space, not just have the same array shape. If the mask comes from another sequence, register it to the T1 and resample it with nearest-neighbor interpolation first. The preparation step skull-strips, performs lesion-excluded N4 bias correction, and affinely registers the scan to MNI152NLin2009aSym 1 mm. Review the prepared T1, lesion mask, brain mask, and `preprocessing.json` before interpreting the result.

The command writes:

- `inpainted_MNI_T1.nii.gz`: filled scan in MNI template space and prepared intensity units.
- `inpainted_MNI_T1.nii.gz.mask.nii.gz`: effective mask after the default two-voxel dilation and brain-mask restriction.
- `inpainted_MNI_T1.nii.gz.json`: model steps, checkpoint hashes, normalization, and inference settings.
- `inpainted_MNI_T1.nii.gz.prepared/`: skull-stripping, affine-registration, and quality-control files.

The original native-space inputs are preserved. The generated NIfTI is in MNI space; this command does not export a native-space result. Outside the effective mask, output voxels equal the prepared input exactly.

## Checkpoints

The model bundle has three required files:

```text
coarse/best.pt
stage2/best.pt
stage3/best.pt
```

The command looks in this order:

1. `--model-dir` if supplied;
2. `STROKEFILL3D_MODEL_DIR` if set;
3. the Hugging Face model repository, cached under the user's Hugging Face cache.

The default Hub ID is [`ajoshimlmodels/strokefill3d-hierarchical-rf-v1`](https://huggingface.co/ajoshimlmodels/strokefill3d-hierarchical-rf-v1). Override it with `STROKEFILL3D_MODEL_REPO=owner/repository` or `--model-repo owner/repository`. Hub access uses the user's normal Hugging Face login when authentication is required. A complete local bundle works offline with `--model-dir`. The trained checkpoints are separate from Git and are not included in the Python package.

The public checkpoint files download on demand from the configured Hugging Face repository. Provide the local three-stage bundle with `--model-dir` to work offline.

## Inference settings and limits

- Default mask dilation is two voxels. The dilated mask is the generated region; set `--dilation 0` to disable it.
- The default seed is 909. Use `--seed` to reproduce a different sample.
- The cascade uses fixed trained schedules: 12 coarse flow steps, 16 stage 2 updates, and 20 stage 3 steps. The fine model reads its clean estimate at step 15, matching the selected checkpoint evaluation.
- The model requires the canonical MNI152NLin2009aSym 1 mm grid after preprocessing. A geometry check cannot prove registration succeeded; inspect the saved alignment.
- Components wider than 96 mm receive coarse guidance across their full extent.
- For extensive one-sided lesions with sufficient visible tissue opposite the mask, inference uses that anatomy to guide the fill. If the generated tissue is consistently darker than the reference, it also applies a bounded intensity correction inside the mask. The output JSON records whether each adjustment was used. Use `--no-contralateral-guidance` when the opposite hemisphere is unsuitable as a reference.
- A connected mask component with a bounding box larger than the trained 192 mm context is rejected instead of silently resizing it.
- The output is an estimate of normal-looking anatomy. For real lesions, the hidden healthy image is unknown; this software cannot reconstruct the patient's exact pre-injury folds.

## Example and validation notes

![Simulated cortical lesion on an external validation cohort scan: intact reference, masked input, RF96 baseline, hierarchical RF, and external comparator](images/hierarchical_simulated_example.png)

The lesion is simulated on an intact validation scan. Rows show axial, coronal, and sagittal views. The columns show the known target, masked input, the 120k-step RF96 baseline, the best hierarchical stage 3 checkpoint (step 17k), and an external comparator. Cyan outlines the synthetic fill mask; orange marks a separate pre-existing injury region excluded from the simulated-mask comparison. This example was inspected during model development and checkpoint selection, so it is not an independent final evaluation. The simulation demonstrates the comparison setup; it does not establish clinical or patient-specific recovery accuracy.

The repository figure omits subject identifiers and does not include the source NIfTI or lesion files.

## Previous inference commands

`strokefill-inpaint` now selects the hierarchical model. The earlier latent normal-prior interface remains available as `strokefill-inpaint-normal-prior`; the mixed RF96 model remains available through `python -m strokefill3d.mixed_rf.infer`. Neither command loads the hierarchical checkpoints.
