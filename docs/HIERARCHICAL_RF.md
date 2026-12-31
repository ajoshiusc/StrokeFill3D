# User guide

`strokefill-inpaint` fills a lesion in a 3D T1 MRI with an estimate of normal-appearing tissue. It handles preprocessing itself, so ANTs, FSL, FreeSurfer, and Docker are not needed.

## Install

See [Install](../README.md#install) in the README to create a virtual environment and install the package. After pulling source updates, rerun `python -m pip install -e '.[preprocess]'` inside the active environment to refresh the command-line entry points.

## Run

```bash
strokefill-inpaint \
  --image T1.nii.gz \
  --lesion-mask lesion_mask.nii.gz \
  --output inpainted_MNI_T1.nii.gz
```

**The mask must be aligned with the T1 in physical space.** Matching array shapes is not enough. If the mask was drawn on FLAIR or another sequence, register it to the T1 and resample it with nearest-neighbor interpolation first. Copying a header does not align a mask.

The command:

1. skull-strips the T1 with SynthStrip,
2. applies N4 bias correction, excluding the lesion,
3. aligns the T1 affinely to the MNI152NLin2009aSym 1 mm template,
4. fills the dilated lesion with the three-stage model.

The current fine-stage checkpoint was selected at update 19,000 of a 20,000-update training run. That run used 4,080 training scans from 10 cohorts. Its held-out validation set had 40 scans. The coarse and middle checkpoints remain the established earlier stages.

## Outputs

| File | Contents |
|---|---|
| `inpainted_MNI_T1.nii.gz` | Filled T1 in MNI template space |
| `….mask.nii.gz` | Region that was actually filled (dilated mask restricted to the brain) |
| `….json` | Settings, checkpoint hashes, and which adjustments were applied |
| `….prepared/` | Preprocessed T1, mask, brain mask, and `preprocessing.json` |

**Check the files in `.prepared/` before using the result**, especially the registration. Automatic checks cannot confirm that registration succeeded, particularly around damaged cortex or a craniectomy.

The output stays in MNI space. The command does not export a native-space result. Outside the filled region, voxels equal the prepared T1 exactly.

## Common options

| Option | Purpose |
|---|---|
| `--labels 1 2` | Fill several labels from a multilabel mask |
| `--brain-mask FILE` | Use a reviewed brain mask on the T1 grid instead of SynthStrip |
| `--dilation N` | Dilate the mask by N voxels (default 2; `0` disables dilation) |
| `--seed N` | Draw a different sample (default 909) |
| `--prepared-dir DIR` | Choose where preprocessing is saved; a matching completed preparation is reused |
| `--contralateral {component,whole,off}` | Opposite-hemisphere guidance. `component` (default): each one-sided component whose mirror is at least half intact. `whole`: only one large one-sided fill (the behaviour of earlier releases, use it to reproduce earlier outputs). `off`: none |
| `--no-contralateral-guidance` | Don't use the opposite hemisphere as a guide (same as `--contralateral off`) |
| `--stage3-endpoint-step N` | 1 mm step (of 20) at which the fill is read (default 15; 20 integrates fully) |
| `--stage2-endpoint-step N` | 2 mm step (of 20) at which the guide is read (default 15) |
| `--save-guide` | Also write the 2 mm anatomical guide as `….guide.nii.gz` |
| `--device cpu` | Run without a GPU (slow) |
| `--threads N` | Set CPU threads for preprocessing and inference (default 4) |

Run `strokefill-inpaint --help` for the full list.

## Model files and offline use

The model has three checkpoints (`coarse/best.pt`, `stage2/best.pt`, `stage3/best.pt`). The command looks for them in this order:

1. `--model-dir DIR`
2. the `STROKEFILL3D_MODEL_DIR` environment variable
3. the Hugging Face repository [`ajoshimlmodels/strokefill3d-hierarchical-rf-v1`](https://huggingface.co/ajoshimlmodels/strokefill3d-hierarchical-rf-v1), with weights cached locally (override with `--model-repo` or `STROKEFILL3D_MODEL_REPO`)

By default, the command checks the repository's `main` branch for the latest published bundle whenever it can reach Hugging Face. It uses one revision for all three checkpoints and reuses files already in the Hugging Face cache. Use `--revision COMMIT_OR_TAG` to pin a release. For an offline run, point `--model-dir` at a complete local bundle.

Preprocessing assets (MNI template, template brain mask, SynthStrip weights) are downloaded and checksum-verified separately. To fetch them in advance:

```bash
strokefill-download-assets --cache-dir /path/to/asset_cache
```

## How it works and its limits

A 4 mm model predicts broad anatomy, a 2 mm model refines it, and a 1 mm rectified-flow model generates the final detail in overlapping 96³ windows.

- **The result is an estimate, not a recovery.** The tissue hidden by a real lesion is unknown, so plausible gyri and sulci do not show the patient's original anatomy. This is research software and has not been validated for clinical use.
- For large one-sided lesions, the opposite hemisphere guides the fill, and the intensity of the filled region may be corrected toward it. The output JSON records whether this was used. Pass `--no-contralateral-guidance` if the opposite side is abnormal. Outputs from releases before this default change can be reproduced with `--contralateral whole`.
- A single connected lesion component larger than 192 mm across is rejected rather than resized.
- Large deep or one-sided lesions: `--contralateral component` is the default. In a 30-subject held-out benchmark with the published weights, it lowered error on every lesion class except midline ones, and gave the lowest overall error of the settings tested (0.106 vs 0.115 with the earlier `whole` behaviour). The published 4 mm and 2 mm stages were trained on cortical masks, so deep fills are still smoother than real tissue.
- `component` guidance does nothing for lesions that cross the midline, lie on both sides, or have a mostly missing mirror region, and it assumes the brain is roughly symmetric. Midline deep lesions are still filled with little structure. A whole-brain retraining (v2) gave better midline fills but was worse near the lesion edge elsewhere, so it is not the default. See [experiments/hierarchical_rf_v2](../experiments/hierarchical_rf_v2/README.md).

## Example

A synthetic lesion on an intact scan from the subject-disjoint held-out set, so the true tissue is known. Columns: intact reference, masked input, earlier RF96 model, this model (published weights, default settings including `--contralateral component`), and a 2.5D diffusion baseline. Cyan outlines the fill mask. Orange marks a pre-existing injury that was left in place and excluded from the comparison.

![Simulated lesion example](images/hierarchical_simulated_example.png)

The case is the first held-out ARC scan in the list, not one chosen for how it looks. It is one case, so see the Performance section below for the benchmark.

## Performance

All errors are mean absolute error inside the filled region, as a fraction of the 1–99 % intensity range, so lower is better. Error rewards smooth fills, so read it together with the images.

### Held-out benchmark (30 test subjects, published weights)

Synthetic masks of seven classes plus one real TBI-shaped mask were hidden on intact scans from ten cohorts, so the true tissue is known. `component` is the default; `whole` is the earlier behaviour (`--contralateral whole`).

| Mask class | `whole` | `component` (default) |
|---|---|---|
| bilateral | 0.120 | **0.108** |
| cortical | 0.127 | **0.122** |
| deep_grey | 0.093 | **0.085** |
| midline_deep | 0.128 | 0.128 |
| periventricular | 0.087 | **0.077** |
| posterior_fossa | 0.101 | **0.099** |
| territorial | 0.141 | **0.122** |
| tbi (real mask shape) | 0.125 | **0.110** |
| all | 0.115 | **0.106** |

Midline deep lesions are unchanged because there is no one-sided mirror to use. Error at least 15 mm inside the fill falls from 0.183 to 0.154 over all classes. Details and the whole-brain v2 model are in [experiments/hierarchical_rf_v2](../experiments/hierarchical_rf_v2/README.md).

### Comparison with a 2.5D diffusion baseline

One synthetic lesion per external cohort on an intact held-out scan (subject-disjoint final holdout). Both methods got the same brain-only MNI image and the same fill mask; the baseline's output was mapped to the same intensity scale with a linear fit on observed brain voxels. `component` guidance was applied in all four cases.

| Dataset | Fill (voxels) | StrokeFill3D | 2.5D diffusion baseline |
|---|---|---|---|
| ATLAS | 151,601 | **0.158** | 0.168 |
| ARC | 105,489 | **0.132** | 0.142 |
| EPIBIOS | 121,746 | **0.131** | 0.219 |
| EPISURG | 94,647 | **0.200** | 0.280 |

![Synthetic lesions: truth, masked input, StrokeFill3D and the baseline](images/compare_baseline_synthetic.png)

Real lesions from the same scans (each scan's own injury mask, no extra dilation) have no ground truth, so they are shown for visual comparison only:

![Real lesions: input, StrokeFill3D and the baseline](images/compare_baseline_real.png)

For the real EPIBIOS TBI case (327,000 voxels in five components, deep and large), the published model fills the deep region with little structure. The whole-brain v2 model restores ventricle and deep-grey structure but is not the default:

![Real TBI case: published, published with component guidance, v2, baseline](images/real_case_tbi_v2_baseline.png)

These are four cases, one slice each, so they illustrate the benchmark and do not replace it.

### Run time and memory

| Step | Hardware | Time |
|---|---|---|
| Inference only (already preprocessed), 327k-voxel fill in 5 components, 9 tiles | RTX 4090 | 7.4–8.1 s |
| Inference only, 105k-voxel fill, 2 tiles | RTX 4090 | 3.1 s |
| Full pipeline for the 327k-voxel TBI case (SynthStrip, N4, registration, inference) | RTX 2060 (6 GB) | 1 min 53 s |
| 2.5D diffusion baseline, same TBI case | RTX 2060 (6 GB) | 72 min |
| 2.5D diffusion baseline, eight cases of 41k–152k voxels | RTX 4090 | 4.5–9 min each |

Inference time grows with the number of 96³ tiles needed to cover the fill. Peak PyTorch GPU memory during inference was 0.64 GiB on the 4090 for both cases. Inference runs on the CPU as well (`--device cpu`) but I have not timed it.

Model size: 4 mm stage 627,505 parameters, 2 mm stage 627,721, 1 mm stage 2,499,345.

## Older models

Earlier models remain available for comparison: `strokefill-inpaint-normal-prior` (latent normal prior) and `python -m strokefill3d.mixed_rf.infer` (RF96). See [archived notes](archive/README.md). Training of the current model is described in [experiments/hierarchical_rf_v1](../experiments/hierarchical_rf_v1/README.md).

## References

- [SynthStrip](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/) · [SimpleITK](https://simpleitk.org/) · [TemplateFlow MNI152NLin2009aSym](https://github.com/templateflow/tpl-MNI152NLin2009aSym) · [Third-party notices](../NOTICE)
