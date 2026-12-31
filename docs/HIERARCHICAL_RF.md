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
| `--contralateral {component,whole,off}` | Opposite-hemisphere guidance. `component` (default): each one-sided lesion component whose mirror region is at least half intact. `whole`: only when the entire fill is one large one-sided lesion. `off`: none |
| `--no-contralateral-guidance` | Same as `--contralateral off`; use it if the opposite side is abnormal |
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

A 4 mm model predicts broad anatomy, a 2 mm model refines it, and a 1 mm rectified-flow model generates the final detail in overlapping 96³ windows. The model was trained on 4,080 scans from 10 public cohorts.

- **The result is an estimate, not a recovery.** The tissue hidden by a real lesion is unknown, so plausible gyri and sulci do not show the patient's original anatomy. This is research software and has not been validated for clinical use.
- **Opposite-hemisphere guidance.** For a one-sided lesion whose mirror region is largely intact, the matching tissue from the other hemisphere guides the fill, and the intensity of the filled region may be corrected toward it. The output JSON records what was used. It does nothing for lesions that cross the midline, lie on both sides, or have a mostly missing mirror region, and it assumes the brain is roughly symmetric. Pass `--no-contralateral-guidance` if the opposite side is abnormal.
- **Size.** A single connected lesion component larger than 192 mm across is rejected rather than resized.
- **Deep structure.** Fills in deep grey matter, around the ventricles and across the midline are less detailed than cortical fills, and very large deep fills come out smoother than real tissue.

## Data

The scans come from ten public research cohorts. Subjects are split by person, so no subject appears in more than one split.

| Cohort | Contents | Train | Validation | Test |
|---|---|---|---|---|
| ATLAS | stroke lesions | 1,157 | 82 | 3 |
| BraTS 2023 | glioma | 990 | 125 | 3 |
| ARC | stroke lesions | 159 | 20 | 3 |
| EPISURG | epilepsy surgery | 107 | 13 | 3 |
| EPIBIOS | traumatic brain injury | 78 | 11 | 3 |
| IXI | no focal lesion | 466 | 61 | 54 |
| ABIDE I | no focal lesion | 453 | 63 | 54 |
| SALD | no focal lesion | 385 | 51 | 58 |
| LEMON | no focal lesion | 182 | 22 | 23 |
| UCLA CNP | no focal lesion | 103 | 15 | 7 |
| **Total** | | **4,080** | **463** | **211** |

- About 55 % of training updates draw scans from the five cohorts without lesions. Lesions are simulated on them, so the true tissue is known.
- The published checkpoint was selected on 40 scans taken from the validation split.
- The 30-subject benchmark below uses 3 test subjects from each of the ten cohorts. The five-case baseline comparison uses 1 test subject from each of the five lesion cohorts.
- MRI data are not included in this repository. See [Data handling](DATA.md).

## Example

A synthetic lesion on an intact scan from the subject-disjoint held-out set, so the true tissue is known. Columns: intact reference, masked input, this model (published weights, default settings including `--contralateral component`), and a 2.5D diffusion baseline. Cyan outlines the fill mask. Orange marks a pre-existing injury that was left in place and excluded from the comparison.

![Simulated lesion example](images/hierarchical_simulated_example.png)

The case was not chosen for how it looks. It is a single case, so see the Performance section below for the benchmark.

## Performance

All errors are mean absolute error inside the filled region, as a fraction of the 1–99 % intensity range, so lower is better. Error rewards smooth fills, so read it together with the images.

### Held-out benchmark (30 test subjects, published weights)

Synthetic masks of seven classes plus one real TBI-shaped mask were hidden on intact scans from ten cohorts, so the true tissue is known. The table compares the default `--contralateral component` with `--contralateral whole`.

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

Midline deep lesions are unchanged because there is no one-sided mirror to use. Error at least 15 mm inside the fill falls from 0.183 to 0.154 over all classes.

### Comparison with a 2.5D diffusion baseline

One synthetic lesion per cohort (ATLAS, ARC, EPIBIOS, EPISURG and BraTS) on an intact held-out scan (subject-disjoint final holdout). Both methods got the same brain-only MNI image and the same fill mask; the baseline's output was mapped to the same intensity scale with a linear fit on observed brain voxels. `component` guidance was applied in all five cases.

| Dataset | Fill (voxels) | StrokeFill3D | 2.5D diffusion baseline |
|---|---|---|---|
| ATLAS | 151,601 | **0.158** | 0.168 |
| ARC | 105,489 | **0.132** | 0.142 |
| EPIBIOS | 121,746 | **0.131** | 0.219 |
| EPISURG | 94,647 | **0.200** | 0.280 |
| BraTS | 97,978 | **0.118** | 0.270 |

![Synthetic lesions: truth, masked input, StrokeFill3D and the baseline](images/compare_baseline_synthetic.png)

Real lesions from the same scans (each scan's own lesion or tumor mask, no extra dilation) have no ground truth, so they are shown for visual comparison only:

![Real lesions: input, StrokeFill3D and the baseline](images/compare_baseline_real.png)

A hard case: a real EPIBIOS TBI lesion (327,000 voxels in five components, deep and large). StrokeFill3D removes the lesion and restores plausible tissue, but the deep region is smoother than real anatomy, and the baseline recovers more deep structure here at a much longer run time:

![Real TBI case: input, StrokeFill3D and the baseline](images/real_case_tbi_baseline.png)

These are five cases, one slice each, so they illustrate the benchmark and do not replace it.

### Run time and memory

| Step | Hardware | Time |
|---|---|---|
| Inference only (already preprocessed), 327k-voxel fill in 5 components, 9 tiles | RTX 4090 | 7.4–8.1 s |
| Inference only, 105k-voxel fill, 2 tiles | RTX 4090 | 3.1 s |
| Full pipeline for the 327k-voxel TBI case (SynthStrip, N4, registration, inference) | RTX 2060 (6 GB) | 1 min 53 s |
| 2.5D diffusion baseline, same TBI case | RTX 2060 (6 GB) | 72 min |
| 2.5D diffusion baseline, ten cases of 41k–165k voxels | RTX 4090 | 4.5–9 min each |

Inference time grows with the number of 96³ tiles needed to cover the fill. Peak PyTorch GPU memory during inference was 0.64 GiB on the 4090 for both cases. Inference also runs on the CPU (`--device cpu`); CPU times were not measured.

Model size: 4 mm stage 627,505 parameters, 2 mm stage 627,721, 1 mm stage 2,499,345.

## Training

Training of the model is described in [experiments/hierarchical_rf_v1](../experiments/hierarchical_rf_v1/README.md).

## Third-party software and credits

Preprocessing runs entirely in Python. ANTs, FSL, FreeSurfer and Docker are not needed, but the methods below come from those projects' authors and should be credited when you use the tool.

| Step | Software | Notes | Please cite |
|---|---|---|---|
| Brain extraction | [SynthStrip](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/) v1 | A PyTorch implementation of the published network with the official weights, downloaded on first use from the authors' site and checksum-verified. No FreeSurfer installation is used. Weights are offered under MIT or CC BY 4.0. | Hoopes et al., NeuroImage 260 (2022), 119474 |
| Bias correction | N4 in [SimpleITK](https://simpleitk.org/) / ITK (Apache-2.0) | Run with the lesion excluded. | Tustison et al., IEEE TMI 29 (2010), 1310 |
| Registration | SimpleITK / ITK | Global and affine registration to the template, with a mask on both images. | Lowekamp et al., Front Neuroinform 7 (2013), 45; Yaniv et al., J Digit Imaging 31 (2018), 290 |
| Template and brain mask | [MNI152NLin2009aSym](https://github.com/templateflow/tpl-MNI152NLin2009aSym) from [TemplateFlow](https://www.templateflow.org/) | 1 mm T1 template and mask, downloaded on first use and checksum-verified. | Fonov et al., NeuroImage 47 (2009), S102 and NeuroImage 54 (2011), 313; Ciric et al., Nature Methods 19 (2022), 1568 |

The model itself uses [PyTorch](https://pytorch.org/) and the denoising U-Net from [MONAI](https://monai.io/), with weights fetched through `huggingface_hub`. It is trained with [rectified flow](https://arxiv.org/abs/2209.03003) (Liu, Gong and Liu, ICLR 2023). The full list of dependencies, licenses and notices is in [NOTICE](../NOTICE).

The pinned checksums of the downloaded assets are in `src/strokefill3d/normal_prior/assets.py`. `strokefill-download-assets` fetches them ahead of time for offline use.
