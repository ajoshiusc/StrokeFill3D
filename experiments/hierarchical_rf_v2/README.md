# Whole-brain hierarchical RF (v2)

The published cascade fills cortical lesions well, but large deep lesions come out smooth, with no basal ganglia, thalamus or ventricle structure. Two things cause this. The 4 mm and 2 mm stages lay out the anatomy, and they were trained only on masks centred in a cortical shell. The 1 mm stage then rarely saw large deep fills. v2 retrains all three stages, from random initialization, on masks that cover the whole brain.

## What changes

| | Published (v1) | v2 |
|---|---|---|
| Mask placement | cortical shell; one small or deep donor mask ≤ 70k voxels | seven classes over the whole brain (below), up to 330k voxels |
| Initialization | 1 mm stage from an earlier RF96 checkpoint | all stages random |
| 2 mm guide | central 96 mm of the 4 mm sample, unless the component is wider | full 192 mm sample for every component |
| Hidden voxels in the guide context | lesion + outside brain (smaller components) | lesion + padding only |
| 1 mm training tile | centre of the mask's bounding box | random voxel of the target component |
| Model selection | masked MAE, mean over cohorts | masked MAE, mean over mask classes |

Mask classes (one per subject each, bits 1–7 of the label volume):

| Class | Size (voxels) | Placement (MNI mm) |
|---|---|---|
| `cortical` | 20k–150k | outer 8 mm of the cerebrum |
| `deep_grey` | 5k–90k | basal ganglia and thalamus, \|x\| 8–32 |
| `periventricular` | 10k–120k | white matter beside the lateral ventricles |
| `territorial` | 120k–330k | MCA-like territory from cortex to deep nuclei |
| `posterior_fossa` | 5k–60k | cerebellum and brainstem |
| `midline_deep` | 5k–60k | both thalami, \|x\| ≤ 8 |
| `bilateral` | 40k–330k | two components on opposite sides |

Shapes are real lesion outlines from the training split (ATLAS, ARC), rescaled to the sampled size, or irregular ellipsoids. Masks include ventricles and sulcal CSF inside the brain, as a SynthStrip mask does at inference. They never cover a subject's existing injury: overlapping voxels are removed, and placements losing more than 25 % are rejected.

Training and inference build the 4 mm → 2 mm guide with the same code (`src/strokefill3d/hierarchical_rf/guide.py`). The inference command recognises v2 checkpoints from their tags and uses the v2 guide policy automatically.

## Data

The bank is built on top of an existing packed hierarchical bank, keeping its subject splits and its normalized T1 volumes. Only label volumes are written (about 8.7 MB per subject). On the lab file system the 10-cohort bank of the published fine stage is

```
/deneb_disk/strokefill-runs/healthy_shared_rf_v1/full/bank      # 4,080 train / 463 val / 211 test
```

The cohorts are ATLAS, ARC, EPIBIOS, EPISURG, BraTS, IXI, SALD, ABIDE I, LEMON and UCLA CNP. By default 55 % of updates sample the healthy cohorts, as in the published fine stage.

## Run on big_gpu

```bash
cd /path/to/StrokeFill3D
source .venv/bin/activate
python -m pip install -e '.[preprocess]'      # picks up the shared guide module

export SOURCE_BANK=/deneb_disk/strokefill-runs/healthy_shared_rf_v1/full/bank
export V2_BANK=/deneb_disk/data/stroke_inpainting/hierarchical_rf_v2_bank
export RUN=/deneb_disk/strokefill-runs/hierarchical_rf_v2
export WORKERS=12
# Optional: also benchmark a real lesion mask on the 1 mm MNI grid
# export EXTRA_MASK=tbi=/path/to/inpaint_mask_MNI.nii.gz

nohup bash experiments/hierarchical_rf_v2/run_v2.sh > "$RUN.log" 2>&1 &
```

The script runs these steps, and resumes or skips each one if its output exists:

1. `remask_bank.py`: whole-brain masks for every subject (about 30–60 min with 12 workers)
2. `verify_bank.py`: splits are disjoint, masks avoid injuries, every class is present
3. `train_coarse.py`: 4 mm stage, 20,000 updates, batch 2
4. `train_stage2.py`: 2 mm stage, 20,000 updates, guided by the frozen v2 4 mm stage
5. `train_stage3.py`: 1 mm stage, 60,000 updates, guided by the frozen v2 4 mm and 2 mm stages
6. `evaluate_regions.py`: published release against v2, with and without the new inference options, on 30 held-out test subjects

Step counts can be changed with `COARSE_STEPS`, `STAGE2_STEPS` and `STAGE3_STEPS`. Watch `$RUN/{coarse,stage2,stage3}.log` and `validation.json` in each stage directory.

### Measured run (RTX 4090 24 GB, 24 CPUs, 30 GB RAM, 12 data-loader workers)

| Stage | Steps | Wall time | Per step | Peak GPU memory | Class-macro validation |
|---|---|---|---|---|---|
| mask bank (4,754 subjects) | - | 41 min | - | - | - |
| 4 mm | 20,000 | 2 h 4 min | 0.37 s | not logged | 0.255 (training objective) |
| 2 mm | 20,000 | 2 h 0 min | 0.36 s | not logged | 0.254 (masked MAE) |
| 1 mm | 60,000 | 9 h 11 min | 0.55 s | 1.22 GB | 0.222 (masked MAE) |
| benchmark, 30 subjects | - | 2 h 28 min | - | - | - |

Training took 13.2 h in total and the whole script about 16.5 h including the bank and benchmark. The v2 bank is 39 GB on disk. The 4 mm stage validates on 126 fixed examples and the other two on 42 (6 per mask class), so the curves are noisy and its error scale is not comparable with the benchmark table below. At 1 mm, class-macro validation error fell from 0.311 at step 2,000 to 0.234 at step 42,000 and 0.222 at step 60,000, with the learning rate decaying to 10 % of its start. The 1 mm stage's per-class error at the end was lowest for periventricular (0.139) and highest for cortical (0.313) and territorial (0.298); the 2 mm stage has the same highest and lowest classes.

Each stage writes `latest.pt` (full training state for resume) and `best.pt` (EMA weights, selected by the class-averaged validation score). The benchmark links the three `best.pt` files into `$RUN/bundle`, which works directly as `strokefill-inpaint --model-dir $RUN/bundle`.

Resumed runs draw fresh training examples rather than replaying the exact sequence, because examples are generated in DataLoader worker processes.

## Benchmark output

`$RUN/benchmark/summary.md` has one table per metric (rows are configurations, columns are mask classes). All values are in units of the scan's robust 1–99 % intensity range:

- `mae`: mean absolute error in the filled region
- `mae_deep`: error at least 10 mm inside the fill, where structure must come from the model
- `mae_edge`: error within 4 mm of the fill boundary
- `grad`: error of intensity gradients (structure and sharpness)
- `texture`: standard deviation of the fill divided by that of the truth (1 means matched; well below 1 means over-smooth)

`panels/` holds one axial PNG per case: truth, masked input, then each configuration. `results.jsonl` has every case, and the benchmark resumes from it.

MAE alone favours blurry fills, so read it together with `grad`, `texture` and the panels.

## Results (30 held-out test subjects)

The full tables are in [results/summary.md](results/summary.md) (all five metrics by mask class and setting) and [results/summary.json](results/summary.json). Variants named `default` and `full` there used `--contralateral whole`. Per-subject results and panels are not stored in the repository.

Status: experimental. v2 is not the default and is not published. Mean absolute error in 0–1 intensity units over the whole fill ("deep" is the part at least 15 mm from the fill edge); lower is better. Both columns use `--contralateral component`, now the default. The `default` and `full` variants in `summary.md` used `whole`.

| Mask class | Published, all / deep | v2, all / deep |
|---|---|---|
| midline_deep | 0.128 / 0.238 | **0.100 / 0.173** |
| deep_grey | 0.085 / 0.131 | **0.081 / 0.114** |
| periventricular | **0.077** / 0.110 | 0.080 / **0.101** |
| bilateral | **0.108** / 0.142 | 0.117 / **0.138** |
| posterior_fossa | **0.099** / 0.161 | 0.106 / **0.135** |
| territorial | **0.122** / 0.136 | 0.132 / 0.136 |
| cortical | **0.122 / 0.191** | 0.148 / 0.197 |
| tbi (real mask on intact scans) | **0.110** / 0.139 | 0.132 / **0.135** |
| all classes | **0.106** / 0.154 | 0.112 / 0.143 |

- v2 clearly helps midline deep lesions, where mirror guidance cannot apply, and gives lower deep-region error on most classes.
- v2 is worse near the lesion edge (mean edge error 0.096 vs 0.081) and on cortical and territorial masks. The cause has not been isolated: candidates are the full 192 mm guide, the wider mask mix, or the class-macro selection metric.
- The published weights with `--contralateral component` gave the lowest overall error, so that is the recommended setting for large one-sided lesions.
- Error rewards smooth fills. On the real TBI case (EPIBIOS 3_21_0065) v2 restores ventricle and deep-grey structure that the published fill lacks, with more contrast than the original.

## Inference options added for this work

These work with both published and v2 checkpoints (`strokefill-inpaint --help`):

| Option | Default | Effect |
|---|---|---|
| `--contralateral {component,whole,off}` | `component` | `component`: guidance for each one-sided component whose mirror is at least half intact; `whole`: only one large one-sided fill (earlier default) |
| `--stage3-endpoint-step N` | 15 | 1 mm Euler step (of 20) at which the clean estimate is read; 20 integrates fully |
| `--stage2-endpoint-step N` | 15 | the same for the 2 mm stage (0–19) |
| `--coarse-readout T` | 0.75 | flow time at which the 4 mm estimate is read |
| `--save-guide` | off | also write the 2 mm guide as `OUTPUT.guide.nii.gz` |

With `--contralateral whole` and otherwise default options the published model's output is unchanged, bit for bit. The default became `component` after the benchmark below; benchmark variants named `default` and `full` there used `whole`.

## Files

| File | Purpose |
|---|---|
| `common.py` | bank access, example construction, augmentation, metrics, schedules |
| `remask_bank.py` | whole-brain mask bank |
| `verify_bank.py` | bank checks |
| `train_coarse.py`, `train_stage2.py`, `train_stage3.py` | the three stages |
| `evaluate_regions.py` | region-stratified benchmark |
| `run_v2.sh` | end-to-end launcher |
