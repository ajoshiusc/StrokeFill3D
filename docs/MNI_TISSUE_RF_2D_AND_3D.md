# MNI tissue-conditioned RF follow-up

## 2D experiment

The 2D ablation compared three rectified-flow objectives with and without
MNI152NLin2009aSym gray-matter, white-matter, and CSF probability channels.
Each arm used 2,500 updates, the same 1,024 lesion-free target patches, real
lesion-shaped synthetic masks, matched initialization, and two identical
validation noise seeds. Validation used 64 synthetic holes from held-out
subjects (16 patches per dataset across primary stroke cohort, external surgical cohort, external clinical cohort, and external validation cohort).

| Objective | MNI tissue maps | Masked MAE ↓ | Gradient MAE ↓ | Masked SSIM ↑ |
|---|---:|---:|---:|---:|
| Current clean-image loss | No | 0.2995 | 0.1262 | 0.3879 |
| Uniform clean-image loss | No | 0.2515 | **0.1108** | 0.4508 |
| Direct velocity | No | 0.2753 | 0.1385 | 0.4038 |
| Current clean-image loss | Yes | 0.2771 | 0.1224 | 0.4251 |
| **Uniform clean-image loss** | **Yes** | **0.2395** | 0.1118 | **0.4649** |
| Direct velocity | Yes | 0.2402 | 0.1333 | 0.4494 |

The uniform clean-image loss improved all three metrics over the current loss
without primary stroke cohort inputs. Adding tissue maps gave a further aggregate improvement
in MAE and SSIM, with nearly unchanged gradient error. The tissue-map benefit
varied by dataset: external clinical cohort and external validation cohort improved; primary stroke cohort and external surgical cohort were slightly
mixed. The sample is small (two held-out participants per dataset), so this is
promising evidence for a 3D run, not proof of generalization or anatomical
recovery in real lesions.

The uniform clean-image loss multiplies the squared velocity residual by
`(1-t)^2`, which cancels its implicit `1/(1-t)^2` clean-image error weighting.
It retains the same clean-image prediction head, RF path, and Euler sampler.

## 3D run

`configs/mixed_rf_4090_tissue.yaml` is a separate 96³ experiment configuration.
It conditions on the three probability maps aligned to the training grid and
uses the uniform clean-image loss. A fresh run warm-starts from the previous
trained 96³ clean-image RF checkpoint. The six original channels are copied;
the three new tissue-map input weights start at zero. The optimizer and EMA
are new. Existing run directories and checkpoints remain untouched.

The shared maps are stored in
`$STROKEFILL_DATA_ROOT/priors/mni152nl09asym1mm/`. Their NIfTI
shape, affine, values, and hashes are checked. Training, fixed validation, and
inference use the same maps. A preflight run verifies checkpoint expansion,
prior crops, training, generation validation, and saving before a long run.

On the training computer, set `STROKEFILL_DATA_ROOT` and `STROKEFILL_RUN_ROOT` to writable locations, then run a fresh preflight and the long run:

```bash
git pull --ff-only
python -m pip install -e . --no-deps

PREFLIGHT="/tmp/strokefill_tissue_preflight_$(hostname)_$(date +%Y%m%d_%H%M%S)"
bash scripts/train_mixed_rf_tissue_4090.sh "$PREFLIGHT" --preflight

RUN="${STROKEFILL_RUN_ROOT:-$PWD/runs}/mixed_rf96_tissue_$(hostname)_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
printf '%s\n' "$RUN"
bash scripts/train_mixed_rf_tissue_4090.sh "$RUN" 2>&1 | tee "$RUN/train.log"
```

Resume with the same printed `RUN` path and `--resume`. The new output
directory is separate from the earlier 3D run. The default is 120,000 new
updates after warm-starting from the old best checkpoint; changing the source
checkpoint or tissue maps creates a different run identity.

The first trained long run should be judged on its held-out synthetic masks
for every domain, especially sulcal structure and high-frequency texture.
Real-lesion outputs have no hidden ground truth and require visual plausibility
review; this experiment does not establish recovery of the patient's original
anatomy.
