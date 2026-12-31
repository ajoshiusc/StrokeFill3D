# Changelog

## 1.0.0

First stable release.

**Model and command**
- Three-scale (4 mm → 2 mm → 1 mm) 3D rectified-flow model for filling lesions in T1 MRI, run with `strokefill-inpaint`. Weights are published on Hugging Face (`ajoshimlmodels/strokefill3d-hierarchical-rf-v1`) and unchanged by this release.
- Preprocessing runs in Python: SynthStrip brain extraction, N4 bias correction and affine registration to the MNI152NLin2009aSym 1 mm template. ANTs, FSL, FreeSurfer and Docker are not needed.

**Changes in this release**
- `--contralateral component` is now the default: each one-sided lesion component whose mirror region is largely intact is guided by the opposite hemisphere. On a 30-subject held-out benchmark it lowered mean error from 0.115 to 0.106. `--contralateral whole` restores the previous behaviour bit for bit.
- New inference options: `--contralateral {component,whole,off}`, `--coarse-readout`, `--stage2-endpoint-step`, `--stage3-endpoint-step` and `--save-guide`.
- Reuse of a saved preparation now checks that the brain mask and template match.
- Experimental whole-brain retraining code and benchmark in `experiments/hierarchical_rf_v2` (not the default; weights not published).
- Documentation: user guide with benchmark results, run times, the per-cohort data table, and third-party credits and citations in `NOTICE`.

Research software, not validated for clinical use.
