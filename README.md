# StrokeFill3D

StrokeFill3D fills stroke lesions in 3D T1 brain MRI with an estimate of normal-appearing tissue. It uses a three-scale (4 mm → 2 mm → 1 mm) 3D rectified-flow model.

> Research software, not validated for clinical use. The filled tissue is a plausible estimate. It cannot recover the patient's actual pre-stroke anatomy.

![Three-scale hierarchical rectified-flow architecture](docs/images/hierarchical_rf_pipeline.svg)

## Install

Requires Python 3.10 or newer and PyTorch 2.6 or newer. A CUDA GPU is recommended.

```bash
git clone https://github.com/ajoshiusc/StrokeFill3D.git
cd StrokeFill3D

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e '.[preprocess]'
```

**Older NVIDIA drivers:** the default PyTorch from pip needs CUDA 13, which requires driver 580 or newer. Run `nvidia-smi`. If the reported CUDA version is below 13, install a CUDA 12 build of PyTorch **before** the last command:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```

To confirm the GPU is detected, `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

Run `source .venv/bin/activate` in each new terminal before using the commands below.

After pulling updates to an existing checkout, refresh the editable install so its command-line tools match the source:

```bash
source .venv/bin/activate
python -m pip install -e '.[preprocess]'
```

## Quick start

```bash
strokefill-inpaint \
  --image T1.nii.gz \
  --lesion-mask lesion_mask.nii.gz \
  --output inpainted_MNI_T1.nii.gz
```

The command skull-strips the T1, applies bias correction, aligns it to the MNI template, and fills the lesion. It automatically downloads the latest published model from [Hugging Face](https://huggingface.co/ajoshimlmodels/strokefill3d-hierarchical-rf-v1). The output is in MNI space. Preprocessing files are saved in `inpainted_MNI_T1.nii.gz.prepared/`. Check them before using the result.

The lesion mask must be aligned with the T1 in physical space, not just the same array size.

## Model weights

By default the command checks Hugging Face for the latest release and reuses cached weights when they match. All three checkpoints come from the same revision. The current bundle uses the established coarse and middle stages and a newer 1 mm fine stage. That fine stage was selected at update 19,000 of a 20,000-update run using 4,080 training scans from 10 cohorts (counts per cohort and split are in the [user guide](docs/HIERARCHICAL_RF.md#data)). The repository stores inference weights only; training state and subject-level files are not included.

To use another model repository, pass `--model-repo REPOSITORY_ID` or set `STROKEFILL3D_MODEL_REPO`. Pin a published revision with `--revision COMMIT_OR_TAG`. To use an offline copy, pass `--model-dir DIR` with `coarse/best.pt`, `stage2/best.pt`, and `stage3/best.pt`.

## Example

A synthetic lesion on an intact scan from the subject-disjoint held-out set, so the true tissue is known. Columns: reference, masked input, this model (published weights, default settings), and a 2.5D diffusion baseline.

![Simulated lesion example](docs/images/hierarchical_simulated_example.png)

## Results

On a held-out benchmark of 30 subjects with synthetic lesions of eight kinds, the default `--contralateral component` setting lowered mean error inside the fill from 0.115 to 0.106 compared with the earlier behaviour, and error deep inside large fills from 0.183 to 0.154. On five held-out synthetic cases, one per cohort, it had lower error than a 2.5D diffusion baseline (0.118–0.200 against 0.142–0.280). Inference takes a few seconds on an RTX 4090 once the scan is preprocessed. Tables, figures, run times and limits are in the [Performance section of the user guide](docs/HIERARCHICAL_RF.md#performance).

## Documentation

- [User guide](docs/HIERARCHICAL_RF.md): options, outputs, offline use, limitations
- [Training](experiments/hierarchical_rf_v1/README.md): training the hierarchical model
- [Data handling](docs/DATA.md)
- [Archived notes](docs/archive/README.md): earlier models and experiments

## Third-party software and credits

Preprocessing uses SynthStrip for brain extraction, SimpleITK/ITK for N4 bias correction and registration, and the MNI152NLin2009aSym template from TemplateFlow. The model uses PyTorch and MONAI. Please cite the original authors. Citations, licenses and details are in the [user guide](docs/HIERARCHICAL_RF.md#third-party-software-and-credits) and in [NOTICE](NOTICE).

## Acknowledgements

Parts of the code, experiments and documentation were developed with assistance from Claude (Anthropic), under the authors' direction and review. The authors are responsible for the content.

## License

Apache-2.0. MRI data and checkpoints are not stored in this repository. See [NOTICE](NOTICE) for third-party components.
