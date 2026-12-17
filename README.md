# StrokeFill3D

StrokeFill3D fills stroke lesions in 3D T1 brain MRI with an estimate of normal-appearing tissue. It uses a three-scale (4 mm → 2 mm → 1 mm) 3D rectified-flow model.

> Research software, not validated for clinical use. The filled tissue is a plausible estimate. It cannot recover the patient's actual pre-stroke anatomy.

![Three-scale hierarchical rectified-flow architecture](docs/images/hierarchical_rf_pipeline.svg)

## Install

You need Python 3.10 or newer. A CUDA GPU is recommended.

```bash
git clone https://github.com/ajoshiusc/StrokeFill3D.git
cd StrokeFill3D

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e '.[preprocess]'
```

On Linux this installs PyTorch 2.6 with CUDA support. If you need a different CUDA build, install it first from the [PyTorch site](https://pytorch.org/get-started/previous-versions/#v260), for example `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118`, and then run the last command.

Run `source .venv/bin/activate` in each new terminal before using the commands below.

## Quick start

```bash
strokefill-inpaint \
  --image T1.nii.gz \
  --lesion-mask lesion_mask.nii.gz \
  --labels 1 \
  --output inpainted_MNI_T1.nii.gz
```

The command skull-strips the T1, applies bias correction, aligns it to the MNI template, and fills the lesion. On first use it downloads the model from [Hugging Face](https://huggingface.co/ajoshimlmodels/strokefill3d-hierarchical-rf-v1). The output is in MNI space. Preprocessing files are saved in `inpainted_MNI_T1.nii.gz.prepared/`. Check them before using the result.

The lesion mask must be aligned with the T1 in physical space, not just the same array size.

## Example

A synthetic lesion on an intact scan, so the true tissue is known. Columns: reference, masked input, earlier RF96 model, this model, and an external comparator.

![Simulated cortical lesion example](docs/images/hierarchical_simulated_example.png)

## Documentation

- [User guide](docs/HIERARCHICAL_RF.md): options, outputs, offline use, limitations
- [Training](experiments/hierarchical_rf_v1/README.md): training the hierarchical model
- [Data handling](docs/DATA.md)
- [Archived notes](docs/archive/README.md): earlier models and experiments

## License

Apache-2.0. MRI data and checkpoints are not stored in this repository. See [NOTICE](NOTICE) for third-party components.
