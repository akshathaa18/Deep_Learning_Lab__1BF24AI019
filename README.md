# Deep Learning Lab

This repository contains Python implementations and experiment notes for Deep Learning laboratory topics.

## Repository structure

1. **01_HuggingFace_CNN_CIFAR10** – dataset loading, convolution and pooling concepts, and a CIFAR-10 CNN experiment.
2. **02_CNN_Residual_Transfer_Learning** – plain CNN, residual CNN, data augmentation/batch normalization, and MobileNetV2 transfer learning.
3. **03_AG_News_CNN** – text classification using CNN variants.
4. **04_NumPy_RNN_MFCC** – a NumPy-based RNN exercise and MFCC spoken-digit classification notes.

## Environment

Recommended: Python 3.10–3.12. Install dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Some experiments may require a working PyTorch/torchvision installation. Install the build appropriate for your operating system from the official PyTorch installation selector.

## Run

Open each folder's README before running its script. Dataset downloads and training can take time. Results recorded in the documentation are from the author's previous runs and may vary with random seeds, hardware, and library versions.

## Notes

- Do not commit virtual environments, downloaded datasets, model checkpoints, or private credentials.
- Update paths and dataset locations for your computer.
- Add your own screenshots and output logs after rerunning each experiment.
