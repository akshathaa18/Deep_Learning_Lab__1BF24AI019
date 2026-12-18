# 01 – Hugging Face, CNN and CIFAR-10

## Objectives
- Understand the Hugging Face Hub, datasets, and model cards.
- Load an image dataset and inspect its labels.
- Understand convolution, max pooling, kernel size, stride, and padding.
- Train and evaluate a CNN on CIFAR-10.

## Files
- `cifar10_cnn.py` – starter implementation using torchvision.
- `numpy_convolution_demo.py` – small NumPy demonstration of a 2-D valid convolution.

## Run
```bash
pip install torch torchvision matplotlib
python numpy_convolution_demo.py
python cifar10_cnn.py
```

The first CIFAR-10 run downloads the dataset. Training time depends on hardware. The script uses a small number of epochs by default; increase `EPOCHS` after confirming that it runs.
