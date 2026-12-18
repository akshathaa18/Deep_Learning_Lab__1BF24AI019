# Experiment guide

## Models
1. Plain CNN: standard convolution and pooling layers.
2. Residual CNN: skip connections help information and gradients pass through deeper networks.
3. Augmentation + Batch Normalization: augmentation varies training images; batch normalization stabilizes intermediate activations.
4. Transfer learning: reuse features learned by MobileNetV2 on a large image dataset.
5. Partial fine-tuning: unfreeze selected later layers and train them with a small learning rate.

## Suggested observations
- Compare training time and test accuracy.
- Note whether pretrained weights were used.
- Record image size, batch size, optimizer, learning rate, and epochs.
- Explain that augmentation does not guarantee higher accuracy in every short run.
