# 03 – AG News Text Classification with CNN

## Objective
Classify news headlines and descriptions into four categories using convolutional neural networks for text.

## Recorded results from the previous experiment

| Model | Accuracy |
|---|---:|
| Baseline CNN | 91.09% |
| Multi-kernel CNN | 91.12% |
| Character-word CNN | 90.93% |

These are the previously recorded results. Your results may differ depending on preprocessing, split, random seed, and training settings.

## Run
Install the packages in the root `requirements.txt`, then:
```bash
python ag_news_baseline.py
```
The script downloads AG News through `torchtext` only if the installed torchtext version supports that dataset API. If it fails due to a version mismatch, use the Hugging Face `datasets` package and adapt the loader.
