# 04 – NumPy RNN and MFCC Spoken Digits

## Objectives
- Understand recurrent neural networks and hidden-state updates.
- Implement a small RNN forward pass and backpropagation concepts with NumPy.
- Extract MFCC features from audio and classify spoken digits.

## Recorded results
- NumPy RNN gradient-check maximum relative error: `5.903e-10`
- MFCC spoken-digit experiment accuracy: `81.17%`

These are previously recorded experiment results. Re-running with different splits, features, or random seeds may change them.

## Files
- `numpy_rnn_forward.py` – simple RNN forward-pass demonstration.
- `mfcc_classification_template.py` – MFCC extraction and classifier template; expects your own audio dataset arranged by class.
