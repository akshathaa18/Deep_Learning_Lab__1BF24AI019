import numpy as np

np.random.seed(42)
sequence = np.array([[0.2, 0.1], [0.4, 0.3], [0.6, 0.5]])
input_size, hidden_size = 2, 3
Wx = np.random.randn(input_size, hidden_size) * 0.1
Wh = np.random.randn(hidden_size, hidden_size) * 0.1
b = np.zeros(hidden_size)
h = np.zeros(hidden_size)

for t, x in enumerate(sequence):
    h = np.tanh(x @ Wx + h @ Wh + b)
    print(f"Hidden state at time {t+1}: {h}")
print("Final hidden state:", h)
