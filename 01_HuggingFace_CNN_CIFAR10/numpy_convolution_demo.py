import numpy as np

image = np.array([
    [1, 2, 0, 1],
    [0, 1, 3, 2],
    [2, 1, 0, 1],
    [1, 0, 2, 3]
], dtype=float)

kernel = np.array([
    [1, 0],
    [0, -1]
], dtype=float)

out_h = image.shape[0] - kernel.shape[0] + 1
out_w = image.shape[1] - kernel.shape[1] + 1
output = np.zeros((out_h, out_w))

for i in range(out_h):
    for j in range(out_w):
        region = image[i:i+2, j:j+2]
        output[i, j] = np.sum(region * kernel)

print("Input image:\n", image)
print("Kernel:\n", kernel)
print("Valid convolution output:\n", output)
