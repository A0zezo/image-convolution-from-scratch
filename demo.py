"""The same convolution two ways, and what each costs."""
import time

import numpy as np

from convlib import conv2d, conv2d_im2col, max_pool2d, sobel_edges

rng = np.random.default_rng(0)
print(f"{'image':>14}{'kernel':>10}{'naive ms':>11}{'im2col ms':>12}{'speedup':>9}{'max diff':>11}")
for size, k in ((64, 3), (128, 3), (256, 3), (256, 7), (512, 5)):
    image = rng.normal(size=(size, size))
    kernel = rng.normal(size=(k, k))
    t0 = time.perf_counter()
    a = conv2d(image, kernel, padding=k // 2)
    naive_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    b = conv2d_im2col(image, kernel, padding=k // 2)
    im2col_ms = (time.perf_counter() - t0) * 1000
    print(f"{size:>6}x{size:<7}{k:>6}x{k:<3}{naive_ms:>11.1f}{im2col_ms:>12.1f}"
          f"{naive_ms / im2col_ms:>8.1f}x{np.abs(a - b).max():>11.1e}")

print()
print("pooling halves the picture, and Sobel finds the edges in it")
image = np.zeros((64, 64))
image[:, 32:] = 1.0
image[20:40, 10:25] = 0.5
pooled = max_pool2d(image, 2)
edges = sobel_edges(image)
print(f"  input {image.shape}, after 2x2 max pooling {pooled.shape}")
print(f"  Sobel magnitude: max {edges.max():.2f} at column {int(edges.argmax() % edges.shape[1])}, "
      f"mean {edges.mean():.3f}")
print(f"  the flat left region has no gradient: max {edges[:, :5].max():.3f}")
