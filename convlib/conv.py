"""2-D convolution and pooling in numpy, written twice: naive loops and im2col.

Both versions must agree exactly. The naive one makes the definition obvious; the im2col one turns
the convolution into a single matrix product, which is how real libraries do it.
"""
from __future__ import annotations

import numpy as np


def _check(image, kernel, stride, padding):
    image = np.asarray(image, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    if image.ndim != 2 or kernel.ndim != 2:
        raise ValueError("image and kernel must be 2-D")
    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("kernel sides must be odd")
    if stride < 1:
        raise ValueError("stride must be at least 1")
    if padding < 0:
        raise ValueError("padding must be non-negative")
    return image, kernel


def _pad(image, padding):
    return image if padding == 0 else np.pad(image, padding, mode="constant")


def conv2d(image, kernel, stride: int = 1, padding: int = 0):
    """Direct convolution: for every output position, multiply and add."""
    image, kernel = _check(image, kernel, stride, padding)
    padded = _pad(image, padding)
    k_rows, k_cols = kernel.shape
    out_rows = (padded.shape[0] - k_rows) // stride + 1
    out_cols = (padded.shape[1] - k_cols) // stride + 1
    out = np.zeros((out_rows, out_cols))
    for i in range(out_rows):
        for j in range(out_cols):
            window = padded[i * stride:i * stride + k_rows, j * stride:j * stride + k_cols]
            out[i, j] = np.sum(window * kernel)
    return out


def conv2d_im2col(image, kernel, stride: int = 1, padding: int = 0):
    """The same convolution as one matrix product over unrolled windows."""
    image, kernel = _check(image, kernel, stride, padding)
    padded = _pad(image, padding)
    k_rows, k_cols = kernel.shape
    out_rows = (padded.shape[0] - k_rows) // stride + 1
    out_cols = (padded.shape[1] - k_cols) // stride + 1
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k_rows, k_cols))
    windows = windows[::stride, ::stride]
    columns = windows.reshape(out_rows * out_cols, k_rows * k_cols)
    return (columns @ kernel.ravel()).reshape(out_rows, out_cols)


def max_pool2d(image, size: int = 2, stride: int | None = None):
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError("image must be 2-D")
    if size < 1:
        raise ValueError("size must be at least 1")
    stride = size if stride is None else stride
    if stride < 1:
        raise ValueError("stride must be at least 1")
    out_rows = (image.shape[0] - size) // stride + 1
    out_cols = (image.shape[1] - size) // stride + 1
    out = np.zeros((out_rows, out_cols))
    for i in range(out_rows):
        for j in range(out_cols):
            out[i, j] = image[i * stride:i * stride + size, j * stride:j * stride + size].max()
    return out


def sobel_edges(image):
    """Gradient magnitude from the two Sobel kernels."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float)
    gx = conv2d_im2col(image, kx, padding=1)
    gy = conv2d_im2col(image, ky, padding=1)
    return np.sqrt(gx ** 2 + gy ** 2)
