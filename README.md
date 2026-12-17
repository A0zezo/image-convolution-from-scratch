# image-convolution-from-scratch

2-D convolution written twice in numpy: naive loops, and im2col where the windows become a matrix
product. Plus max pooling and Sobel edge detection built on the same code. Both convolution versions
must agree exactly, and the demo shows what the vectorised one buys.

## Layout

```
convlib/conv.py       conv2d, conv2d_im2col, max_pool2d, sobel_edges
tests/test_conv.py    7 tests: identity kernel, blur, agreement across stride and padding, shapes
demo.py               the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
         image    kernel   naive ms   im2col ms  speedup   max diff
    64x64          3x3         19.8         0.6    33.9x    1.8e-15
   128x128         3x3         69.3         1.2    58.9x    3.6e-15
   256x256         3x3        253.8         3.0    85.2x    3.6e-15
   256x256         7x7        259.5         9.8    26.4x    1.1e-14
   512x512         5x5       1034.2        21.3    48.6x    7.1e-15

pooling halves the picture, and Sobel finds the edges in it
  input (64, 64), after 2x2 max pooling (32, 32)
  Sobel magnitude: max 4.24 at column 32, mean 0.312
  the flat left region has no gradient: max 0.000
```

`python -m pytest -q`:

```
7 passed in 0.06s
```

## What the numbers say

- im2col is 34 to 85 times faster on 3x3 kernels and 26 times on a 7x7, and the two versions agree to
  about 1e-14, which is float64 rounding on different summation orders.
- The gap grows with image size because the naive version pays Python loop overhead per output pixel:
  253.8 ms against 3.0 ms at 256x256 with a 3x3 kernel.
- Max pooling halves a 64x64 image to 32x32, and Sobel on a synthetic image with a vertical edge peaks
  at 4.24 exactly at the edge column while the flat region stays at 0.0.

## Limits

- Single-channel images, single kernel, no batch dimension, no channels-last layout.
- Odd kernels only, symmetric zero padding only, no dilation or groups.
- No backward pass, so this is inference arithmetic rather than a training layer.
- im2col materialises the unrolled windows, which costs memory proportional to output pixels times
  kernel area. A real library uses a blocked or FFT-based algorithm for large kernels.
