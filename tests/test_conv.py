import numpy as np
import pytest

from convlib import conv2d, conv2d_im2col, max_pool2d, sobel_edges


def test_identity_kernel_returns_the_image():
    image = np.arange(25, dtype=float).reshape(5, 5)
    kernel = np.zeros((3, 3))
    kernel[1, 1] = 1.0
    assert np.allclose(conv2d(image, kernel), image[1:-1, 1:-1])
    assert np.allclose(conv2d_im2col(image, kernel), image[1:-1, 1:-1])


def test_box_blur_averages_the_window():
    assert np.allclose(conv2d(np.ones((4, 4)), np.full((3, 3), 1 / 9)), 1.0)


def test_naive_and_im2col_agree_on_random_input():
    rng = np.random.default_rng(0)
    image = rng.normal(size=(20, 17))
    kernel = rng.normal(size=(5, 3))
    for stride in (1, 2):
        for padding in (0, 1, 2):
            a = conv2d(image, kernel, stride=stride, padding=padding)
            b = conv2d_im2col(image, kernel, stride=stride, padding=padding)
            assert a.shape == b.shape and np.allclose(a, b)


def test_output_shape_formula():
    image = np.zeros((10, 12))
    kernel = np.ones((3, 3))
    assert conv2d(image, kernel).shape == (8, 10)
    assert conv2d(image, kernel, padding=1).shape == (10, 12)
    assert conv2d(image, kernel, stride=2).shape == (4, 5)
    assert conv2d(image, kernel, stride=3, padding=1).shape == (4, 4)


def test_max_pool_takes_the_window_maximum():
    image = np.arange(1, 17, dtype=float).reshape(4, 4)
    assert np.allclose(max_pool2d(image, 2), [[6, 8], [14, 16]])
    assert max_pool2d(image, 2, stride=1).shape == (3, 3)


def test_sobel_finds_a_vertical_edge():
    image = np.zeros((9, 9))
    image[:, 5:] = 1.0
    magnitude = sobel_edges(image)
    assert magnitude[:, 4].max() > 3.0
    assert magnitude[:, 1].max() == 0.0


def test_validation():
    with pytest.raises(ValueError):
        conv2d(np.zeros((4, 4)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        conv2d(np.zeros((4, 4)), np.zeros((3, 3)), stride=0)
    with pytest.raises(ValueError):
        conv2d(np.zeros((4, 4)), np.zeros((3, 3)), padding=-1)
    with pytest.raises(ValueError):
        conv2d(np.zeros(4), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        max_pool2d(np.zeros((4, 4)), size=0)
