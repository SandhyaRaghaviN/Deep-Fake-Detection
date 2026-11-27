"""Independent NumPy forward pass of Meso4 written directly in Keras conventions.

Used only to verify the PyTorch port: it consumes the raw HDF5 tensors in their original Keras
layout (channels-last activations, (kh, kw, in, out) kernels, (in, out) dense kernels), so a
transposition or flatten-order mistake in the port shows up as a mismatch.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .mesonet import _param, keras_layer_order, read_keras_h5


def _conv_same(x, k, b):
    """x (H, W, Cin), k (kh, kw, Cin, Cout), stride 1, 'same' zero padding."""
    kh, kw = k.shape[:2]
    xp = np.pad(x, ((kh // 2, kh // 2), (kw // 2, kw // 2), (0, 0)))
    win = sliding_window_view(xp, (kh, kw), axis=(0, 1))          # (H, W, Cin, kh, kw)
    return np.einsum("hwcij,ijco->hwo", win, k, optimize=True) + b


def _bn(x, gamma, beta, mean, var, eps=1e-3):
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


def _maxpool(x, p):
    h, w, c = x.shape
    return x.reshape(h // p, p, w // p, p, c).max(axis=(1, 3))


def keras_forward(rgb_uint8: np.ndarray, weights: dict | None = None, h5_path=None) -> float:
    """Return the sigmoid output (score for REAL) for one 256x256 RGB uint8 image."""
    w = weights if weights is not None else read_keras_h5(h5_path)
    order = keras_layer_order(w)
    x = rgb_uint8.astype(np.float64) / 255.0
    for conv, bn, pool in zip(order["conv"], order["bn"], (2, 2, 2, 4)):
        x = np.maximum(_conv_same(x, _param(w, conv, "kernel"), _param(w, conv, "bias")), 0)
        x = _bn(x, _param(w, bn, "gamma"), _param(w, bn, "beta"),
                _param(w, bn, "moving_mean"), _param(w, bn, "moving_variance"))
        x = _maxpool(x, pool)
    y = x.reshape(-1)                                                 # (8, 8, 16) row-major
    d1, d2 = order["dense"]
    y = y @ _param(w, d1, "kernel") + _param(w, d1, "bias")
    y = np.where(y > 0, y, 0.1 * y)
    y = y @ _param(w, d2, "kernel") + _param(w, d2, "bias")
    return float(1.0 / (1.0 + np.exp(-y[0])))
