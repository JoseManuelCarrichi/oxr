import numpy as np

from experiments.weight_quant.quantize_oxr import (
    quantize_int4_grouped,
    quantize_int8_per_row,
    relative_rmse,
)


def test_int8_per_row_reconstructs_a_smooth_matrix():
    rng = np.random.default_rng(0)
    weight = rng.normal(0, 0.02, size=(64, 256)).astype(np.float32)
    restored, nbytes = quantize_int8_per_row(weight)
    assert restored.shape == weight.shape
    assert nbytes < weight.nbytes
    assert relative_rmse(weight, restored) < 0.02


def test_int4_grouped_uses_about_four_bits_per_weight():
    rng = np.random.default_rng(1)
    weight = rng.normal(0, 0.02, size=(32, 256)).astype(np.float32)
    restored, nbytes = quantize_int4_grouped(weight, group=128)
    assert restored.shape == weight.shape
    assert nbytes < weight.size  # less than one byte per weight
    assert relative_rmse(weight, restored) < 0.2


def test_int4_pads_columns_that_are_not_a_group_multiple():
    weight = np.ones((4, 130), dtype=np.float32)
    restored, _ = quantize_int4_grouped(weight, group=128)
    assert restored.shape == weight.shape
    assert relative_rmse(weight, restored) < 1e-6
