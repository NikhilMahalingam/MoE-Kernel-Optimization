import csv
from pathlib import Path

import numpy as np
import pytest

from benchmarks.benchmark_replay import benchmark, check_output, configurations
from benchmarks.workloads import cases, routes, routing, synthetic
from moe_opencl.clblast import load_sgemm
from moe_opencl.gpu import moe_grouped_gpu
from moe_opencl.opencl_setup import setup_opencl


def test_coverage():
    rng = np.random.default_rng(42)
    workloads = list(cases("coverage"))
    assert len(workloads) == len(set(workloads))
    for T, E, active, skew in workloads:
        ids = routing(T, active, skew, rng)
        assert len(ids) == T
        assert 0 <= ids.min() <= ids.max() < E
        assert len(np.unique(ids)) == active


def test_row_error():
    expected = np.array([[1e5, 0], [1, 0], [0, 0]], dtype=np.float32)
    ids = np.array([0, 1, -1])
    actual = expected.copy()
    actual[0, 1] = 0.001
    assert not check_output(actual, expected, ids)[2]
    actual[1, 1] = 0.01
    with pytest.raises(ValueError):
        check_output(actual, expected, ids)
    actual[2, 1] = 1e-8
    with pytest.raises(AssertionError):
        check_output(actual, expected, ids)


@pytest.mark.parametrize("tile", [8, 12, 16])
def test_tuning(opencl, tile):
    runtime = setup_opencl(tile=tile, device_name=opencl[1].device.name)
    case = next(synthetic("tuning", limit=1, D=19, F=35))
    runs = list(configurations(["gemm", "hybrid", "grouped_hybrid"], [2, 8, 16]))
    rows = list(benchmark(runtime, case, runs, warmup=0, repeats=1))
    assert len(rows) == 7
    assert all(row[-1] for row in rows)


def test_clblast(opencl):
    try:
        load_sgemm()
    except RuntimeError:
        pytest.skip("CLBlast not installed")

    #Nonzero offsets and an empty expert
    rng = np.random.default_rng(42)
    ids = np.array([0, 2, -1, 2, 0, 2], dtype=np.int32)
    X = rng.random((6, 19), dtype=np.float32)
    W1 = rng.random((3, 35, 19), dtype=np.float32)
    W2 = rng.random((3, 19, 35), dtype=np.float32)
    weights = rng.random(6, dtype=np.float32)
    args = (X, W1, W2, ids, weights)
    expected, _ = moe_grouped_gpu(*opencl, *args, method="gemm")
    actual, _ = moe_grouped_gpu(*opencl, *args, method="clblast")
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("subfolder", ["", "capacity"])
def test_saved_routes(subfolder):
    folder = Path(__file__).resolve().parents[1] / "results" / "traces" / subfolder
    with (folder / "manifest.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))

    for row, case in zip(rows, routes(folder, D=4, F=8), strict=True):
        name, X, _, _, ids, weights, _ = case
        assert name == row["file"]
        assert len(X) == len(ids) == len(weights) == int(row["tokens"])
        assert np.all((weights >= 0) & (weights <= 1))
        assert np.sum(ids == -1) == int(row["dropped"])
        counts = np.bincount(ids[ids >= 0], minlength=8)
        np.testing.assert_array_equal(counts, [int(row[f"E{e}"]) for e in range(8)])
