import numba
import numpy as np
import pytest

import tdgl
from tdgl.solver import screening
from tdgl.solver.options import SolverOptionsError


@numba.njit(fastmath=True, parallel=True)
def _reference(J_site, site_areas, sites, edge_centers, A_induced):
    # The kernel before the rewrite.
    for i in numba.prange(edge_centers.shape[0]):
        for k in range(J_site.shape[1]):
            tmp = 0.0
            for j in range(J_site.shape[0]):
                dx = edge_centers[i, 0] - sites[j, 0]
                dy = edge_centers[i, 1] - sites[j, 1]
                dr = np.sqrt(dx * dx + dy * dy)
                tmp += J_site[j, k] * site_areas[j] / dr
            A_induced[i, k] = tmp


def _inputs(n, m, seed=0):
    rng = np.random.default_rng(seed)
    J_site = rng.normal(size=(n, 2))
    site_areas = rng.random(n)
    sites = rng.random((n, 2))
    edge_centers = 1.3 * rng.random((m, 2))
    return J_site, site_areas, sites, edge_centers


# m covers partial edge blocks.
@pytest.mark.parametrize(
    "n, m", [(1, 1), (3, 2), (5, 3), (200, 64), (200, 65), (200, 130)]
)
def test_A_induced_numba_matches_reference(n, m):
    args = _inputs(n, m)
    expected = np.empty((m, 2))
    _reference(*args, expected)
    actual = np.full((m, 2), np.nan)
    screening.get_A_induced_numba(*args, actual)
    # Bitwise equal where LLVM fuses the reference the same way, as on arm64.
    assert np.max(np.abs(actual - expected)) <= 1e-14 * np.max(np.abs(expected))


def test_A_induced_numba_non_contiguous_inputs():
    J_site, site_areas, sites, edge_centers = _inputs(100, 77, seed=1)
    expected = np.empty((77, 2))
    _reference(J_site, site_areas, sites, edge_centers, expected)
    actual = np.empty((77, 2))
    screening.get_A_induced_numba(
        np.asfortranarray(J_site),
        site_areas,
        np.asfortranarray(sites),
        np.asfortranarray(edge_centers),
        actual,
    )
    assert np.max(np.abs(actual - expected)) <= 1e-14 * np.max(np.abs(expected))


def _cuda_available():
    if screening.cupy is None:
        return False
    try:
        return screening.cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _cuda_available(), reason="CuPy with a CUDA device required")
@pytest.mark.parametrize("n, m", [(1, 1), (300, 255), (300, 257), (1000, 600)])
def test_A_induced_cupy_matches_numba(n, m):
    cupy = screening.cupy
    args = _inputs(n, m, seed=2)
    expected = np.empty((m, 2))
    _reference(*args, expected)
    actual = cupy.empty((m, 2))
    screening.get_A_induced_cupy(*(cupy.asarray(a) for a in args), actual)
    actual = cupy.asnumpy(actual)
    assert np.max(np.abs(actual - expected)) <= 1e-13 * np.max(np.abs(expected))


# n = 3000 cuts the sites into chunks, m = 257 leaves a partial block.
@pytest.mark.skipif(not _cuda_available(), reason="CuPy with a CUDA device required")
@pytest.mark.parametrize("n, m", [(1, 1), (300, 257), (3000, 600)])
def test_A_induced_cupy_df64_matches_numba(n, m):
    cupy = screening.cupy
    args = _inputs(n, m, seed=3)
    expected = np.empty((m, 2))
    _reference(*args, expected)
    actual = cupy.empty((m, 2))
    screening.get_A_induced_cupy(
        *(cupy.asarray(a) for a in args), actual, precision="df64"
    )
    actual = cupy.asnumpy(actual)
    assert np.max(np.abs(actual - expected)) <= 1e-12 * np.max(np.abs(expected))


def test_screening_precision_options():
    with pytest.raises(SolverOptionsError, match="screening_precision must be"):
        tdgl.SolverOptions(solve_time=1, screening_precision="float32").validate()
    with pytest.raises(SolverOptionsError, match="requires gpu=True"):
        tdgl.SolverOptions(solve_time=1, screening_precision="df64").validate()
