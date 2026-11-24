import numba
import numpy as np
from numba import types
from numba.extending import intrinsic

try:
    import cupy  # type: ignore
except ImportError:
    cupy = None


# No reassoc, so each output sums over sites in order, no arcp, so the two
# divides by the same distance stay divides, and no contract, so _fma below is
# the only fused multiply-add.
_FASTMATH = {"nnan", "ninf", "nsz"}


@intrinsic
def _fma(typingctx, a, b, c):
    # Pins the fusion that LLVM picks for dx * dx + dy * dy in the scalar
    # original kernel, so each term rounds the same however the loop vectorizes.
    sig = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, signature, args):
        return builder.fma(*args)

    return sig, codegen


# Edges per block. The inner loop runs over the edges in a block, so it has no
# reduction and vectorizes without reassociation.
_EDGE_BLOCK = 64


@numba.njit(fastmath=_FASTMATH, parallel=True)
def _A_induced_kernel(
    wx: np.ndarray,
    wy: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    ex: np.ndarray,
    ey: np.ndarray,
    A_induced: np.ndarray,
) -> None:
    n = sx.shape[0]
    m = ex.shape[0]
    for b in numba.prange((m + _EDGE_BLOCK - 1) // _EDGE_BLOCK):
        start = b * _EDGE_BLOCK
        stop = min(start + _EDGE_BLOCK, m)
        size = stop - start
        bx = ex[start:stop]
        by = ey[start:stop]
        ax = np.zeros(size)
        ay = np.zeros(size)
        for j in range(n):
            s = sx[j]
            t = sy[j]
            u = wx[j]
            v = wy[j]
            for i in range(size):
                dx = bx[i] - s
                dy = by[i] - t
                dr = np.sqrt(_fma(dy, dy, dx * dx))
                ax[i] += u / dr
                ay[i] += v / dr
        for i in range(size):
            A_induced[start + i, 0] = ax[i]
            A_induced[start + i, 1] = ay[i]


def get_A_induced_numba(
    J_site: np.ndarray,
    site_areas: np.ndarray,
    sites: np.ndarray,
    edge_centers: np.ndarray,
    A_induced: np.ndarray,
) -> None:
    """Calculates the induced vector potential on the mesh edges.

    Args:
        J_site: The current density on the sites, shape ``(n, 2)``
        site_areas: The mesh site areas, shape ``(n, )``
        sites: The mesh site coordinates, shape ``(n, 2)``
        edge_centers: The coordinates of the edge centers, shape ``(m, 2)``
        A_induced: The output array, shape ``(m, 2)``
    """
    assert J_site.ndim == 2
    assert J_site.shape[1] == 2
    assert sites.shape == J_site.shape
    assert edge_centers.ndim == 2
    assert edge_centers.shape[1] == 2
    if edge_centers.shape[0] == 0:
        return
    # Contiguous 1D inputs let the inner loop use vector loads.
    _A_induced_kernel(
        J_site[:, 0] * site_areas,
        J_site[:, 1] * site_areas,
        np.ascontiguousarray(sites[:, 0]),
        np.ascontiguousarray(sites[:, 1]),
        np.ascontiguousarray(edge_centers[:, 0]),
        np.ascontiguousarray(edge_centers[:, 1]),
        A_induced,
    )


_A_INDUCED_CUDA = r"""
extern "C" __global__ void get_A_induced(
    const double* __restrict__ w,
    const double* __restrict__ sites,
    const double* __restrict__ edge_centers,
    double* __restrict__ A_induced,
    const long long n,
    const long long m
) {
    extern __shared__ double tile[];
    double* tw = tile;
    double* ts = tile + 2 * blockDim.x;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = i < m;
    const double x = active ? edge_centers[2 * i] : 0.0;
    const double y = active ? edge_centers[2 * i + 1] : 0.0;
    double ax = 0.0;
    double ay = 0.0;
    for (long long start = 0; start < n; start += blockDim.x) {
        const long long j = start + threadIdx.x;
        if (j < n) {
            tw[2 * threadIdx.x] = w[2 * j];
            tw[2 * threadIdx.x + 1] = w[2 * j + 1];
            ts[2 * threadIdx.x] = sites[2 * j];
            ts[2 * threadIdx.x + 1] = sites[2 * j + 1];
        }
        __syncthreads();
        const long long count = min((long long)blockDim.x, n - start);
        if (active) {
            for (long long jj = 0; jj < count; jj++) {
                const double dx = x - ts[2 * jj];
                const double dy = y - ts[2 * jj + 1];
                const double dr = sqrt(fma(dy, dy, dx * dx));
                ax += tw[2 * jj] / dr;
                ay += tw[2 * jj + 1] / dr;
            }
        }
        __syncthreads();
    }
    if (active) {
        A_induced[2 * i] = ax;
        A_induced[2 * i + 1] = ay;
    }
}
"""

_A_induced_cuda_kernel = None
if cupy is not None:
    _A_induced_cuda_kernel = cupy.RawKernel(_A_INDUCED_CUDA, "get_A_induced")


def get_A_induced_cupy(
    J_site: "cupy.ndarray",
    site_areas: "cupy.ndarray",
    sites: "cupy.ndarray",
    edge_centers: "cupy.ndarray",
    A_induced: "cupy.ndarray",
    threads_per_block: int = 256,
) -> None:
    """Calculates the induced vector potential on the mesh edges.

    Each thread owns one edge and both vector components, and each block
    stages the sites through shared memory.

    Args:
        J_site: The current density on the sites, shape ``(n, 2)``
        site_areas: The mesh site areas, shape ``(n, )``
        sites: The mesh site coordinates, shape ``(n, 2)``
        edge_centers: The coordinates of the edge centers, shape ``(m, 2)``
        A_induced: The induced vector potential on the mesh edges,
            i.e. the output array, shape ``(m, 2)``.
        threads_per_block: The number of threads per CUDA block.
    """
    n = sites.shape[0]
    m = edge_centers.shape[0]
    if m == 0:
        return
    w = cupy.ascontiguousarray(J_site * site_areas[:, None], dtype=cupy.float64)
    sites = cupy.ascontiguousarray(sites, dtype=cupy.float64)
    edge_centers = cupy.ascontiguousarray(edge_centers, dtype=cupy.float64)
    assert A_induced.flags.c_contiguous and A_induced.dtype == cupy.float64
    num_blocks = (m + threads_per_block - 1) // threads_per_block
    _A_induced_cuda_kernel(
        (num_blocks,),
        (threads_per_block,),
        (w, sites, edge_centers, A_induced, np.int64(n), np.int64(m)),
        shared_mem=4 * threads_per_block * 8,
    )
