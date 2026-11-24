import numba
import numpy as np
from numba import types
from numba.extending import intrinsic

try:
    import cupy  # type: ignore
    import cupyx  # type: ignore
except ImportError:
    cupy = None
    cupyx = None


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


get_A_induced_cupy = None

if cupy is not None:

    @cupyx.jit.rawkernel()
    def get_A_induced_cupy(
        J_site: cupy.ndarray,
        site_areas: cupy.ndarray,
        sites: cupy.ndarray,
        edge_centers: cupy.ndarray,
        A_induced: cupy.ndarray,
    ) -> None:
        """Calculates the induced vector potential on the mesh edges.

        Args:
            J_site: The current density on the sites, shape ``(n, )``
            site_areas: The mesh site areas, shape ``(n, )``
            sites: The mesh site coordinates, shape ``(n, 2)``
            edge_centers: The coordinates of the edge centers, shape ``(m, 2)``
            A_induced: The induced vector potential on the mesh edges,
                i.e. the output array, shape ``(m, 2)``.
        """
        i, k = cupyx.jit.grid(2)
        if i < edge_centers.shape[0] and k < J_site.shape[1]:
            tmp = 0.0
            for j in cupyx.jit.range(sites.shape[0]):
                dx = edge_centers[i, 0] - sites[j, 0]
                dy = edge_centers[i, 1] - sites[j, 1]
                dr = cupy.sqrt(dx * dx + dy * dy)
                tmp += J_site[j, k] * site_areas[j] / dr
            A_induced[i, k] = tmp
