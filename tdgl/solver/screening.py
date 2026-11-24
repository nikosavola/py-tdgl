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
                // One rsqrt and two fma cost less than sqrt and two divides.
                const double inv = rsqrt(fma(dy, dy, dx * dx));
                ax = fma(tw[2 * jj], inv, ax);
                ay = fma(tw[2 * jj + 1], inv, ay);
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

# Double-float ("df64") version of get_A_induced: each FP64 value is split into an
# unevaluated sum of two floats, so the pair terms run on the FP32 units, which
# consumer GPUs have at up to 64 times the FP64 rate. Each block sums its tile of
# sites in df64 and adds the tile sum to an FP64 accumulator. blockIdx.y picks a
# chunk of sites, and each chunk writes its own partial result. The _rn intrinsics
# keep NVRTC from contracting the error-free transforms into fma.
_A_INDUCED_DF64_CUDA = r"""
#define TPB 256

__device__ __forceinline__ void two_sum(float a, float b, float &s, float &e) {
    s = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
}

// Requires |a| >= |b| or a == 0.
__device__ __forceinline__ void fast_two_sum(float a, float b, float &s, float &e) {
    s = __fadd_rn(a, b);
    e = __fsub_rn(b, __fsub_rn(s, a));
}

// (x, y) in FP64 to (x hi, x lo, y hi, y lo) in floats.
__device__ __forceinline__ float4 split(const double2 v) {
    const float xh = __double2float_rn(v.x);
    const float yh = __double2float_rn(v.y);
    return make_float4(
        xh, __double2float_rn(v.x - (double)xh),
        yh, __double2float_rn(v.y - (double)yh)
    );
}

// The df64 difference (ah, al) - (bh, bl).
__device__ __forceinline__ void df64_sub(
    float ah, float al, float bh, float bl, float &h, float &l
) {
    float s, se, t, te;
    two_sum(ah, -bh, s, se);
    two_sum(al, -bl, t, te);
    se = __fadd_rn(se, t);
    fast_two_sum(s, se, s, se);
    se = __fadd_rn(se, te);
    fast_two_sum(s, se, h, l);
}

extern "C" __global__ void __launch_bounds__(TPB) get_A_induced_df64(
    const double2* __restrict__ w,
    const double2* __restrict__ sites,
    const double2* __restrict__ edge_centers,
    double* __restrict__ A_partial,
    const long long n,
    const long long m,
    const long long chunk
) {
    __shared__ float4 tw[TPB];
    __shared__ float4 ts[TPB];
    const long long i = (long long)blockIdx.x * TPB + threadIdx.x;
    const bool active = i < m;
    const long long first = blockIdx.y * chunk;
    const long long last = min(n, first + chunk);
    double* A = A_partial + 2 * m * blockIdx.y;
    const float4 e = split(active ? edge_centers[i] : make_double2(0.0, 0.0));
    double ax = 0.0;
    double ay = 0.0;
    for (long long start = first; start < last; start += TPB) {
        const long long j = start + threadIdx.x;
        if (j < last) {
            tw[threadIdx.x] = split(w[j]);
            ts[threadIdx.x] = split(sites[j]);
        }
        __syncthreads();
        const int count = (int)min((long long)TPB, last - start);
        float sx = 0.0f, sxe = 0.0f, sy = 0.0f, sye = 0.0f;
        for (int jj = 0; jj < count; jj++) {
            const float4 s = ts[jj];
            const float4 u = tw[jj];
            float dxh, dxl, dyh, dyl;
            df64_sub(e.x, e.y, s.x, s.y, dxh, dxl);
            df64_sub(e.z, e.w, s.z, s.w, dyh, dyl);
            // r^2 in df64.
            float px = __fmul_rn(dxh, dxh);
            float pxe = __fmaf_rn(dxh, dxh, -px);
            pxe = __fmaf_rn(__fmul_rn(2.0f, dxh), dxl, pxe);
            float py = __fmul_rn(dyh, dyh);
            float pye = __fmaf_rn(dyh, dyh, -py);
            pye = __fmaf_rn(__fmul_rn(2.0f, dyh), dyl, pye);
            float r2h, r2l;
            two_sum(px, py, r2h, r2l);
            r2l = __fadd_rn(r2l, __fadd_rn(pxe, pye));
            fast_two_sum(r2h, r2l, r2h, r2l);
            // 1 / r: residual h = 1 - r^2 y0^2 in df64 (1 - t is exact), then one
            // Halley step y = y0 (1 + h / 2 + 3 h^2 / 8).
            const float y0 = rsqrtf(r2h);
            const float q = __fmul_rn(y0, y0);
            const float qe = __fmaf_rn(y0, y0, -q);
            const float t = __fmul_rn(r2h, q);
            float te = __fmaf_rn(r2h, q, -t);
            te = __fmaf_rn(r2h, qe, te);
            te = __fmaf_rn(r2l, q, te);
            const float h = __fsub_rn(__fsub_rn(1.0f, t), te);
            const float c = __fmul_rn(__fmul_rn(y0, h), __fmaf_rn(0.375f, h, 0.5f));
            float yh, yl;
            fast_two_sum(y0, c, yh, yl);
            // w / r in df64, added to the tile sums with renormalization.
            float tx = __fmul_rn(u.x, yh);
            float txe = __fmaf_rn(u.x, yh, -tx);
            txe = __fmaf_rn(u.x, yl, __fmaf_rn(u.y, yh, txe));
            float ty = __fmul_rn(u.z, yh);
            float tye = __fmaf_rn(u.z, yh, -ty);
            tye = __fmaf_rn(u.z, yl, __fmaf_rn(u.w, yh, tye));
            float a, ae;
            two_sum(sx, tx, a, ae);
            ae = __fadd_rn(ae, __fadd_rn(sxe, txe));
            fast_two_sum(a, ae, sx, sxe);
            two_sum(sy, ty, a, ae);
            ae = __fadd_rn(ae, __fadd_rn(sye, tye));
            fast_two_sum(a, ae, sy, sye);
        }
        ax += (double)sx + (double)sxe;
        ay += (double)sy + (double)sye;
        __syncthreads();
    }
    if (active) {
        A[2 * i] = ax;
        A[2 * i + 1] = ay;
    }
}
"""

_DF64_THREADS = 256
# Site chunks hold at least this many sites, so the FP64 partial sums and their
# reduction stay small next to the pair work.
_DF64_MIN_CHUNK = 1024

_A_induced_cuda_kernel = None
_A_induced_df64_kernel = None
if cupy is not None:
    _A_induced_cuda_kernel = cupy.RawKernel(_A_INDUCED_CUDA, "get_A_induced")
    _A_induced_df64_kernel = cupy.RawKernel(_A_INDUCED_DF64_CUDA, "get_A_induced_df64")


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _get_A_induced_df64(
    w: "cupy.ndarray",
    sites: "cupy.ndarray",
    edge_centers: "cupy.ndarray",
    A_induced: "cupy.ndarray",
) -> None:
    n = sites.shape[0]
    m = edge_centers.shape[0]
    if n == 0:
        A_induced[:] = 0
        return
    tpb = _DF64_THREADS
    num_blocks = (m + tpb - 1) // tpb
    # Cut the sites into chunks until there are about 16 blocks per SM, since a
    # mesh of a few 10k sites has too few edges to fill the GPU on its own.
    num_sm = cupy.cuda.Device().attributes["MultiProcessorCount"]
    num_chunks = min(_ceil_div(16 * num_sm, num_blocks), max(1, n // _DF64_MIN_CHUNK))
    chunk = _ceil_div(_ceil_div(n, num_chunks), tpb) * tpb
    num_chunks = _ceil_div(n, chunk)
    out = A_induced if num_chunks == 1 else cupy.empty((num_chunks, m, 2))
    _A_induced_df64_kernel(
        (num_blocks, num_chunks),
        (tpb,),
        (w, sites, edge_centers, out, np.int64(n), np.int64(m), np.int64(chunk)),
    )
    if num_chunks > 1:
        # A fixed-order sum, so the result does not depend on scheduling.
        cupy.sum(out, axis=0, out=A_induced)


def get_A_induced_cupy(
    J_site: "cupy.ndarray",
    site_areas: "cupy.ndarray",
    sites: "cupy.ndarray",
    edge_centers: "cupy.ndarray",
    A_induced: "cupy.ndarray",
    threads_per_block: int = 256,
    precision: str = "float64",
) -> None:
    """Calculates the induced vector potential on the mesh edges.

    Each thread owns one edge and both vector components, and each block
    stages the sites through shared memory.

    With ``precision="df64"``, each FP64 input is split into a pair of floats
    and the sum runs in double-float arithmetic, which keeps a relative error
    near 1e-13 of max |A| and is much faster on GPUs with a low FP64 rate.

    Args:
        J_site: The current density on the sites, shape ``(n, 2)``
        site_areas: The mesh site areas, shape ``(n, )``
        sites: The mesh site coordinates, shape ``(n, 2)``
        edge_centers: The coordinates of the edge centers, shape ``(m, 2)``
        A_induced: The induced vector potential on the mesh edges,
            i.e. the output array, shape ``(m, 2)``.
        threads_per_block: The number of threads per CUDA block. The df64
            kernel always uses 256.
        precision: ``"float64"`` or ``"df64"``.
    """
    n = sites.shape[0]
    m = edge_centers.shape[0]
    if m == 0:
        return
    w = cupy.ascontiguousarray(J_site * site_areas[:, None], dtype=cupy.float64)
    sites = cupy.ascontiguousarray(sites, dtype=cupy.float64)
    edge_centers = cupy.ascontiguousarray(edge_centers, dtype=cupy.float64)
    assert A_induced.flags.c_contiguous and A_induced.dtype == cupy.float64
    if precision == "df64":
        _get_A_induced_df64(w, sites, edge_centers, A_induced)
        return
    if precision != "float64":
        raise ValueError(f"Unknown precision {precision!r}.")
    num_blocks = (m + threads_per_block - 1) // threads_per_block
    _A_induced_cuda_kernel(
        (num_blocks,),
        (threads_per_block,),
        (w, sites, edge_centers, A_induced, np.int64(n), np.int64(m)),
        shared_mem=4 * threads_per_block * 8,
    )
