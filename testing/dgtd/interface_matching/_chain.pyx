"""Blocked real and imaginary CSR products for a finite two-channel DG stack."""
import cython
import numpy as np
from scipy.sparse import csr_matrix
from cython.parallel cimport prange

DEF WIDTH = 64


cdef extern from *:
    """
    /* Eight unaligned vectors accumulate a block of 16 pairs of complex ports. */
    #if defined(__GNUC__) || defined(__clang__)
    typedef double pack __attribute__((vector_size(64), aligned(1), may_alias));

    static inline void product(double *out, const double *u, int start, int end,
                               const int *index, const double *value)
    {
        pack sum[8] = {0};
        for (int j=start; j<end; j++) {
            const pack *src = (const pack *)(u+index[j]);
            for (int i=0; i<8; i++)
                sum[i] += value[j] * src[i];
        }
        for (int i=0; i<8; i++)
            ((pack *)out)[i] = sum[i];
    }
    #else
    static inline void product(double *out, const double *u, int start, int end,
                               const int *index, const double *value)
    {
        for (int i=0; i<64; i++) out[i] = 0;
        for (int j=start; j<end; j++)
            for (int i=0; i<64; i++)
                out[i] += value[j] * u[index[j]+i];
    }
    #endif
    """
    void product(double*, const double*, int, int, const int*, const double*) noexcept nogil


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void block(
    double *dst, const double *src, int rows, int stride,
    const int[::1] rp, const int[::1] ri, const double[::1] rv,
    const int[::1] ip, const int[::1] ii, const double[::1] iv, double sign
) noexcept nogil:
    cdef int i, j, k
    cdef double a
    cdef double work[WIDTH]
    cdef const double *v
    for i in range(rows):
        product(work, src, rp[i], rp[i + 1], &ri[0], &rv[0])
        for j in range(ip[i], ip[i + 1]):
            a = iv[j]
            v = src + ii[j]
            for k in range(0, WIDTH, 2):
                work[k] -= a * v[k + 1]
                work[k + 1] += a * v[k]
        for k in range(WIDTH):
            dst[i * stride + k] += sign * work[k]


cdef class Curl:
    """Whitened DG curl on an open chain padded by one zero cell at each end."""

    cdef int rows, stride
    cdef const int[::1] rp, ri, ip, ii
    cdef const double[::1] rv, iv

    def __cinit__(self, base, ahead, int depth):
        # One sparse matrix encodes the same cube, the next and the previous.
        base, ahead = np.asarray(base), np.asarray(ahead)
        n = len(base)
        b, a = ahead.shape
        if depth < 16 or depth % 16 or base.shape != (n, n) or not (0 < a <= n and 0 < b <= n):
            raise ValueError("A square local curl and a multiple of 16 cubes are required")
        if 4 * (int(depth) + 2) * n > np.iinfo(np.int32).max:
            raise ValueError("The chain exceeds the range of 32-bit offsets")
        self.rows, self.stride = n, 4 * (depth + 2)
        matrix = np.zeros((n, n * 3), complex)
        matrix[:, :n] = base
        matrix[-b:, n:n+a] = ahead
        matrix[:a, -b:] = ahead.conj().T

        def csr(data):
            m = csr_matrix(data)
            j = m.indices
            offsets = self.stride * (j % n) + np.array([0, 4, -4], dtype=np.int32)[j // n]
            return m.indptr, offsets, m.data

        self.rp, self.ri, self.rv = csr(matrix.real)
        self.ip, self.ii, self.iv = csr(matrix.imag)
        if self.rv.shape[0] == 0:
            raise ValueError("Missing real stencil")

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def apply(self, double[::1] dst, const double[::1] src, double sign):
        cdef int start, stride = self.stride
        if (stride < 8 or not self.rv.shape[0] or dst.shape[0] != self.rows * stride
                or src.shape[0] != dst.shape[0] or np.shares_memory(dst, src)):
            raise ValueError("Expected distinct contiguous arrays with a zero cell on each end")
        # The first and last four doubles of each row never receive an update.
        # Neighbor offsets can read these padding cells but never cross a row.
        for start in prange(4, stride - 4, WIDTH, schedule="static", nogil=True):
            block(&dst[start], &src[start], self.rows, stride, self.rp, self.ri, self.rv,
                  self.ip, self.ii, self.iv, sign)
