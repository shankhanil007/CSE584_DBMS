// select sum(l_extendedprice * l_discount) as revenue from lineitem where l_shipdate >= date '1994-01-01' and l_shipdate < date '1994-01-01' + interval '1' year and l_discount between 0.06 - 0.01 and 0.06 + 0.01 and l_quantity < 24
// level A

__device__ __forceinline__
long long unpack_generic(const unsigned long long* data, const long long* meta,
                         int chunk_shift, long long i) {
    const long long chunk = i >> chunk_shift;
    const long long* m = meta + 3 * chunk;  // word offset, base, width
    const unsigned long long width = (unsigned long long)m[2];
    const unsigned long long bit = (unsigned long long)(i - (chunk << chunk_shift)) * width;
    const unsigned long long word = (unsigned long long)m[0] + (bit >> 6), sh = bit & 63;
    unsigned long long v = (data[word] >> sh) | ((data[word + 1] << 1) << (63 - sh));
    v &= (1ull << width) - 1;
    return (long long)v + m[1];
}

extern "C" __global__
void packed_query(const unsigned long long* d_l_shipdate,
        const long long* m_l_shipdate,
        const unsigned long long* d_l_discount,
        const long long* m_l_discount,
        const unsigned long long* d_l_quantity,
        const long long* m_l_quantity,
        const unsigned long long* d_l_extendedprice,
        const long long* m_l_extendedprice,
        int chunk_shift,
        long long n,
        unsigned long long* out) {
    long long acc[2];
    #pragma unroll
    for (int g = 0; g < 1; ++g) {
        acc[g * 2 + 0] = 0LL;
        acc[g * 2 + 1] = 0LL;
    }
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const long long v_l_shipdate = unpack_generic(d_l_shipdate, m_l_shipdate, chunk_shift, i);
        const long long v_l_discount = unpack_generic(d_l_discount, m_l_discount, chunk_shift, i);
        const long long v_l_quantity = unpack_generic(d_l_quantity, m_l_quantity, chunk_shift, i);
        const long long v_l_extendedprice = unpack_generic(d_l_extendedprice, m_l_extendedprice, chunk_shift, i);
        if (!((v_l_shipdate >= 8766LL) && (v_l_shipdate < 9131LL) && (v_l_discount >= 5LL) && (v_l_discount <= 7LL) && (v_l_quantity < 24LL))) continue;
        long long* a = acc;
        a[0] += 1;
        a[1] += (v_l_extendedprice * v_l_discount);
    }
    // Combine the totals of the warp's 32 threads; lane 0 ends up with them.
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        #pragma unroll
        for (int g = 0; g < 1; ++g) {
            long long* a = acc + g * 2;
            { const long long e = __shfl_down_sync(0xffffffffu, a[0], d); a[0] += e; }
            { const long long e = __shfl_down_sync(0xffffffffu, a[1], d); a[1] += e; }
        }
    }
    // Combine the warps of the block through shared memory; thread 0 adds the block's totals.
    __shared__ long long warp_acc[32 * 2];  // at most 32 warps per block
    if ((threadIdx.x & 31) == 0) {
        for (int k = 0; k < 2; ++k) warp_acc[(threadIdx.x >> 5) * 2 + k] = acc[k];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (unsigned int w = 1; w < (blockDim.x >> 5); ++w) {
            for (int g = 0; g < 1; ++g) {
                long long* a = acc + g * 2;
                const long long* p = warp_acc + w * 2 + g * 2;
                a[0] += p[0];
                a[1] += p[1];
            }
        }
        for (int g = 0; g < 1; ++g) {
            const long long* a = acc + g * 2;
            if (a[0] == 0) continue;
            unsigned long long* o = out + g * 2;
            atomicAdd(o + 0, (unsigned long long)a[0]);
            atomicAdd(o + 1, (unsigned long long)a[1]);
        }
    }
}
