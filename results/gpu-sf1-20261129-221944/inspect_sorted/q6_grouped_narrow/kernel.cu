// select sum(l_extendedprice * l_discount) as revenue from lineitem where l_shipdate >= date '1994-01-01' and l_shipdate < date '1994-01-01' + interval '1' year and l_discount between 0.06 - 0.01 and 0.06 + 0.01 and l_quantity < 24
// level C+enc+late+plan:warp+merge+zone+split:warp+narrow

// order: warp
// stage 1: l_discount in [5, 7]  est. pass 27.27%  4 bits  test 1  warps reaching 100%
// stage 2: l_quantity in [-inf, 23]  est. pass 46.00%  6 bits  test 1  warps reaching 100%
// stage 3: l_shipdate in [8766, 9130]  est. pass 14.45%  12 bits  test 1  warps reaching 99%
// zone maps can skip chunks on: l_shipdate
// model: 7.14 filter bits/row per thread, 3.34 per warp

// l_discount: width 4, base 0
__device__ __forceinline__
unsigned int get_l_discount(const unsigned long long* data, unsigned int i) {
    const unsigned int* w = (const unsigned int*)data;
    const unsigned int bit = i * 4u;
    return (w[bit >> 5] >> (bit & 31)) & 0xfu;
}

// l_quantity: width 6, base 1
__device__ __forceinline__
unsigned int get_l_quantity(const unsigned long long* data, unsigned int i) {
    const unsigned int* w = (const unsigned int*)data;
    const unsigned int bit = i * 6u;
    const unsigned int k = bit >> 5;
    const unsigned long long pair = ((unsigned long long)w[k + 1] << 32) | w[k];
    return (unsigned int)(pair >> (bit & 31)) & 0x3fu;
}

// l_shipdate: width 12, base 8036
__device__ __forceinline__
unsigned int get_l_shipdate(const unsigned long long* data, unsigned int i) {
    const unsigned int* w = (const unsigned int*)data;
    const unsigned int bit = i * 12u;
    const unsigned int k = bit >> 5;
    const unsigned long long pair = ((unsigned long long)w[k + 1] << 32) | w[k];
    return (unsigned int)(pair >> (bit & 31)) & 0xfffu;
}

// l_extendedprice: width 24, base 90100
__device__ __forceinline__
unsigned int get_l_extendedprice(const unsigned long long* data, unsigned int i) {
    const unsigned int* w = (const unsigned int*)data;
    const unsigned int bit = i * 24u;
    const unsigned int k = bit >> 5;
    const unsigned long long pair = ((unsigned long long)w[k + 1] << 32) | w[k];
    return (unsigned int)(pair >> (bit & 31)) & 0xffffffu;
}

extern "C" __global__
void packed_query(const unsigned long long* d_l_discount,
        const unsigned long long* d_l_quantity,
        const unsigned long long* d_l_shipdate,
        const unsigned long long* d_l_extendedprice,
        const long long* z_l_shipdate,
        int chunk_shift,
        long long n,
        unsigned long long* out) {
    long long acc[2];
    #pragma unroll
    for (int g = 0; g < 1; ++g) {
        acc[g * 2 + 0] = 0LL;
        acc[g * 2 + 1] = 0LL;
    }
    const unsigned int nchunks = ((unsigned int)n + ((unsigned int)1 << chunk_shift) - 1) >> chunk_shift;
    for (unsigned int zc = blockIdx.x; zc < nchunks; zc += gridDim.x) {
        if (z_l_shipdate[2 * zc + 1] < 8766LL || z_l_shipdate[2 * zc] > 9130LL) continue;  // no row of this chunk can pass: skip it whole
        const unsigned int first = zc << chunk_shift;
        const unsigned int last = first + ((unsigned int)1 << chunk_shift) < (unsigned int)n ? first + ((unsigned int)1 << chunk_shift) : (unsigned int)n;
        for (unsigned int i = first + threadIdx.x; i < last; i += blockDim.x) {
            const unsigned int r_l_discount = get_l_discount(d_l_discount, i);
            const unsigned int r_l_quantity = get_l_quantity(d_l_quantity, i);
            const unsigned int r_l_shipdate = get_l_shipdate(d_l_shipdate, i);
            if (((unsigned int)(r_l_discount - 5u) > 2u) | (r_l_quantity > 22u) | ((unsigned int)(r_l_shipdate - 730u) > 364u)) continue;
            const long long v_l_discount = (long long)r_l_discount + 0LL;
            const unsigned int r_l_extendedprice = get_l_extendedprice(d_l_extendedprice, i);
            const long long v_l_extendedprice = (long long)r_l_extendedprice + 90100LL;
            long long* a = acc;
            a[0] += 1;
            a[1] += (v_l_extendedprice * v_l_discount);
        }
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
