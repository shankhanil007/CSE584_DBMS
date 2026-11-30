// select l_returnflag, l_linestatus, sum(l_quantity) as sum_qty, sum(l_extendedprice) as sum_base_price, sum(l_extendedprice * (1 - l_discount)) as sum_disc_price, sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) as sum_charge, avg(l_quantity) as avg_qty, avg(l_extendedprice) as avg_price, avg(l_discount) as avg_disc, count(*) as count_order from lineitem where l_shipdate <= date '1998-12-01' - interval '90' day group by l_returnflag, l_linestatus order by l_returnflag, l_linestatus
// level C

// l_shipdate: width 12, base 8036
__device__ __forceinline__
long long get_l_shipdate(const unsigned long long* data, long long i) {
    const unsigned long long bit = (unsigned long long)i * 12;
    const unsigned long long word = bit >> 6, sh = bit & 63;
    const unsigned long long v = (data[word] >> sh) | ((data[word + 1] << 1) << (63 - sh));
    return (long long)(v & 0xfffull);
}

// l_returnflag: width 2, base 0
__device__ __forceinline__
long long get_l_returnflag(const unsigned long long* data, long long i) {
    const unsigned long long bit = (unsigned long long)i * 2;
    return (long long)((data[bit >> 6] >> (bit & 63)) & 0x3ull);
}

// l_linestatus: width 1, base 0
__device__ __forceinline__
long long get_l_linestatus(const unsigned long long* data, long long i) {
    const unsigned long long bit = (unsigned long long)i * 1;
    return (long long)((data[bit >> 6] >> (bit & 63)) & 0x1ull);
}

// l_quantity: width 6, base 1
__device__ __forceinline__
long long get_l_quantity(const unsigned long long* data, long long i) {
    const unsigned long long bit = (unsigned long long)i * 6;
    const unsigned long long word = bit >> 6, sh = bit & 63;
    const unsigned long long v = (data[word] >> sh) | ((data[word + 1] << 1) << (63 - sh));
    return (long long)(v & 0x3full);
}

// l_extendedprice: width 24, base 90091
__device__ __forceinline__
long long get_l_extendedprice(const unsigned long long* data, long long i) {
    const unsigned long long bit = (unsigned long long)i * 24;
    const unsigned long long word = bit >> 6, sh = bit & 63;
    const unsigned long long v = (data[word] >> sh) | ((data[word + 1] << 1) << (63 - sh));
    return (long long)(v & 0xffffffull);
}

// l_discount: width 4, base 0
__device__ __forceinline__
long long get_l_discount(const unsigned long long* data, long long i) {
    const unsigned long long bit = (unsigned long long)i * 4;
    return (long long)((data[bit >> 6] >> (bit & 63)) & 0xfull);
}

// l_tax: width 4, base 0
__device__ __forceinline__
long long get_l_tax(const unsigned long long* data, long long i) {
    const unsigned long long bit = (unsigned long long)i * 4;
    return (long long)((data[bit >> 6] >> (bit & 63)) & 0xfull);
}

extern "C" __global__
void packed_query(const unsigned long long* d_l_shipdate,
        const unsigned long long* d_l_returnflag,
        const unsigned long long* d_l_linestatus,
        const unsigned long long* d_l_quantity,
        const unsigned long long* d_l_extendedprice,
        const unsigned long long* d_l_discount,
        const unsigned long long* d_l_tax,
        long long n,
        unsigned long long* out) {
    long long acc[36];
    #pragma unroll
    for (int g = 0; g < 6; ++g) {
        acc[g * 6 + 0] = 0LL;
        acc[g * 6 + 1] = 0LL;
        acc[g * 6 + 2] = 0LL;
        acc[g * 6 + 3] = 0LL;
        acc[g * 6 + 4] = 0LL;
        acc[g * 6 + 5] = 0LL;
    }
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const long long r_l_shipdate = get_l_shipdate(d_l_shipdate, i);
        const long long v_l_shipdate = r_l_shipdate + 8036LL;
        const long long r_l_returnflag = get_l_returnflag(d_l_returnflag, i);
        const long long v_l_returnflag = r_l_returnflag + 0LL;
        const long long r_l_linestatus = get_l_linestatus(d_l_linestatus, i);
        const long long v_l_linestatus = r_l_linestatus + 0LL;
        const long long r_l_quantity = get_l_quantity(d_l_quantity, i);
        const long long v_l_quantity = r_l_quantity + 1LL;
        const long long r_l_extendedprice = get_l_extendedprice(d_l_extendedprice, i);
        const long long v_l_extendedprice = r_l_extendedprice + 90091LL;
        const long long r_l_discount = get_l_discount(d_l_discount, i);
        const long long v_l_discount = r_l_discount + 0LL;
        const long long r_l_tax = get_l_tax(d_l_tax, i);
        const long long v_l_tax = r_l_tax + 0LL;
        if (!(v_l_shipdate <= 10471LL)) continue;
        const long long e1 = v_l_quantity;
        const long long e2 = v_l_extendedprice;
        const long long e3 = (v_l_extendedprice * (100LL - v_l_discount));
        const long long e4 = ((v_l_extendedprice * (100LL - v_l_discount)) * (100LL + v_l_tax));
        const long long e5 = v_l_discount;
        switch (((v_l_returnflag - 0LL) * 2 + (v_l_linestatus - 0LL))) {
        case 0: {
            (acc + 0)[0] += 1;
            (acc + 0)[1] += e1;
            (acc + 0)[2] += e2;
            (acc + 0)[3] += e3;
            (acc + 0)[4] += e4;
            (acc + 0)[5] += e5;
            break;
        }
        case 1: {
            (acc + 6)[0] += 1;
            (acc + 6)[1] += e1;
            (acc + 6)[2] += e2;
            (acc + 6)[3] += e3;
            (acc + 6)[4] += e4;
            (acc + 6)[5] += e5;
            break;
        }
        case 2: {
            (acc + 12)[0] += 1;
            (acc + 12)[1] += e1;
            (acc + 12)[2] += e2;
            (acc + 12)[3] += e3;
            (acc + 12)[4] += e4;
            (acc + 12)[5] += e5;
            break;
        }
        case 3: {
            (acc + 18)[0] += 1;
            (acc + 18)[1] += e1;
            (acc + 18)[2] += e2;
            (acc + 18)[3] += e3;
            (acc + 18)[4] += e4;
            (acc + 18)[5] += e5;
            break;
        }
        case 4: {
            (acc + 24)[0] += 1;
            (acc + 24)[1] += e1;
            (acc + 24)[2] += e2;
            (acc + 24)[3] += e3;
            (acc + 24)[4] += e4;
            (acc + 24)[5] += e5;
            break;
        }
        case 5: {
            (acc + 30)[0] += 1;
            (acc + 30)[1] += e1;
            (acc + 30)[2] += e2;
            (acc + 30)[3] += e3;
            (acc + 30)[4] += e4;
            (acc + 30)[5] += e5;
            break;
        }
        }
    }
    // Combine the totals of the warp's 32 threads; lane 0 ends up with them.
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        #pragma unroll
        for (int g = 0; g < 6; ++g) {
            long long* a = acc + g * 6;
            { const long long e = __shfl_down_sync(0xffffffffu, a[0], d); a[0] += e; }
            { const long long e = __shfl_down_sync(0xffffffffu, a[1], d); a[1] += e; }
            { const long long e = __shfl_down_sync(0xffffffffu, a[2], d); a[2] += e; }
            { const long long e = __shfl_down_sync(0xffffffffu, a[3], d); a[3] += e; }
            { const long long e = __shfl_down_sync(0xffffffffu, a[4], d); a[4] += e; }
            { const long long e = __shfl_down_sync(0xffffffffu, a[5], d); a[5] += e; }
        }
    }
    // Combine the warps of the block through shared memory; thread 0 adds the block's totals.
    __shared__ long long warp_acc[32 * 36];  // at most 32 warps per block
    if ((threadIdx.x & 31) == 0) {
        for (int k = 0; k < 36; ++k) warp_acc[(threadIdx.x >> 5) * 36 + k] = acc[k];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (unsigned int w = 1; w < (blockDim.x >> 5); ++w) {
            for (int g = 0; g < 6; ++g) {
                long long* a = acc + g * 6;
                const long long* p = warp_acc + w * 36 + g * 6;
                a[0] += p[0];
                a[1] += p[1];
                a[2] += p[2];
                a[3] += p[3];
                a[4] += p[4];
                a[5] += p[5];
            }
        }
        for (int g = 0; g < 6; ++g) {
            const long long* a = acc + g * 6;
            if (a[0] == 0) continue;
            unsigned long long* o = out + g * 6;
            atomicAdd(o + 0, (unsigned long long)a[0]);
            atomicAdd(o + 1, (unsigned long long)a[1]);
            atomicAdd(o + 2, (unsigned long long)a[2]);
            atomicAdd(o + 3, (unsigned long long)a[3]);
            atomicAdd(o + 4, (unsigned long long)a[4]);
            atomicAdd(o + 5, (unsigned long long)a[5]);
        }
    }
}
