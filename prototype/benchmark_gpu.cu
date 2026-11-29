// Hand-written TPC-H Q6 benchmark from the midterm (deck slide 8), kept as an
// independent check on the kernels packedjit generates.
//
// Build and run from this folder, after the two Python scripts have written
// generated_q6_constants.cuh and the .bin column files here:
//   python planner_and_packer.py && python verify_prototype.py
//   nvcc -O3 -arch=native benchmark_gpu.cu -o benchmark_gpu && ./benchmark_gpu | tee output_gpu.txt
//
// The data is TPC-H SF 1, sorted by l_shipdate, plus a random shuffle of the
// same rows. Every packed kernel runs on both. Each timing is the median of
// 25 runs after 5 warm-ups, and every answer is checked against DuckDB's
// (EXPECTED_Q6_REVENUE, confirmed by verify_prototype.py).
//
// Kernels:
//   1 plain int32 columns                       (baseline: no packing)
//   2 packed, unpack all 4 columns first        (naive; widths at run time)
//   3 packed, naive, widths as constants         (2 vs 3: specialization alone)
//   4 staged, reverse order q > d > s            (a bad plan)
//   5 staged, selectivity order s > d > q        (the midterm planner; widths at run time)
//   6 staged, cost order d > q > s               (cheapest per thread: 7.6 vs 13.3 bits/row)
//   7 staged, selectivity order, constants       (5 vs 7: specialization alone)
// Then the share of warps that read l_extendedprice, sorted and shuffled.
// verify_prototype.py predicts 15.0% (sorted) and 45.8% (shuffled).
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <vector>
#include <algorithm>
#include "generated_q6_constants.cuh"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

__device__ __forceinline__ uint32_t unpack_field(
    const uint64_t* __restrict__ packed, uint64_t row, int bit_width)
{
    uint64_t bit_pos = row * (uint64_t)bit_width;
    uint64_t word_idx = bit_pos >> 6;
    int offset = (int)(bit_pos & 63ULL);
    uint64_t mask = (1ULL << bit_width) - 1ULL;
    uint64_t val = (packed[word_idx] >> offset);
    if (offset + bit_width > 64) {
        val |= (packed[word_idx + 1] << (64 - offset));
    }
    return (uint32_t)(val & mask);
}

template <int BW>
__device__ __forceinline__ uint32_t unpack_field_constexpr(
    const uint64_t* __restrict__ packed, uint64_t row)
{
    uint64_t bit_pos = row * (uint64_t)BW;
    uint64_t word_idx = bit_pos >> 6;
    int offset = (int)(bit_pos & 63ULL);
    constexpr uint64_t mask = (1ULL << BW) - 1ULL;
    uint64_t val = (packed[word_idx] >> offset);
    if (offset + BW > 64) {
        val |= (packed[word_idx + 1] << (64 - offset));
    }
    return (uint32_t)(val & mask);
}

// 1. Plain Uncompressed Baseline
__global__ void kernel_plain_q6(
    const int32_t* __restrict__ shipdate,
    const int32_t* __restrict__ discount,
    const int32_t* __restrict__ quantity,
    const int32_t* __restrict__ extprice,
    uint64_t N, unsigned long long* revenue_out)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_sum = 0;
    if (tid < N) {
        int32_t sd = shipdate[tid];
        int32_t dc = discount[tid];
        int32_t qt = quantity[tid];
        if (sd >= 8766 && sd <= 9130 && dc >= 5 && dc <= 7 && qt < 24) {
            local_sum = (unsigned long long)extprice[tid] * (unsigned long long)dc;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    if ((threadIdx.x & 31) == 0 && local_sum > 0)
        atomicAdd(revenue_out, local_sum);
}

// 2. Naive Bit-Packed (Eagerly unpacks all 4 columns, no planner)
__global__ void kernel_naive_packed_q6(
    const uint64_t* __restrict__ p_shipdate, int bw_sd, int base_sd,
    const uint64_t* __restrict__ p_discount, int bw_dc, int base_dc,
    const uint64_t* __restrict__ p_quantity, int bw_qt, int base_qt,
    const uint64_t* __restrict__ p_extprice, int bw_ep, int base_ep,
    uint64_t N, unsigned long long* revenue_out)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_sum = 0;
    if (tid < N) {
        int32_t sd = (int32_t)unpack_field(p_shipdate, tid, bw_sd) + base_sd;
        int32_t dc = (int32_t)unpack_field(p_discount, tid, bw_dc) + base_dc;
        int32_t qt = (int32_t)unpack_field(p_quantity, tid, bw_qt) + base_qt;
        int32_t ep = (int32_t)unpack_field(p_extprice, tid, bw_ep) + base_ep;
        if (sd >= 8766 && sd <= 9130 && dc >= 5 && dc <= 7 && qt < 24) {
            local_sum = (unsigned long long)ep * (unsigned long long)dc;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    if ((threadIdx.x & 31) == 0 && local_sum > 0)
        atomicAdd(revenue_out, local_sum);
}

// 2b. Naive Bit-Packed with compile-time widths and bases (isolates specialization)
__global__ void kernel_naive_constexpr_q6(
    const uint64_t* __restrict__ p_shipdate,
    const uint64_t* __restrict__ p_discount,
    const uint64_t* __restrict__ p_quantity,
    const uint64_t* __restrict__ p_extprice,
    uint64_t N, unsigned long long* revenue_out)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_sum = 0;
    if (tid < N) {
        int32_t sd = (int32_t)unpack_field_constexpr<BW_SD>(p_shipdate, tid) + BASE_SD;
        int32_t dc = (int32_t)unpack_field_constexpr<BW_DC>(p_discount, tid) + BASE_DC;
        int32_t qt = (int32_t)unpack_field_constexpr<BW_QT>(p_quantity, tid) + BASE_QT;
        int32_t ep = (int32_t)unpack_field_constexpr<BW_EP>(p_extprice, tid) + BASE_EP;
        if (sd >= 8766 && sd <= 9130 && dc >= 5 && dc <= 7 && qt < 24) {
            local_sum = (unsigned long long)ep * (unsigned long long)dc;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    if ((threadIdx.x & 31) == 0 && local_sum > 0)
        atomicAdd(revenue_out, local_sum);
}

// 3. Reverse Predicate Order (Tests least selective first: quantity -> discount -> shipdate)
__global__ void kernel_reverse_packed_q6(
    const uint64_t* __restrict__ p_shipdate, int bw_sd, uint32_t sd_lo, uint32_t sd_hi,
    const uint64_t* __restrict__ p_discount, int bw_dc, int base_dc, uint32_t dc_lo, uint32_t dc_hi,
    const uint64_t* __restrict__ p_quantity, int bw_qt, uint32_t qt_lo, uint32_t qt_hi,
    const uint64_t* __restrict__ p_extprice, int bw_ep, int base_ep,
    uint64_t N, unsigned long long* revenue_out)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_sum = 0;
    if (tid < N) {
        uint32_t enc_qt = unpack_field(p_quantity, tid, bw_qt);
        if (enc_qt >= qt_lo && enc_qt <= qt_hi) {
            uint32_t enc_dc = unpack_field(p_discount, tid, bw_dc);
            if (enc_dc >= dc_lo && enc_dc <= dc_hi) {
                uint32_t enc_sd = unpack_field(p_shipdate, tid, bw_sd);
                if (enc_sd >= sd_lo && enc_sd <= sd_hi) {
                    int32_t ep = (int32_t)unpack_field(p_extprice, tid, bw_ep) + base_ep;
                    int32_t dc = (int32_t)enc_dc + base_dc;
                    local_sum = (unsigned long long)ep * (unsigned long long)dc;
                }
            }
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    if ((threadIdx.x & 31) == 0 && local_sum > 0)
        atomicAdd(revenue_out, local_sum);
}

// 4. Planner-Optimized Kernel (Runtime Metadata)
__global__ void kernel_planner_runtime_q6(
    const uint64_t* __restrict__ p_shipdate, int bw_sd, uint32_t sd_lo, uint32_t sd_hi,
    const uint64_t* __restrict__ p_discount, int bw_dc, int base_dc, uint32_t dc_lo, uint32_t dc_hi,
    const uint64_t* __restrict__ p_quantity, int bw_qt, uint32_t qt_lo, uint32_t qt_hi,
    const uint64_t* __restrict__ p_extprice, int bw_ep, int base_ep,
    uint64_t N, unsigned long long* revenue_out)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_sum = 0;
    if (tid < N) {
        uint32_t enc_sd = unpack_field(p_shipdate, tid, bw_sd);
        if (enc_sd >= sd_lo && enc_sd <= sd_hi) {
            uint32_t enc_dc = unpack_field(p_discount, tid, bw_dc);
            if (enc_dc >= dc_lo && enc_dc <= dc_hi) {
                uint32_t enc_qt = unpack_field(p_quantity, tid, bw_qt);
                if (enc_qt >= qt_lo && enc_qt <= qt_hi) {
                    int32_t ep = (int32_t)unpack_field(p_extprice, tid, bw_ep) + base_ep;
                    int32_t dc = (int32_t)enc_dc + base_dc;
                    local_sum = (unsigned long long)ep * (unsigned long long)dc;
                }
            }
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    if ((threadIdx.x & 31) == 0 && local_sum > 0)
        atomicAdd(revenue_out, local_sum);
}

// 4b. Cost order (discount > quantity > shipdate): fewest bits per thread
__global__ void kernel_cost_order_q6(
    const uint64_t* __restrict__ p_shipdate, int bw_sd, uint32_t sd_lo, uint32_t sd_hi,
    const uint64_t* __restrict__ p_discount, int bw_dc, int base_dc, uint32_t dc_lo, uint32_t dc_hi,
    const uint64_t* __restrict__ p_quantity, int bw_qt, uint32_t qt_lo, uint32_t qt_hi,
    const uint64_t* __restrict__ p_extprice, int bw_ep, int base_ep,
    uint64_t N, unsigned long long* revenue_out)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_sum = 0;
    if (tid < N) {
        uint32_t enc_dc = unpack_field(p_discount, tid, bw_dc);
        if (enc_dc >= dc_lo && enc_dc <= dc_hi) {
            uint32_t enc_qt = unpack_field(p_quantity, tid, bw_qt);
            if (enc_qt >= qt_lo && enc_qt <= qt_hi) {
                uint32_t enc_sd = unpack_field(p_shipdate, tid, bw_sd);
                if (enc_sd >= sd_lo && enc_sd <= sd_hi) {
                    int32_t ep = (int32_t)unpack_field(p_extprice, tid, bw_ep) + base_ep;
                    int32_t dc = (int32_t)enc_dc + base_dc;
                    local_sum = (unsigned long long)ep * (unsigned long long)dc;
                }
            }
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    if ((threadIdx.x & 31) == 0 && local_sum > 0)
        atomicAdd(revenue_out, local_sum);
}

// 5. Planner-Optimized + Compile-Time Specialized (constexpr) Kernel
__global__ void kernel_planner_constexpr_q6(
    const uint64_t* __restrict__ p_shipdate,
    const uint64_t* __restrict__ p_discount,
    const uint64_t* __restrict__ p_quantity,
    const uint64_t* __restrict__ p_extprice,
    uint64_t N, unsigned long long* revenue_out,
    unsigned long long* active_payload_warps)
{
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_sum = 0;
    bool passed_all = false;

    if (tid < N) {
        uint32_t enc_sd = unpack_field_constexpr<BW_SD>(p_shipdate, tid);
        if (enc_sd >= SD_ENC_LO && enc_sd <= SD_ENC_HI) {
            uint32_t enc_dc = unpack_field_constexpr<BW_DC>(p_discount, tid);
            if (enc_dc >= DC_ENC_LO && enc_dc <= DC_ENC_HI) {
                uint32_t enc_qt = unpack_field_constexpr<BW_QT>(p_quantity, tid);
                if (enc_qt >= QT_ENC_LO && enc_qt <= QT_ENC_HI) {
                    passed_all = true;
                    int32_t ep = (int32_t)unpack_field_constexpr<BW_EP>(p_extprice, tid) + BASE_EP;
                    int32_t dc = (int32_t)enc_dc + BASE_DC;
                    local_sum = (unsigned long long)ep * (unsigned long long)dc;
                }
            }
        }
    }

    // Count warps where at least one thread unpacks the payload column. The
    // pointer is the same for every thread, so the whole warp takes this
    // branch together, and timed runs (nullptr) skip the vote entirely.
    if (active_payload_warps != nullptr) {
        unsigned int warp_mask = __ballot_sync(0xFFFFFFFF, passed_all);
        if ((threadIdx.x & 31) == 0 && warp_mask != 0)
            atomicAdd(active_payload_warps, 1ULL);
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    if ((threadIdx.x & 31) == 0 && local_sum > 0)
        atomicAdd(revenue_out, local_sum);
}

template <typename T>
T* load_bin_to_gpu(const char* filename, size_t* bytes_out) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "Error: Cannot open %s. Run planner_and_packer.py first!\n", filename);
        exit(EXIT_FAILURE);
    }
    fseek(f, 0, SEEK_END);
    size_t sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> host_buf(sz);
    if (fread(host_buf.data(), 1, sz, f) != sz) {
        fprintf(stderr, "Error reading %s\n", filename);
        exit(EXIT_FAILURE);
    }
    fclose(f);
    T* d_ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptr, sz));
    CUDA_CHECK(cudaMemcpy(d_ptr, host_buf.data(), sz, cudaMemcpyHostToDevice));
    if (bytes_out) *bytes_out = sz;
    return d_ptr;
}

int main() {
    uint64_t N = EXPECTED_NUM_ROWS;
    size_t plain_bytes = 0, packed_bytes = 0, b = 0;

    int32_t* d_sd_plain = load_bin_to_gpu<int32_t>("l_shipdate_plain.bin", &b); plain_bytes += b;
    int32_t* d_dc_plain = load_bin_to_gpu<int32_t>("l_discount_plain.bin", &b); plain_bytes += b;
    int32_t* d_qt_plain = load_bin_to_gpu<int32_t>("l_quantity_plain.bin", &b); plain_bytes += b;
    int32_t* d_ep_plain = load_bin_to_gpu<int32_t>("l_extendedprice_plain.bin", &b); plain_bytes += b;

    uint64_t* d_sd_pack = load_bin_to_gpu<uint64_t>("l_shipdate_packed.bin", &b); packed_bytes += b;
    uint64_t* d_dc_pack = load_bin_to_gpu<uint64_t>("l_discount_packed.bin", &b); packed_bytes += b;
    uint64_t* d_qt_pack = load_bin_to_gpu<uint64_t>("l_quantity_packed.bin", &b); packed_bytes += b;
    uint64_t* d_ep_pack = load_bin_to_gpu<uint64_t>("l_extendedprice_packed.bin", &b); packed_bytes += b;

    uint64_t* d_sd_shuf = load_bin_to_gpu<uint64_t>("l_shipdate_shuffled_packed.bin", nullptr);
    uint64_t* d_dc_shuf = load_bin_to_gpu<uint64_t>("l_discount_shuffled_packed.bin", nullptr);
    uint64_t* d_qt_shuf = load_bin_to_gpu<uint64_t>("l_quantity_shuffled_packed.bin", nullptr);
    uint64_t* d_ep_shuf = load_bin_to_gpu<uint64_t>("l_extendedprice_shuffled_packed.bin", nullptr);

    unsigned long long *d_rev = nullptr, *d_warps = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rev, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_warps, sizeof(unsigned long long)));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    auto run_benchmark = [&](const char* label, auto launch_fn) {
        // 5 Warmup runs
        for (int i = 0; i < 5; i++) {
            CUDA_CHECK(cudaMemset(d_rev, 0, sizeof(unsigned long long)));
            launch_fn();
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // 25 Timed runs (report median as specified in proposal)
        std::vector<float> times;
        for (int i = 0; i < 25; i++) {
            CUDA_CHECK(cudaMemset(d_rev, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaEventRecord(start));
            launch_fn();
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        float median_ms = times[times.size() / 2];

        unsigned long long h_rev = 0;
        CUDA_CHECK(cudaMemcpy(&h_rev, d_rev, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        bool ok = (h_rev == EXPECTED_Q6_REVENUE);
        printf("%-42s | Median: %6.3f ms | Verified: %s\n", label, median_ms, ok ? "PASS" : "FAIL");
    };

    printf("\n=== GPU KERNEL BENCHMARK RESULTS (TPC-H Q6, %llu rows, median of 25 runs) ===\n",
           (unsigned long long)N);
    printf("Plain GPU Memory:  %.2f MB | Bit-Packed GPU Memory: %.2f MB\n\n",
           plain_bytes / (1024.0 * 1024.0), packed_bytes / (1024.0 * 1024.0));

    run_benchmark("1. Plain int32 (sorted)", [&]() {
        kernel_plain_q6<<<blocks, threads>>>(d_sd_plain, d_dc_plain, d_qt_plain, d_ep_plain, N, d_rev);
    });

    struct Dataset { const char* name; uint64_t *sd, *dc, *qt, *ep; };
    Dataset sets[2] = {{"sorted", d_sd_pack, d_dc_pack, d_qt_pack, d_ep_pack},
                       {"shuffled", d_sd_shuf, d_dc_shuf, d_qt_shuf, d_ep_shuf}};
    char label[96];
    for (const Dataset& d : sets) {
        printf("\n-- packed columns, %s rows --\n", d.name);
        snprintf(label, sizeof label, "2. Naive, widths at run time (%s)", d.name);
        run_benchmark(label, [&]() {
            kernel_naive_packed_q6<<<blocks, threads>>>(
                d.sd, BW_SD, BASE_SD, d.dc, BW_DC, BASE_DC,
                d.qt, BW_QT, BASE_QT, d.ep, BW_EP, BASE_EP, N, d_rev);
        });
        snprintf(label, sizeof label, "3. Naive, widths as constants (%s)", d.name);
        run_benchmark(label, [&]() {
            kernel_naive_constexpr_q6<<<blocks, threads>>>(d.sd, d.dc, d.qt, d.ep, N, d_rev);
        });
        snprintf(label, sizeof label, "4. Staged, reverse q>d>s (%s)", d.name);
        run_benchmark(label, [&]() {
            kernel_reverse_packed_q6<<<blocks, threads>>>(
                d.sd, BW_SD, SD_ENC_LO, SD_ENC_HI,
                d.dc, BW_DC, BASE_DC, DC_ENC_LO, DC_ENC_HI,
                d.qt, BW_QT, QT_ENC_LO, QT_ENC_HI,
                d.ep, BW_EP, BASE_EP, N, d_rev);
        });
        snprintf(label, sizeof label, "5. Staged, selectivity s>d>q (%s)", d.name);
        run_benchmark(label, [&]() {
            kernel_planner_runtime_q6<<<blocks, threads>>>(
                d.sd, BW_SD, SD_ENC_LO, SD_ENC_HI,
                d.dc, BW_DC, BASE_DC, DC_ENC_LO, DC_ENC_HI,
                d.qt, BW_QT, QT_ENC_LO, QT_ENC_HI,
                d.ep, BW_EP, BASE_EP, N, d_rev);
        });
        snprintf(label, sizeof label, "6. Staged, cost d>q>s (%s)", d.name);
        run_benchmark(label, [&]() {
            kernel_cost_order_q6<<<blocks, threads>>>(
                d.sd, BW_SD, SD_ENC_LO, SD_ENC_HI,
                d.dc, BW_DC, BASE_DC, DC_ENC_LO, DC_ENC_HI,
                d.qt, BW_QT, QT_ENC_LO, QT_ENC_HI,
                d.ep, BW_EP, BASE_EP, N, d_rev);
        });
        snprintf(label, sizeof label, "7. Staged s>d>q, constants (%s)", d.name);
        run_benchmark(label, [&]() {
            kernel_planner_constexpr_q6<<<blocks, threads>>>(d.sd, d.dc, d.qt, d.ep, N, d_rev, nullptr);
        });
    }

    // Warp-level payload reads: how many warps had any row pass all filters.
    printf("\nWarps that read l_extendedprice (verify_prototype.py predicts 15.0%% sorted, 45.8%% shuffled):\n");
    uint64_t total_warps = (N + 31) / 32;
    for (const Dataset& d : sets) {
        CUDA_CHECK(cudaMemset(d_rev, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_warps, 0, sizeof(unsigned long long)));
        kernel_planner_constexpr_q6<<<blocks, threads>>>(d.sd, d.dc, d.qt, d.ep, N, d_rev, d_warps);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned long long h_warps = 0;
        CUDA_CHECK(cudaMemcpy(&h_warps, d_warps, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        printf("  %-9s %llu of %llu warps (%.1f%%)\n", d.name, h_warps,
               (unsigned long long)total_warps, 100.0 * (double)h_warps / (double)total_warps);
    }
    return 0;
}
