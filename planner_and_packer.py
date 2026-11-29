import duckdb
import numpy as np
import math
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class ColumnCatalog:
    name: str
    min_val: int
    max_val: int
    base: int
    bit_width: int
    num_rows: int

@dataclass
class RangePredicate:
    col_name: str
    lower_incl: int
    upper_incl: int

    def estimate_selectivity(self, cat: ColumnCatalog) -> float:
        lo = max(self.lower_incl, cat.min_val)
        hi = min(self.upper_incl, cat.max_val)
        if hi < lo:
            return 0.0
        span = (cat.max_val - cat.min_val) + 1
        return (hi - lo + 1) / float(span)

    def to_encoded_bounds(self, cat: ColumnCatalog):
        return (
            max(0, self.lower_incl - cat.base),
            min((1 << cat.bit_width) - 1, self.upper_incl - cat.base)
        )

class EncodingAwarePlanner:
    def __init__(self, catalog: Dict[str, ColumnCatalog]):
        self.catalog = catalog

    def plan_query(self, raw_predicates: List[RangePredicate], payload_cols: List[str]):
        # 1. Merge multiple range conditions on the same column
        merged: Dict[str, RangePredicate] = {}
        for p in raw_predicates:
            if p.col_name not in merged:
                merged[p.col_name] = p
            else:
                prev = merged[p.col_name]
                merged[p.col_name] = RangePredicate(
                    p.col_name,
                    max(prev.lower_incl, p.lower_incl),
                    min(prev.upper_incl, p.upper_incl)
                )

        # 2. Estimate selectivity from catalog facts and sort ascending
        staged_filters = []
        for col, pred in merged.items():
            cat = self.catalog[col]
            est_sel = pred.estimate_selectivity(cat)
            enc_lo, enc_hi = pred.to_encoded_bounds(cat)
            staged_filters.append({
                "col": col,
                "est_sel": est_sel,
                "enc_lo": enc_lo,
                "enc_hi": enc_hi,
                "bit_width": cat.bit_width,
                "base": cat.base
            })
        staged_filters.sort(key=lambda x: x["est_sel"])

        # 3. Identify non-filter payload columns for lazy unpacking
        filter_cols = {f["col"] for f in staged_filters}
        lazy_payloads = [c for c in payload_cols if c not in filter_cols]
        return staged_filters, lazy_payloads

def compute_rle_runs(arr: np.ndarray) -> int:
    return int(1 + np.sum(arr[1:] != arr[:-1]))

def pack_column_words(encoded_vals: np.ndarray, bit_width: int) -> np.ndarray:
    total_bits = len(encoded_vals) * bit_width
    num_words = (total_bits + 63) // 64
    words = np.zeros(num_words + 1, dtype=np.uint64)

    bit_positions = np.arange(len(encoded_vals), dtype=np.uint64) * bit_width
    word_idx = bit_positions >> 6
    bit_offset = bit_positions & 63

    vals_u64 = encoded_vals.astype(np.uint64)
    np.bitwise_or.at(words, word_idx, vals_u64 << bit_offset)

    spill_mask = (bit_offset + bit_width) > 64
    if np.any(spill_mask):
        spill_idx = word_idx[spill_mask] + 1
        spill_shift = 64 - bit_offset[spill_mask]
        np.bitwise_or.at(words, spill_idx, vals_u64[spill_mask] >> spill_shift)
    return words

def main():
    con = duckdb.connect()
    con.execute("INSTALL tpch; LOAD tpch; CALL dbgen(sf=1);")

    print("1. Extracting TPC-H SF=1 lineitem table from DuckDB...")
    cols = ["l_shipdate", "l_discount", "l_quantity", "l_extendedprice"]
    df = con.execute("""
        SELECT
            CAST(epoch(l_shipdate) / 86400 AS INT) AS l_shipdate,
            CAST(ROUND(l_discount * 100) AS INT) AS l_discount,
            CAST(l_quantity AS INT) AS l_quantity,
            CAST(ROUND(l_extendedprice * 100) AS INT) AS l_extendedprice
        FROM lineitem
    """).fetchnumpy()

    # Sort by l_shipdate to create the sorted dataset, plus a shuffled index for unsorted study
    sort_idx = np.argsort(df["l_shipdate"])
    for c in cols:
        df[c] = df[c][sort_idx]

    N = len(df["l_shipdate"])
    catalog = {}
    encoded_cols = {}

    print("\n=== TABLE 1: CATALOG METADATA & BIT-PACKED FOOTPRINT ===")
    total_bits = 0
    for name in cols:
        arr = df[name]
        mn, mx = int(arr.min()), int(arr.max())
        rng = mx - mn
        bw = max(1, int(math.ceil(math.log2(rng + 1))))
        total_bits += bw
        catalog[name] = ColumnCatalog(name, mn, mx, mn, bw, N)
        encoded_cols[name] = (arr - mn).astype(np.uint32)
        print(f"{name:16s} | min={mn:8d} | max={mx:10d} | base={mn:8d} | bit_width={bw:2d} bits")

    plain_mb = (N * 4 * 4) / (1024.0 * 1024.0)
    packed_mb = (N * total_bits / 8.0) / (1024.0 * 1024.0)
    print(f"Plain Size:  128 bits/row ({plain_mb:.2f} MB)")
    print(f"Packed Size:  {total_bits} bits/row ({packed_mb:.2f} MB) -> {plain_mb/packed_mb:.2f}x compression")

    # Define TPC-H Q6 Predicates
    q6_preds = [
        RangePredicate("l_shipdate", 8766, 99999),
        RangePredicate("l_shipdate", 0, 9130),
        RangePredicate("l_discount", 5, 7),
        RangePredicate("l_quantity", 1, 23)
    ]
    planner = EncodingAwarePlanner(catalog)
    staged_plan, lazy_payloads = planner.plan_query(q6_preds, ["l_extendedprice", "l_discount"])

    print("\n=== TABLE 2: ENCODING-AWARE PLANNER SELECTIVITY & UNPACK COUNTS ===")
    cum_mask = np.ones(N, dtype=bool)
    unpacked_planner = 0
    stage_Lookup = {}
    for i, st in enumerate(staged_plan, 1):
        col = st["col"]
        stage_Lookup[col] = st
        enc_arr = encoded_cols[col]
        rows_in = int(np.sum(cum_mask))
        unpacked_planner += rows_in
        cond = (enc_arr >= st["enc_lo"]) & (enc_arr <= st["enc_hi"])
        act_sel = float(np.mean(cond))
        cum_mask = cum_mask & cond
        rows_out = int(np.sum(cum_mask))
        print(f"Stage {i} ({col:12s}) | Est={st['est_sel']*100:5.2f}% | Actual={act_sel*100:5.2f}% "
              f"| EncBounds=[{st['enc_lo']}, {st['enc_hi']}] | Unpacked={rows_in:,d} -> Passed={rows_out:,d}")

    for pay in lazy_payloads:
        unpacked_planner += int(np.sum(cum_mask))

    # Compare with Reverse Order (worst predicate order: quantity -> discount -> shipdate)
    rev_mask = np.ones(N, dtype=bool)
    unpacked_reverse = 0
    for st in reversed(staged_plan):
        col = st["col"]
        enc_arr = encoded_cols[col]
        unpacked_reverse += int(np.sum(rev_mask))
        rev_mask = rev_mask & (enc_arr >= st["enc_lo"]) & (enc_arr <= st["enc_hi"])
    for pay in lazy_payloads:
        unpacked_reverse += int(np.sum(rev_mask))

    naive_unpacked = N * 4
    exact_sum = int(np.sum(
        df["l_extendedprice"][cum_mask].astype(np.int64) *
        df["l_discount"][cum_mask].astype(np.int64)
    ))
    print(f"\nNaive Eager Unpacked Values:   {naive_unpacked:,d} (4.00 vals/row)")
    print(f"Reverse Order Unpacked Values: {unpacked_reverse:,d} ({unpacked_reverse/N:.2f} vals/row)")
    print(f"Planner Order Unpacked Values: {unpacked_planner:,d} ({unpacked_planner/N:.2f} vals/row) "
          f"-> {(1.0 - unpacked_planner/naive_unpacked)*100:.1f}% reduction vs Naive!")
    print(f"Ground-Truth Q6 Revenue (scaled int64): {exact_sum}")

    print("\n=== TABLE 3: SORTED VS. SHUFFLED DATA (BIT-PACKING VS. RLE) ===")
    rng_gen = np.random.default_rng(42)
    shuf_idx = rng_gen.permutation(N)
    for name in cols:
        runs_sorted = compute_rle_runs(df[name])
        runs_shuf = compute_rle_runs(df[name][shuf_idx])
        rle_sorted_bpr = (runs_sorted * 96.0) / N
        rle_shuf_bpr = (runs_shuf * 96.0) / N
        bp_bpr = catalog[name].bit_width
        print(f"{name:16s} | BitPack: {bp_bpr:2d} bits/row | "
              f"RLE Sorted: {rle_sorted_bpr:6.2f} bits/row | RLE Shuffled: {rle_shuf_bpr:6.2f} bits/row")

    print("\nExporting binary columns and generated CUDA header...")
    for name in cols:
        df[name].astype(np.int32).tofile(f"{name}_plain.bin")
        words_sorted = pack_column_words(encoded_cols[name], catalog[name].bit_width)
        words_sorted.tofile(f"{name}_packed.bin")
        words_shuf = pack_column_words(encoded_cols[name][shuf_idx], catalog[name].bit_width)
        words_shuf.tofile(f"{name}_shuffled_packed.bin")

    # Emit C++ header for compile-time specialization (constexpr) and runtime verification
    sd = stage_Lookup["l_shipdate"]
    dc = stage_Lookup["l_discount"]
    qt = stage_Lookup["l_quantity"]
    ep_cat = catalog["l_extendedprice"]

    with open("generated_q6_constants.cuh", "w") as f:
        f.write("// Automatically generated by EncodingAwarePlanner\n")
        f.write("#pragma once\n#include <stdint.h>\n\n")
        f.write(f"constexpr uint64_t EXPECTED_NUM_ROWS = {N}ULL;\n")
        f.write(f"constexpr unsigned long long EXPECTED_Q6_REVENUE = {exact_sum}ULL;\n\n")
        f.write(f"constexpr int BW_SD = {sd['bit_width']};\n")
        f.write(f"constexpr int BASE_SD = {sd['base']};\n")
        f.write(f"constexpr uint32_t SD_ENC_LO = {sd['enc_lo']}U;\n")
        f.write(f"constexpr uint32_t SD_ENC_HI = {sd['enc_hi']}U;\n\n")
        f.write(f"constexpr int BW_DC = {dc['bit_width']};\n")
        f.write(f"constexpr int BASE_DC = {dc['base']};\n")
        f.write(f"constexpr uint32_t DC_ENC_LO = {dc['enc_lo']}U;\n")
        f.write(f"constexpr uint32_t DC_ENC_HI = {dc['enc_hi']}U;\n\n")
        f.write(f"constexpr int BW_QT = {qt['bit_width']};\n")
        f.write(f"constexpr int BASE_QT = {qt['base']};\n")
        f.write(f"constexpr uint32_t QT_ENC_LO = {qt['enc_lo']}U;\n")
        f.write(f"constexpr uint32_t QT_ENC_HI = {qt['enc_hi']}U;\n\n")
        f.write(f"constexpr int BW_EP = {ep_cat.bit_width};\n")
        f.write(f"constexpr int BASE_EP = {ep_cat.base};\n")

    print("Done! Generated generated_q6_constants.cuh and binary column files.")

if __name__ == "__main__":
    main()

