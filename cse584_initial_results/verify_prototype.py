# Checks the outputs of planner_and_packer.py (run it first, in the same folder):
#  A. Our Q6 revenue equals DuckDB's own Q6 SQL answer
#  B. Every packed .bin file decodes back to the original column
#  C. Thread-level vs warp-level unpack work, sorted vs shuffled rows
import re
import duckdb
import numpy as np

COLS = ["l_shipdate", "l_discount", "l_quantity", "l_extendedprice"]


def read_header(path="generated_q6_constants.cuh"):
    consts = {}
    for name, val in re.findall(r"constexpr [\w ]+? (\w+) = (\d+)", open(path).read()):
        consts[name] = int(val)
    return consts


def unpack_all(words, n, bw):
    # Same arithmetic as unpack_field() in benchmark_gpu.cu, vectorized
    pos = np.arange(n, dtype=np.uint64) * np.uint64(bw)
    idx = pos >> np.uint64(6)
    off = pos & np.uint64(63)
    val = words[idx] >> off
    spill = (off + np.uint64(bw)) > np.uint64(64)
    val[spill] |= words[idx[spill] + 1] << (np.uint64(64) - off[spill])
    return (val & np.uint64((1 << bw) - 1)).astype(np.int64)


def main():
    c = read_header()
    n = c["EXPECTED_NUM_ROWS"]
    bw = {"l_shipdate": c["BW_SD"], "l_discount": c["BW_DC"],
          "l_quantity": c["BW_QT"], "l_extendedprice": c["BW_EP"]}
    base = {"l_shipdate": c["BASE_SD"], "l_discount": c["BASE_DC"],
            "l_quantity": c["BASE_QT"], "l_extendedprice": c["BASE_EP"]}

    print("=== A. CORRECTNESS vs DUCKDB TPC-H Q6 ===")
    con = duckdb.connect()
    con.execute("INSTALL tpch; LOAD tpch; CALL dbgen(sf=1);")
    duck = con.execute("""
        SELECT sum(l_extendedprice * l_discount) FROM lineitem
        WHERE l_shipdate >= DATE '1994-01-01' AND l_shipdate < DATE '1995-01-01'
          AND l_discount BETWEEN 0.05 AND 0.07 AND l_quantity < 24
    """).fetchone()[0]
    duck_scaled = int(round(float(duck) * 10000))
    print(f"DuckDB Q6 revenue:     {duck}")
    print(f"Our planner revenue:   {c['EXPECTED_Q6_REVENUE'] / 10000:.4f}")
    print(f"Match: {'PASS' if duck_scaled == c['EXPECTED_Q6_REVENUE'] else 'FAIL'}")

    print("\n=== B. BIT-PACK ROUND TRIP (packed .bin -> values) ===")
    data = {}
    for layout in ["packed", "shuffled_packed"]:
        cols = {}
        for col in COLS:
            words = np.fromfile(f"{col}_{layout}.bin", dtype=np.uint64)
            cols[col] = unpack_all(words, n, bw[col]) + base[col]
        data[layout] = cols
    for col in COLS:
        plain = np.fromfile(f"{col}_plain.bin", dtype=np.int32).astype(np.int64)
        ok = np.array_equal(plain, data["packed"][col])
        print(f"{col:16s} | {bw[col]:2d}-bit packed == plain int32: {'PASS' if ok else 'FAIL'}")

    print("\n=== C. THREAD-LEVEL vs WARP-LEVEL UNPACK WORK (planner order) ===")
    widths = [bw["l_shipdate"], bw["l_discount"], bw["l_quantity"], bw["l_extendedprice"]]
    print(f"{'layout':16s} | {'thread vals/row':>15s} | {'warp vals/row':>13s} | "
          f"{'warp bits/row':>13s} | warps reading price")
    for layout, label in [("packed", "sorted by date"), ("shuffled_packed", "shuffled")]:
        d = data[layout]
        p1 = (d["l_shipdate"] >= 8766) & (d["l_shipdate"] <= 9130)
        p2 = p1 & (d["l_discount"] >= 5) & (d["l_discount"] <= 7)
        p3 = p2 & (d["l_quantity"] < 24)
        # Who must read column k: everyone for stage 1, then rows that passed the earlier stages
        reach = [np.ones(n, dtype=bool), p1, p2, p3]
        pad = (-n) % 32
        thread = sum(r.mean() for r in reach)
        warp_frac = [np.pad(r, (0, pad)).reshape(-1, 32).any(axis=1).mean() for r in reach]
        warp = sum(warp_frac)
        warp_bits = sum(f * w for f, w in zip(warp_frac, widths))
        print(f"{label:16s} | {thread:15.2f} | {warp:13.2f} | {warp_bits:13.1f} | "
              f"{warp_frac[3] * 100:5.1f}%")
    print("(naive eager unpack = 4.00 vals/row, 46 bits/row at both levels)")


if __name__ == "__main__":
    main()
