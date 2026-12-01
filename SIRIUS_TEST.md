# Sirius pin test

CSE 584 project · for the GPU laptop · about 10 minutes · branch `sirius`

## Why

The third Sirius run (`results/sirius-sf10-20261130-180812/`) worked: our engine was 12–14× faster than Sirius end to end. Before the report can quote that, two things must be settled.

1. **Did Sirius read its pinned GPU copy of the data?** If a pin does not match, Sirius silently re-reads the database file instead, with no error. The run's output cannot tell the two apart.
2. **Which configuration did Sirius use?** The `sirius.yaml` saved with the run is the one our code wrote, not the one in use: that one failed the first check (`NUMA node -1; set initial_number_pools explicitly`).

This test runs Q6 and Q1 in Sirius with the table not pinned, pinned without compression, pinned with compression, and not pinned again. If pinning works, the pinned runs should be clearly faster.

It times nothing else. It changes no code, and writes only to a new folder under `results/` and a temporary file in `/tmp`.

## What it needs

- The clone and virtual environment used for the third run, with `data/sf10_tpch` prepared and Sirius already installed.
- The laptop plugged in, and other GPU programs closed.
- About 3 GB free in `/tmp`.

## Step 1. Go to the clone

```sh
cd cse584-sirius
git checkout sirius && git pull --ff-only
source .venv/bin/activate
```

## Step 2. Point at the configuration of the third run

In the terminal used for that run, print it:

```sh
echo "$SIRIUS_CONFIG_FILE"
```

If that prints nothing, look for the file (it contains `initial_number_pools`):

```sh
grep -rl initial_number_pools --include='*.yaml' --include='*.yml' ~ /tmp 2>/dev/null
```

Then set the variable to its full path:

```sh
export SIRIUS_CONFIG_FILE=/full/path/to/the/file.yaml
```

**Only if the file is lost**, write a new one, and say so when reporting. The settings may then differ from the third run's.

```sh
cat > /tmp/sirius_test.yaml <<'EOF'
sirius:
  memory:
    gpu:
      usage_limit_fraction: 0.8
    host:
      capacity_bytes: 4Gi
      initial_number_pools: 8
EOF
export SIRIUS_CONFIG_FILE=/tmp/sirius_test.yaml
```

(`initial_number_pools: 8` reserves 1 GiB at start, 8 pools of 128 MiB by Sirius's defaults. The key is needed because WSL reports the GPU's NUMA node as -1.)

## Step 3. Run the test

Paste this whole block:

```sh
OUT=results/sirius-pin-$(date +%Y%m%d-%H%M%S); mkdir -p "$OUT"
cp "$SIRIUS_CONFIG_FILE" "$OUT/sirius_used.yaml"
env | grep -E '^(SIRIUS|PACKEDJIT)_' > "$OUT/environment.txt"
git rev-parse HEAD > "$OUT/commit.txt"; git status --short >> "$OUT/commit.txt"

cat > /tmp/pin_test.py <<'PY'
import os
import statistics
import time

import duckdb

from packedjit import baselines, bench, data
from packedjit.catalog import Catalog

if not os.path.isfile(os.environ.get("SIRIUS_CONFIG_FILE", "")):  # else Sirius reserves 90% of RAM
    raise SystemExit("SIRIUS_CONFIG_FILE is not an existing file: repeat step 2")

DB = "/tmp/pin_test.duckdb"
cat = Catalog.load(os.environ.get("DATA", "data/sf10_tpch"))
queries = bench.query_set(cat, ["q6", "q1"])
reference = data.connect_source(cat)
for f in (DB, DB + ".wal"):
    if os.path.exists(f):
        os.remove(f)

con = duckdb.connect(DB)
print("Sirius:", baselines.load_sirius(con), flush=True)
baselines._copy_lineitem(con, cat, baselines.query_columns(cat, queries))
con.execute("checkpoint")
print(f"{cat.n:,} rows, database file {os.path.getsize(DB) / 2**20:.0f} MiB", flush=True)
con.execute("set enable_duckdb_fallback = false")
con.execute("set gpu_execution = true")


def run(label):
    for name, sql in queries:
        times = []
        try:
            for _ in range(30):
                start = time.perf_counter()
                rows = con.execute(sql).fetchall()
                times.append((time.perf_counter() - start) * 1e3)
        except duckdb.Error as err:
            print(f"{label:26} {name}  FAILED: {' '.join(str(err).split())[:400]}", flush=True)
            continue
        ok = baselines._check(cat, sql, rows, reference)
        print(f"{label:26} {name}  first {times[0]:8.1f} ms   median of last 25 "
              f"{statistics.median(times[5:]):7.2f} ms   {'correct' if ok else 'WRONG'}", flush=True)


def gpu_pinned(compression):
    label = f"pinned, compression {'on' if compression else 'off'}"
    try:
        con.execute(f"set pin_table_compression = {'true' if compression else 'false'}")
        print("pin_table:", con.execute(
            "call pin_table(format = 'duckdb', name = 'lineitem', tier = 'gpu')").fetchall(), flush=True)
    except duckdb.Error as err:
        print(f"{label}: pin FAILED: {' '.join(str(err).split())[:400]}", flush=True)
        return
    run(label)
    con.execute("call unpin_table('lineitem')")


run("not pinned")
gpu_pinned(False)
gpu_pinned(True)
run("not pinned again")
print("done", flush=True)
PY

python -X faulthandler /tmp/pin_test.py 2>&1 | tee "$OUT/pin_test.txt"
rm -f /tmp/pin_test.duckdb /tmp/pin_test.duckdb.wal
echo "results in $OUT"
```

A complete run prints eight timing lines (two queries, four states) and ends with `done`.

## Step 4. Save the results

Commit the folder **whether the test worked or failed**:

```sh
git add -f results/sirius-pin-*/
git commit -m "Sirius pin test"
git push origin sirius
```

Please also say whether any other setting was changed for the third run (other environment variables, or edited files).

## How to read the output

Compare "median of last 25" for the same query.

| Result | Meaning | What follows |
|---|---|---|
| Pinned is at least 20% faster than both "not pinned" states | The pin was used | The comparison stands |
| Pinned and not pinned are within about 20% | Not clear: the pin may not be used, or other work may take most of the time | Do not quote the comparison yet; Shankhanil reads the output with the Sirius source |
| Pinned is slower | Unexpected | The same |
| Any line says `WRONG` | A wrong answer from Sirius | Send the output; the run is not valid |

The 20% threshold is a judgement, chosen before seeing the results. "Not pinned" is not a pure disk read: Sirius keeps file data it has read in host memory, so the **first** time is the closest to a cold read and the median is a re-read from host memory.

## If something goes wrong

| Symptom | What to do |
|---|---|
| `cp: cannot stat`, or `SIRIUS_CONFIG_FILE is not an existing file` | `SIRIUS_CONFIG_FILE` is not set to an existing file: repeat step 2 |
| `NUMA node -1; set initial_number_pools explicitly` | The file lacks `initial_number_pools`: use the file of the third run, or the one in step 2 |
| `No such file or directory: 'data/sf10_tpch/...'` | Wrong folder: run from the clone that has the prepared data |
| `pin FAILED` with an out-of-memory message | Commit the output. Do not change the configuration: it would no longer match the third run |
| It prints nothing for more than 5 minutes | Ctrl-C, then commit what was saved |
| Python crashes | Commit the output: it holds the crash trace |

## Instructions for an AI assistant running this

- Run the steps in order, in the project's virtual environment, and from the repository root.
- Work only on branch `sirius`. Never commit to or push `main`, and never force-push.
- **Do not edit code or scripts.** Do not change the configuration file to make the test pass. The one file you may create is the yaml of step 2, if the original is lost.
- Commit only the new `results/sirius-pin-*` folder.
- Report the full contents of `pin_test.txt` and `sirius_used.yaml`, and whether the configuration is the third run's or a new one. If a step fails and is not in the table above, stop and report the full error.
