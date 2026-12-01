# Estimating Pi by Monte Carlo (`pimc`)

Estimating π with the Monte Carlo method, with **serial** and **parallel** (`multiprocessing.Pool`) implementations, experiment scripts that benchmark them, and analysis scripts that plot the results.

**How it works:** draw `n` random points in the unit square, count the points with `x² + y² ≤ 1` (inside the quarter circle), and compute `π ≈ 4 · inside / n`.

**Questions this project answers:**

- How fast does the error shrink as `n` grows? (expected: `O(1/√n)`)
- How much faster does it get with more workers `p`? (speedup, efficiency)
- Why do NumPy and pure Python scale differently? (chunk size, cache, memory bandwidth)
- From which `n` does parallel execution start to pay off?
- If the work grows with the number of workers, does the run time stay constant? (weak scaling)

---

## Table of contents

1. [Quick start](#1-quick-start)
2. [Project structure](#2-project-structure)
3. [Using the library](#3-using-the-library)
4. [Running the experiments](#4-running-the-experiments)
5. [Analysis and plots](#5-analysis-and-plots)
6. [Reading the results](#6-reading-the-results)
7. [Tests](#7-tests)
8. [Notes and limitations](#8-notes-and-limitations)

---

## 1. Quick start

Requirements: Python ≥ 3.11 and [Poetry](https://python-poetry.org/).

```bash
git clone https://github.com/hanthedeveloper/Estimating_Pi_by_Monte_Carlo.git
cd Estimating_Pi_by_Monte_Carlo
poetry install

# Try it out (takes a few seconds)
poetry run python try_parallel.py
```

`poetry install` installs the `pimc` package, its dependencies (`numpy`, `pandas`, `matplotlib`, `pydantic`) and `pytest`.

> **Run every command from the project root folder.** The scripts use relative `results/...` paths; from another folder, files would be written to or read from the wrong place.

Typical workflow:

```
scripts/run_*.py  ──►  results/*.csv  ──►  analyze_*.py  ──►  results/*.png + table in terminal
  (measure)            (raw data)           (analyze)
```

---

## 2. Project structure

```
Estimating_Pi_by_Monte_Carlo/
├── pyproject.toml / poetry.lock   # dependencies (Poetry)
│
├── src/pimc/                      # the library: `import pimc`
│   ├── base.py                    # RunConfig, EstimateResult, PiEstimator (abstract base class)
│   ├── serial.py                  # count_pure, count_numpy, PureSerialEstimator, NumpySerialEstimator
│   ├── parallel.py                # ParallelEstimator (multiprocessing.Pool)
│   ├── benchmark.py               # run_benchmark: runs estimators repeatedly, writes rows to CSV
│   ├── io_utils.py                # append_row: appends one measurement to a CSV
│   └── metrics.py                 # speedup, efficiency, abs_error
│
├── scripts/                       # EXPERIMENTS: take measurements -> results/*.csv
│   ├── run_accuracy.py
│   ├── run_speedup.py
│   ├── run_chunk.py
│   ├── run_smalln.py
│   └── run_weak.py
│
├── analyze_accuracy.py            # ANALYSIS: read results/*.csv -> table + results/*.png
├── analyze_speedup.py
├── analyze_chunk.py
├── analyze_smalln.py
├── analyze_weak.py
│
├── try_parallel.py                # QUICK DEMOS: short runs to see the library working
├── try_pure.py                    #   (they print to the terminal and do not touch the
├── try_chunk.py                   #   experiment results; try_bench.py writes results/try.csv)
├── try_bench.py
│
├── tests/test_estimators.py       # pytest tests
└── results/                       # experiment outputs (CSV) and plots (PNG)
```

---

## 3. Using the library

```python
from pimc.serial import NumpySerialEstimator, PureSerialEstimator
from pimc.parallel import ParallelEstimator

# Serial (NumPy)
r = NumpySerialEstimator().estimate(n=10_000_000, seed=1)
print(r.pi_estimate, r.error, r.elapsed)

# Parallel (4 worker processes, NumPy)
r = ParallelEstimator(workers=4, method="numpy").estimate(n=100_000_000, seed=1)
print(r.workers, r.pi_estimate, r.elapsed)
```

> If you use `ParallelEstimator` in your own script, put the code inside `if __name__ == "__main__":` (as the `try_*.py` files do). This is required by `multiprocessing` on Windows and macOS.

### Estimator classes

| Class | Description |
|---|---|
| `PureSerialEstimator()` | Pure Python loop, serial. The slowest reference baseline. |
| `NumpySerialEstimator(chunk=...)` | NumPy vectorised, serial. The fast baseline. |
| `ParallelEstimator(workers=p, method="numpy" \| "pure", chunk=...)` | Splits `n` points across `p` worker processes and sums the partial counts. |

- `estimate(n, seed=0)` runs one estimation and returns an `EstimateResult`.
- `chunk` is how many points NumPy generates at a time (default `1_000_000`). It controls memory use and cache behaviour and strongly affects the results (see [section 6.5](#65-reading-the-plots)). It is ignored by the pure-Python methods.

### The result object

`EstimateResult` has these fields:

| Field | Meaning |
|---|---|
| `estimator` | Name of the estimator (`numpy_serial`, `parallel_pure`, ...) |
| `n` | Total number of points |
| `workers` | Number of worker processes (1 for serial) |
| `inside` | Number of points inside the quarter circle |
| `elapsed` | Time of the counting step, in seconds |
| `pi_estimate` | `4 · inside / n` |
| `error` | `abs(pi_estimate − π)` |

Invalid inputs raise `ValueError`: `n ≤ 0`, `workers < 1`, `chunk < 1`, `n < workers` (every worker needs at least one point), or an unknown `method`.

### Adding your own estimator

Subclass `PiEstimator` from `pimc.base`, set `name`, and implement `count_inside(n, seed)`. Validation, timing and the `4 · inside / n` formula are inherited, so your estimator is measured exactly like the others and works with `run_benchmark` directly.

### Running your own benchmark

```python
from pimc.benchmark import run_benchmark
from pimc.serial import NumpySerialEstimator
from pimc.parallel import ParallelEstimator

if __name__ == "__main__":
    run_benchmark(
        [NumpySerialEstimator(), ParallelEstimator(workers=4)],
        ns=[10**6, 10**7],           # sample sizes
        repeats=5,                   # repetitions per (estimator, n)
        csv_path="results/mine.csv", # rows are appended here
    )
```

Repetition `r` uses seed `1000 + r` (change with `base_seed=`). Settings are validated before the run starts, and a failing measurement is printed and skipped instead of stopping the whole experiment.

---

## 4. Running the experiments

```bash
poetry run python scripts/run_accuracy.py
poetry run python scripts/run_speedup.py
poetry run python scripts/run_chunk.py
poetry run python scripts/run_smalln.py
poetry run python scripts/run_weak.py
```

| Script | What it measures | Output |
|---|---|---|
| `run_accuracy.py` | `n = 10³ … 10⁸`, NumPy serial and 4-worker parallel, 20 repetitions | `results/accuracy.csv` |
| `run_speedup.py` | **A:** NumPy, `n = 10⁸`, p ∈ {1,2,4,6,8,12}, 10 repetitions. **B:** pure Python, `n = 10⁷`, same p values, 5 repetitions | `results/speedup_numpy.csv`, `results/speedup_pure.csv` |
| `run_chunk.py` | NumPy, `n = 10⁸`, chunk ∈ {10⁶, 10⁵, 10⁴}, p ∈ {1,2,4,6,12}, 5 repetitions | `results/chunk_1000000.csv`, `chunk_100000.csv`, `chunk_10000.csv` |
| `run_smalln.py` | chunk = 10⁴, `n = 10³ … 10⁸`, p ∈ {2,4,6,12}, 10 repetitions | `results/smalln.csv` |
| `run_weak.py` | chunk = 10⁴, 10⁷ points per worker (`n = p · 10⁷`), p ∈ {1,2,4,6,12}, 10 repetitions | `results/weak.csv` |

The worker counts are written for a 6-core / 12-thread CPU. To fit your machine, edit the `P_LIST` constant at the top of each script.

**Warnings:**

- **CSV files are appended to, never overwritten.** Running an experiment twice doubles the rows and distorts the median/mean. Delete the old CSV before re-running.
- Runs can take long (especially `n = 10⁸` and pure Python). Each measurement is written immediately, so an interrupted run keeps the rows collected so far.
- Close other heavy programs while measuring; they distort the timings.

---

## 5. Analysis and plots

After the CSVs exist:

```bash
poetry run python analyze_accuracy.py   # -> results/accuracy.png
poetry run python analyze_speedup.py    # -> results/speedup.png
poetry run python analyze_chunk.py      # -> results/speedup_chunk.png
poetry run python analyze_smalln.py     # -> results/smalln.png
poetry run python analyze_weak.py       # -> results/weak.png
```

Each script prints a summary table and saves a plot:

| Analysis script | Reads | Produces | Table printed in the terminal |
|---|---|---|---|
| `analyze_accuracy.py` | `accuracy.csv` | `accuracy.png` | mean and std of the error per `(estimator, n)` |
| `analyze_speedup.py` | `speedup_numpy.csv`, `speedup_pure.csv` | `speedup.png` | `workers`, `median_s`, `speedup`, `efficiency` |
| `analyze_chunk.py` | `chunk_*.csv`, `speedup_pure.csv` | `speedup_chunk.png` | same as above, per chunk size |
| `analyze_smalln.py` | `smalln.csv` | `smalln.png` | speedup matrix (`n` as rows, `p` as columns) |
| `analyze_weak.py` | `weak.csv` | `weak.png` | `n`, `median_s`, `efficiency`, `scaled_speedup` per `p` |

`analyze_chunk.py` imports `make_table` from `analyze_speedup.py`, so keep both files in the same folder.

The repository already contains the CSVs and plots from the author's machine, so you can run the analysis scripts right after cloning without running any experiment.

---

## 6. Reading the results

### 6.1 CSV format

All CSV files share the same columns. **Each row is one measurement.**

| Column | Meaning |
|---|---|
| `estimator` | `pure_serial`, `numpy_serial`, `parallel_pure`, `parallel_numpy` |
| `n` | Total number of points (summed over all workers) |
| `workers` | Number of worker processes `p` (1 for serial) |
| `repeat` | Repetition number, starting at 0 |
| `seed` | Seed of this measurement: `1000 + repeat` |
| `elapsed` | Wall-clock time of the counting step, in seconds |
| `pi_estimate` | `4 · inside / n` |
| `error` | `abs(pi_estimate − π)` |

Good to know:

- `elapsed` covers only the point counting. Creating and closing the `Pool` is **not** included.
- For the same `(estimator, n, workers, chunk, seed)`, `pi_estimate` and `error` are always identical. `elapsed` varies with the machine and its load.
- `numpy_serial` runs in the main process, while `parallel_numpy` with `workers=1` runs in a separate worker process. Their times can differ slightly even though the code is the same.
- The `chunk` value is **not stored** in the CSV. Find it from the file name or the matching `run_*.py` script.

### 6.2 What each CSV file contains

| File | Rows | Estimators | n | p | chunk | Question it answers |
|---|---|---|---|---|---|---|
| `accuracy.csv` | 240 | `numpy_serial`, `parallel_numpy` | 10³ … 10⁸ | 1, 4 | 10⁶ | How does the error shrink with `n`? Are serial and parallel equally accurate? |
| `speedup_numpy.csv` | 70 | `numpy_serial`, `parallel_numpy` | 10⁸ | 1, 2, 4, 6, 8, 12 | 10⁶ | Speedup and efficiency with NumPy |
| `speedup_pure.csv` | 35 | `pure_serial`, `parallel_pure` | 10⁷ | 1, 2, 4, 6, 8, 12 | none | Speedup and efficiency with pure Python |
| `chunk_1000000.csv` | 30 | `numpy_serial`, `parallel_numpy` | 10⁸ | 1, 2, 4, 6, 12 | 10⁶ | Effect of chunk on scaling |
| `chunk_100000.csv` | 30 | same | 10⁸ | 1, 2, 4, 6, 12 | 10⁵ | same |
| `chunk_10000.csv` | 30 | same | 10⁸ | 1, 2, 4, 6, 12 | 10⁴ | same |
| `smalln.csv` | 300 | `numpy_serial`, `parallel_numpy` | 10³ … 10⁸ | 2, 4, 6, 12 | 10⁴ | From which `n` is parallel faster than serial? |
| `weak.csv` | 60 | `numpy_serial` (p=1 only), `parallel_numpy` | `p · 10⁷` | 1, 2, 4, 6, 12 | 10⁴ | Does the time stay constant when work grows with workers? |

### 6.3 Reading a CSV yourself

```python
import pandas as pd

df = pd.read_csv("results/speedup_numpy.csv")

# For time, use the MEDIAN (not affected by occasional slow runs)
med = df.groupby(["estimator", "workers"])["elapsed"].median()
print("speedup(p=4) =", med[("numpy_serial", 1)] / med[("parallel_numpy", 4)])

# For error, use mean and standard deviation over the repetitions
acc = pd.read_csv("results/accuracy.csv")
print(acc.groupby(["estimator", "n"])["error"].agg(["mean", "std"]))
```

### 6.4 Metrics

| Metric | Formula | Meaning |
|---|---|---|
| Speedup | `S = T_serial / T_parallel` | Above 1 means parallel is faster. The ideal value is `p`. |
| Efficiency | `E = S / p` | 1 is perfect. Low values mean overhead, contention for memory/cache, or load imbalance. |
| Weak-scaling efficiency | `T(1) / T(p)` | 1 if the time stays constant while the work per worker is fixed. |
| Scaled speedup | `p · T(1) / T(p)` | The ideal value in weak scaling is `p`. |

The serial baseline is always **the median serial time from the same CSV** (same `n`, same chunk). Do not mix serial times from different files.

`efficiency > 1` can happen. It is usually measurement noise (especially with few repetitions) or a slightly slow serial baseline, not a real advantage.

### 6.5 Reading the plots

**`accuracy.png`**: accuracy and convergence
- x = `n`, y = mean absolute error, both logarithmic.
- Lines: `numpy_serial` and `parallel_numpy` (mean of 20 repetitions) and the black dashed theory curve `0.8·σ`, with `σ = 4·√(p̂(1−p̂)/n)`.
- A straight line with slope about **−0.5** means the error decreases as `O(1/√n)`. If both estimator lines are close to each other and to the theory line, serial and parallel are equally accurate. At small `n` the spread is large, so the line fluctuates there.

**`speedup.png`**: NumPy vs pure Python
- x = workers `p`, y = speedup. Lines: NumPy (`n = 10⁸`), pure Python (`n = 10⁷`), and the black dashed ideal `S = p`. The vertical dotted line marks the 6 physical cores.
- The closer to the ideal line, the better. Where the curve leaves the ideal line, scaling stalls. Beyond the physical cores, extra workers share cores through hyper-threading, so the gain shrinks or even drops.

**`speedup_chunk.png`**: effect of chunk
- x = `p`, y = speedup (each line relative to the serial run with the same chunk). Lines: NumPy with chunk 10⁶, 10⁵, 10⁴, pure Python (grey dashed), and the ideal line.
- Same code, same machine, only the chunk changes. If the curve gets closer to ideal as the chunk shrinks, the weak scaling comes not from the algorithm but from whether the working set fits in cache.

**`smalln.png`**: small `n` and start-up cost
- x = `n` (log), y = speedup (log). One line per `p` and the black dashed break-even line `speedup = 1`.
- A line below break-even means **parallel is slower than serial**. The `n` where a line crosses 1 is where parallel starts to pay off. For small `n`, the cost of spawning processes and sending data is larger than the work itself.

**`weak.png`**: weak scaling (two panels)
- Left: x = `p`, y = time (dot = median, bar = min–max). The dashed line is the ideal (constant time).
- Right: x = `p`, y = `T(1)/T(p)`. The dashed line at 1 is the ideal.
- Constant time and efficiency near 1 mean good scaling. Wide bars mean scattered measurements, often caused by background load or memory pressure.

---

## 7. Tests

```bash
poetry run pytest
```

`tests/test_estimators.py` checks that:

- serial and parallel estimates are close to π,
- the same seed gives the same result,
- invalid `n`, `workers` and `chunk` raise `ValueError`,
- `RunConfig` rejects invalid values.

---

## 8. Notes and limitations

- **Results are machine-specific.** The included measurements were taken on an Intel Core i5-10500 (6 physical cores, 12 logical cores) with Python 3.13.1. Other processors may show different speedup curves and chunk effects. Re-run the experiments to compare on your own machine.
- **Pool start-up is not timed.** Workers are started before the timer starts. This is negligible for large `n`, but for small `n` the real-world benefit of parallel execution is smaller than shown, and the break-even `n` is actually higher.
- **External load.** Other processes and memory pressure during measurement can increase the spread, especially at `p = 6` and `p = 12`.
- **The cache explanation is a hypothesis.** The chunk/memory-bandwidth interpretation fits the measurements, but cache hit rates were not measured directly (no `perf` or similar).
- **Multiprocessing start method.** On Python 3.13 the Linux default is `fork`. If this changes in later Python versions, timings may be affected.
- **Independent random streams.** Each worker gets its own seed via `SeedSequence(seed).spawn(p)`. Changing the chunk changes how the stream is split, so `pi_estimate` can differ slightly; both are valid Monte Carlo estimates.
- **Dependencies:** change them with `poetry add ...` and commit `pyproject.toml` and `poetry.lock` together. Do not edit `poetry.lock` by hand.
