# RustDock Vina

A native Rust AutoDock Vina engine with a CLI, Python API and optional in-process Apple Metal GPU search. Supports Vina, Vinardo and AutoDock4 scoring, dual-mode `--precision exact|fast` search, and parallel exact `f64` Rust final refinement.

## Benchmark results

### v0.3.0 engine overhaul (`1iep`, Apple M3)

Measured on `1iep` (`40` movable atoms, `498` pairs, `--exhaustiveness 4 --cpu 8 --seed 42`) comparing the pre-overhaul baseline (`947db9b`) against `v0.3.0`:

| Backend & Precision | Baseline time | v0.3.0 time | Speedup | Baseline RSS | v0.3.0 RSS | Memory reduction | Best affinity (kcal/mol) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust CPU (`--precision exact`) | 19.15 s | **7.02 s** | **2.73×** | 206.0 MB | **23.0 MB** | **−88.8% (8.96×)** | −13.281 *(0 ULP drift)* |
| Rust CPU (`--precision fast`) | 19.15 s | **6.85 s** | **2.80×** | 206.0 MB | **21.6 MB** | **−89.5% (9.5×)** | exact `f64` refined |
| Rust Metal (`--precision exact`) | 8.14 s | **3.74 s** *(3.19 s warm)* | **2.18–2.55×** | 204.7 MB | **33.8 MB** | **−83.5% (6.05×)** | −13.214 |
| Rust Metal (`--precision fast`) | 8.14 s | **3.68 s** *(3.27 s warm)* | **2.21–2.49×** | 204.7 MB | **34.5 MB** | **−83.1% (5.9×)** | −13.210 |

Key stage improvements on `1iep` (`RUSTDOCK_TIMING=1`):

- **Type tables (`Precalculate`)**: `72.20 ms` → **`0.45 ms`** (**161× faster**, flat active-only symmetric 8 Å tables cut ~162 MB table bloat).
- **Metal startup & shader compilation**: `2,136 ms` → **`59.5 ms`** warm / `258 ms` cold (**8–36× faster** via in-process `objc2-metal`, offline `.metallib` / `MTLBinaryArchive` caching, and zero temp-file I/O).
- **Pair tables (`PrecalculateByAtom`)**: `20.89 ms` → **`1.04 ms`** (**20.1× faster**).
- **Explicit `NonCache` refinement**: `30.43 ms` → **`3.52 ms`** (**8.6× faster**, parallelized across poses with single-pass energy caching and shared `SzvGrid`).
- **Affinity map population**: `138.4 ms` → **`42–45 ms`** (**3.1× faster** via `O(N)` CSR `SzvGrid` and coarse-cell batching; `--batch` reuses parsed receptors and affinity maps incrementally across ligands).
- **CPU inner loop**: zero-allocation `BfgsWorkspace`, dense L1 inverse Hessian, flattened `FlatKinematics` skipping unscored hydrogens, CSR pair evaluation with `fdiv` bypass, `< 5 KB` `SearchModel` worker clones, and 3-loop SIMD-friendly MT19937 (`evalbench` single 2,000-step MC chain: `369.0 ms` → **`293.5 ms`**, bit-exact `-18.137159804`).
- **Metal GPU kernel**: fused `scoreAndGradient` in `bfgsRefine`, eliminated per-thread `atomGradient[64]` stack spilling, `flexibleDock24`/`40`/`64` specialization, `ctz` bitmasks, `rsqrt`, factored FMA trilinear interpolation, and lazy candidate decoding (`0.12 ms`).

### v0.2.0 100-case DUD-E baseline (Apple M3)

Before the `v0.3.0` overhaul, **Metal was 1.36× faster than official Vina and 1.40× faster than Rust CPU** on the completed Apple M3 100-case benchmark (Rust CPU was 2.7% slower than official Vina overall; Metal was faster in 94/100 cases). A fresh 100-case `v0.3.0` run has not yet been published.

100 ligand cases across five targets, 300 runs. Eight CPU threads, exhaustiveness 8, one pose and one trial per backend/case. Timings include startup, map generation, search and refinement.

| Backend (v0.2.0)    | Total time (s) | Mean / case (s) | Speedup vs Vina | Mean absolute affinity difference (kcal/mol) | Median pose RMSD (Å) |
| ------------------- | -------------: | --------------: | --------------: | -------------------------------------------: | -------------------: |
| Official Vina 1.2.7 |         814.28 |            8.14 |           1.00× |                                            — |                    — |
| Rust CPU            |         835.95 |            8.36 |           0.97× |                                        0.062 |                0.118 |
| Rust Metal          |         598.87 |            5.99 |           1.36× |                                        0.104 |                0.178 |

Affinity and pose differences are relative to official Vina's best prediction, not experimental accuracy. This is one run on one Mac; speedup is the ratio of total times.

![Mean docking time by target](benchmarks/results/100-case/2026-10-09/runtime.png)

![Rust affinity estimates compared with official Vina](benchmarks/results/100-case/2026-10-09/affinity.png)

[Full report and pose-RMSD graph](benchmarks/results/100-case/2026-10-09/REPORT.md) · [300 measurements](benchmarks/results/100-case/2026-10-09/results.csv)

## Build and dock

```sh
cargo build --release --workspace
./target/release/vina \
  --receptor receptor.pdbqt --ligand ligand.pdbqt \
  --config box.txt --out poses.pdbqt --metal on
```

Use `--metal off` for CPU (default), `on` to require Metal, or `auto` for CPU fallback. Use `--precision exact` (default, bit-exact `f64` CPU search) or `--precision fast` (`f32` affinity grids/pair tables + `Xoshiro256++` RNG on CPU, fast-math pipelines on Metal; final explicit refinement always runs in exact `f64`). In `--batch` mode, parsed receptors and affinity maps are reused across ligands automatically. Metal runs in-process on macOS 13+ (Apple Silicon or Metal GPU) for a rigid receptor, default Vina scoring, and a ligand with at most 64 heavy atoms and eight torsions. Other supported docking workflows use CPU.

## Run your own benchmark

All 100 included cases:

```sh
./benchmarks/scripts/run-benchmark-100.sh \
  --reference-vina /path/to/official/vina \
  --cpu 8 --exhaustiveness 8 --num_modes 1 --seed 20260717 --trials 1
```

One receptor–ligand pair:

```sh
./target/release/vina-benchmark \
  --receptor receptor.pdbqt --ligand ligand.pdbqt --config box.txt \
  --reference-vina /path/to/official/vina \
  --backends vina,off,on --trials 5 --benchmark-dir benchmark-results
```

The Rust benchmark tool reports timing, affinity differences and pose RMSD, and saves CSV/JSON, poses and logs. The shell script creates a new results folder per run. Use `--backends off,on` to compare only Rust CPU and Metal.

[Python API, experimental controls and validation](docs/USAGE.md) · [Optimization guide](docs/OPTIMIZATION_GUIDE.md) · [Benchmark instructions](benchmarks/README.md) · [Port status and limits](docs/porting/COMPLETE_PORT_STATUS.md)

## Project layout

- `crates/`: Rust engine, CLI, benchmark tool and pose splitter.
- `python/`: Python API and packaging.
- `benchmarks/`: datasets, runner scripts and published measurements.
- `docs/`: usage and porting documentation.
- `tools/`: validation utilities.
- `reference/`: vendored upstream source and fixtures.

Local benchmark runs live in ignored `benchmarks/runs/`; docking experiments live in ignored `outputs/`.
