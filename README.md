# RustDock Vina

A native Rust AutoDock Vina engine with a CLI, Python API, optional in-process Apple Metal GPU search, dual-mode `--precision exact|fast` search, and exact `f64` Rust final refinement. Supports Vina, Vinardo, and AutoDock4 scoring.

## v0.3.0 performance & memory (`1iep`, Apple M3)

Measured on `1iep` (`40` movable atoms, `498` pairs, `--exhaustiveness 4 --cpu 8 --seed 42`) comparing the pre-overhaul baseline (`947db9b`) against `v0.3.0`:

| Backend & precision | Baseline time | v0.3.0 time | Speedup | Baseline RSS | v0.3.0 RSS | Memory saved | Best affinity (kcal/mol) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust CPU (`--precision exact`) | 19.15 s | **7.02 s** | **2.73×** | 206.0 MB | **23.0 MB** | **−88.8% (8.96×)** | −13.281 *(0 ULP drift)* |
| Rust CPU (`--precision fast`) | 19.15 s | **6.85 s** | **2.80×** | 206.0 MB | **21.6 MB** | **−89.5% (9.5×)** | −10.857 *(different RNG stream)* |
| Rust Metal (`--precision exact`) | 8.14 s | **3.74 s** *(3.19 s warm)* | **2.18–2.55×** | 204.7 MB | **33.8 MB** | **−83.5% (6.05×)** | −13.214 |
| Rust Metal (`--precision fast`) | 8.14 s | **3.68 s** *(3.27 s warm)* | **2.21–2.49×** | 204.7 MB | **34.5 MB** | **−83.1% (5.9×)** | −13.210 |

![v0.3.0 runtime and peak memory comparison](benchmarks/results/v0.3.0/runtime-memory.png)

![v0.3.0 stage-by-stage speedups](benchmarks/results/v0.3.0/stage-speedups.png)

Highlights: flat active-only 8 Å tables (**−162 MB** table bloat, **160×** faster setup), in-process `objc2-metal` with offline `.metallib` / `MTLBinaryArchive` caching (**8–36×** faster startup), zero-allocation BFGS with dense L1 Hessian and flat kinematics, fused Metal `scoreAndGradient` kernels, parallel single-pass `NonCache` refinement (**8.6×**), and automatic receptor/map reuse in `--batch` mode. See the [Optimization guide](docs/OPTIMIZATION_GUIDE.md) for architecture details.

## Quick start

```sh
cargo build --release --workspace
./target/release/vina \
  --receptor receptor.pdbqt --ligand ligand.pdbqt \
  --config box.txt --out poses.pdbqt \
  --metal auto --precision exact
```

| Flag | Values | Behavior |
| --- | --- | --- |
| `--precision` | **`exact`** *(default)* | Bit-exact (`0 ULP`) `f64` CPU search (`f64` grids, pair tables, `MT19937`); `-fno-fast-math` on Metal. |
| | **`fast`** | `f32` affinity grids/pair tables + `Xoshiro256++` RNG on CPU (`-ffast-math` on Metal); different stochastic trajectories than `exact`, still thread-count deterministic per seed; final explicit refinement always runs in exact `f64`. |
| `--metal` | **`off`** *(default)* / **`on`** / **`auto`** | CPU only, require in-process Apple Metal GPU (macOS 13+, rigid receptor, Vina scoring, ≤ 64 heavy atoms, ≤ 8 torsions), or automatic CPU fallback. |

Config files accept `precision = fast` and `metal = auto`. In `--batch` mode, parsed receptors and affinity maps are reused across ligands automatically.

## 100-case DUD-E baseline (v0.2.0, Apple M3)

Prior to the `v0.3.0` overhaul, **Metal was 1.36× faster than official Vina and 1.40× faster than Rust CPU** across 100 cases (5 targets, 300 runs, `--cpu 8 --exhaustiveness 8 --num_modes 1`). A fresh 100-case `v0.3.0` run has not yet been published.

| Backend (v0.2.0) | Total time (s) | Mean / case (s) | Speedup vs Vina | Mean \|Δ affinity\| (kcal/mol) | Median RMSD (Å) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official Vina 1.2.7 | 814.28 | 8.14 | 1.00× | — | — |
| Rust CPU | 835.95 | 8.36 | 0.97× | 0.062 | 0.118 |
| Rust Metal | 598.87 | 5.99 | 1.36× | 0.104 | 0.178 |

[100-case report & figures](benchmarks/results/100-case/2026-10-09/REPORT.md) · [300 measurements (CSV)](benchmarks/results/100-case/2026-10-09/results.csv)

## Benchmarks & docs

```sh
# 100 included DUD-E cases
./benchmarks/scripts/run-benchmark-100.sh --reference-vina /path/to/official/vina --cpu 8 --exhaustiveness 8 --num_modes 1 --seed 20260717 --trials 1

# Single receptor–ligand pair (supports --precision exact|fast and --backends off,on)
./target/release/vina-benchmark --receptor receptor.pdbqt --ligand ligand.pdbqt --config box.txt --backends off,on --precision exact --trials 5 --benchmark-dir benchmark-results
```

- [Usage, Python API & Metal controls](docs/USAGE.md)
- [Optimization guide](docs/OPTIMIZATION_GUIDE.md)
- [Benchmark instructions](benchmarks/README.md)
- [Port status & limits](docs/porting/COMPLETE_PORT_STATUS.md)

## Layout

`crates/` (Rust core, CLI, benchmark runner, pose splitter) · `python/` (Python bindings) · `benchmarks/` (datasets, scripts, published results) · `docs/` · `tools/` · `reference/`
