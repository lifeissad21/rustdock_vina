# Exhaustive Optimization Guide — RustDock Vina

A complete, subsystem-by-subsystem performance and memory audit of the entire workspace (`rustdock-vina-core`, `rustdock-vina-cli`, Metal/Swift GPU backend, `rustdock-vina-split`, and the Python bridge). Every finding is verified against the current source code and tagged with its numerical parity impact:

- **Bit-exact**: Identical floating-point results (0 ULP drift).
- **ULP-close**: Same mathematical model, minor floating-point reassociation or `f32` storage (~1e-6 to 1e-3 kcal/mol).
- **Algorithmic**: Changes search/scheduling/representation while targeting equal or better docking quality.

---

## Executive Summary & Bottleneck Map

In the published 100-case DUD-E benchmark ([REPORT.md](../benchmarks/results/100-case/2026-10-09/REPORT.md)), wall times on Apple M3 are:
- **Official Vina 1.2.7**: `814.28 s` (`1.00×`)
- **Rust CPU**: `835.95 s` (`0.97×`)
- **Rust Metal**: `598.87 s` (`1.36×`)

Why both backends leave massive performance on the table:

```mermaid
flowchart LR
    A["Setup & Maps<br/>(~162 MB Precalculate,<br/>2x SzvGrid, O(V*N) build,<br/>batch recomputes all)"] --> B["Search Inner Loop<br/>(Per-step BFGS allocs,<br/>recursive dyn Tree,<br/>hydrogens scored/moved,<br/>Model cloned per task)"]
    A --> C["Metal GPU Search<br/>(Temp files + subprocess +<br/>runtime shader compile,<br/>2x scoring in BFGS,<br/>~4 KB/thread spilling,<br/>pow() w/ fastMath=false)"]
    B --> D["Explicit Refinement<br/>(Sequential NonCache,<br/>2x pose scoring,<br/>Model cloned 5x/pose)"]
    C --> D
    D --> E["Output & Bridge<br/>(Unbuffered map/split I/O,<br/>JSON subprocess Python IPC,<br/>redundant get_poses() calls)"]
```

Addressing all layers below can plausibly yield **3–6× faster CPU docking**, **5–20×+ faster Metal docking**, **5–10× lower peak RAM**, and **10–50× faster batch screening**.

---

## 0. Dual-Mode Precision Architecture (`--precision exact|fast`)

To get **both** strict bit-exact reproducibility against the reference CPU implementation **and** maximum hardware throughput without compromising scientific parity, expose a first-class precision mode across the entire stack:

- **Core API** ([vina.rs](../crates/rustdock-vina-core/src/vina.rs)):
  ```rust
  #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
  pub enum SearchPrecision {
      /// Strict IEEE-754 f64 bit-exact CPU search (matches reference arithmetic order and Boost MT19937).
      #[default]
      Exact,
      /// Approximate high-throughput search (f32 grids/tables, factored FMA trilinear, fast RNG, Metal fast-math).
      /// Final explicit refinement (`finalize_poses`) still runs in exact f64.
      Fast,
  }
  ```
- **CLI** ([options.rs](../crates/rustdock-vina-cli/src/options.rs), [main.rs](../crates/rustdock-vina-cli/src/main.rs)): `--precision exact|fast` (with optional alias `--fast-search` / `--exact-cpu` if desired).
  - Validate interaction with `--metal on`: Metal GPU search is inherently `f32` (so `--metal on --precision exact` should either error clearly with a helpful message or apply `exact` only to CPU map generation + CPU refinement while keeping GPU calibration strict; recommended: require `--precision fast` or explicitly label Metal search as `f32` while controlling `fastMathEnabled` via the flag).
- **Benchmarking & Python** ([rustdock-vina-benchmark/src/main.rs](../crates/rustdock-vina-benchmark/src/main.rs), [server.rs](../crates/rustdock-vina-cli/src/server.rs), [vina_wrapper.py](../python/rustdock_vina/vina_wrapper.py)): Expose `precision` in `Vina` constructor/options and record it in benchmark provenance JSON/CSV so `exact` vs `fast` speedups, affinity deltas, and pose RMSDs are tracked side-by-side.

### Exact vs. Fast Feature Matrix

| Subsystem | `--precision exact` (Bit-Exact CPU) | `--precision fast` (Approximate Fast Search) |
|---|---|---|
| **Compiler / Memory / Layout** | Full LTO, `BfgsWorkspace`, `Arc` shared `Model`, flat torsion tree, skip unscored hydrogens, symmetric 8 Å pair tables, CSR `PairPlan` & `SzvGrid`, `BufWriter` I/O, `--batch` map reuse | Everything in `exact`, plus aggressive compact numeric layouts below |
| **Affinity Grid Storage** | `f64` 3D tiled grids | `f32` 3D tiled grids (halves RAM & L2/L3 bandwidth) |
| **Trilinear Interpolation** | Reference 8-corner IEEE-754 operation order (`F64x2` NEON / SSE2) | Factored 1D lerp (`~15` FMAs vs `48` muls) + 4-wide `f32x4` / `f64x4` multi-atom SIMD |
| **Pair Lookup Tables (`smooth`)** | `f64` `(energy, dor)` flat tables | `f32` `(e0, d0, de, dd)` 16-byte SIMD quads (fits in L2 cache, single-load FMA) |
| **Coordinates / Forces in Search** | `f64` `Vec3` / SoA | `f32` 16-byte aligned `[f32; 4]` / SoA (2× SIMD width) |
| **BFGS Hessian & Trig** | Dense `f64` Hessian, `sin_cos()` (strict IEEE-754) | Dense `f32` (or `f16` on GPU) Hessian, fast polynomial `sin`/`cos` & `rsqrt`, optional L-BFGS for `n > 40` |
| **Monte Carlo RNG** | Boost-compatible MT19937 (modulo-free 3-loop SIMD twist) | `Xoshiro256++` + Lemire range reduction (32 B register state, 0 divisions) |
| **Metal GPU Shader** | `fastMathEnabled = false`, `f32` buffers, strict calibration check | `fastMathEnabled = true`, `t * t` squaring, `rsqrt`, `texture3d_array` (`f32`/`half`), `half` Hessian, SIMD-group cooperative kernel |
| **Final Refinement (`finalize_poses`)** | **Exact `f64` `NonCache`** (parallelized across poses) | **Exact `f64` `NonCache`** (parallelized across poses — guarantees accurate reported energies and coordinates) |

> [!IMPORTANT]
> Because `finalize_poses` always refines and scores candidate poses in exact `f64` (unless `--no_refine` is passed), `--precision fast` isolates all approximations strictly to the stochastic search funnel while keeping final binding affinities and coordinates physically exact.

---

## 1. Memory Footprint, Cache Residency & Allocation Elimination

### 1.1 `Precalculate` ~162 MB Allocation Bloat & 6.76M Wasted Evaluations
- **Where**: [precalculate.rs:122-150](../crates/rustdock-vina-core/src/precalculate.rs#L122-L150), [vina.rs:250](../crates/rustdock-vina-core/src/vina.rs#L250), [scoring_function.rs:74-75](../crates/rustdock-vina-core/src/scoring_function.rs#L74-L75)
- **What happens**: `XS_TYPE_SIZE = 32` ([atom_constants.rs:84](../crates/rustdock-vina-core/src/atom_constants.rs#L84)), so `TriangularMatrix` creates `32 × 33 / 2 = 528` `PrecalculateElement`s. Because `max_cutoff = 20.0` (only used by macrocycle glue pairs) and `factor = 32.0`, every single element allocates `n = 12,803` entries: `smooth` (`204.8 KB`) + `fast` (`102.4 KB`) = **307 KB per pair × 528 = ~162 MB**, across `1,056` separate heap `Vec`s, kept alive in `NonCache`!
  - **84% of every non-glue table** (`r ∈ [8 Å, 20 Å]`, entries `2,050..12,803`) is identically zero.
  - Most of the 528 pairs (e.g., `Si`, `At`, `G0..G3`, `CG0..CG3`, types absent from the receptor/ligand) are never touched.
  - `Cache::populate` only reads `fast`; `NonCache::eval_deriv` only reads `smooth`.
- **Optimizations**:
  1. Only build tables for `(receptor_type, ligand_type)` pairs that actually exist in the system (**Bit-exact**).
  2. Size non-glue tables to `cutoff = 8.0` (`2,050` entries instead of `12,803` — **6.2× smaller**); only size true glue pairs to `max_cutoff` (**Bit-exact**).
  3. Flatten `TriangularMatrix<PrecalculateElement>` into a single contiguous `Vec<Pair>` / `Vec<Fl>` with offset table (removes `1,056` heap allocations and eliminates double pointer indirection on every lookup) (**Bit-exact**).
  4. Build `fast` lazily/only for map population and discard it after `Cache::populate`; keep only `smooth` for `NonCache` (**Bit-exact**).
  5. Optional (`--precision fast`): Store `smooth` as `(f32, f32)` (8 B/entry instead of 16 B) so all active pair tables fit inside L2 cache (**ULP-close**).

### 1.2 `PrecalculateByAtom` Duplicate Asymmetric Tables, Unused Pairs & Dead Tail
- **Where**: [precalculate.rs:199-301](../crates/rustdock-vina-core/src/precalculate.rs#L199-L301)
- **What happens**:
  - Lines 260–273 index **ordered** class pairs `(class(i), class(j))` for all `i <= j`. Because Vina/Vinardo/AD4 pair potentials are symmetric in `(a, b)`, whenever class `A` appears both before and after class `B`, two identical tables `(A, B)` and `(B, A)` are built and stored (**up to 2× redundant RAM**).
  - Builds tables for ALL atom pairs `0..=j`, including fixed/bonded pairs and hydrogens that never appear in any `InteractingPairs` list.
  - Uses `max_cutoff = 20.0` (`12,803` entries) even when `model.glue_pairs.is_empty()` (**6.2× bloat**).
  - Always builds and retains `fast` even though `SearchModel` (`CompiledPairSet::eval_deriv`) only reads `smooth` (**+50% dead RAM**).
  - Allocates a temporary `PrecalculateElement::new(n, factor)` per class pair in the build loop (lines 280–286) and copies it into `smooth`/`fast`.
- **Optimizations**:
  1. Canonicalize class pairs symmetrically `(ci.min(cj), ci.max(cj))` (**Bit-exact**).
  2. Build tables only for pairs present in `ligand.pairs`, `inter_pairs`, `other_pairs`, `glue_pairs` (**Bit-exact**).
  3. Size normal pair tables to `cutoff` (`2,050` entries) and glue pair tables to `max_cutoff` (`12,803` entries) (**Bit-exact**).
  4. Compute directly into flat `smooth` storage without temporary `PrecalculateElement` allocations; compute `fast` lazily or on demand for energy-only `evali`/`evalo`/`eval_inter` (or use `smooth[i].0` midpoint formula inline: `0.5 * (smooth[i].0 + smooth[i+1].0)` — **eliminates `fast` array completely, Bit-exact!**).
  5. Optional (`--precision fast`): Store `smooth` in `f32` pairs or pre-differenced `(e0, d0, e1 - e0, d1 - d0)` quads (`f32x4`, 16 B) for single-load SIMD interpolation (**ULP-close**).

### 1.3 Full `Model` Deep-Cloning Across Workers, Refinement Passes & Pose Queries
- **Where**: [parallel_mc.rs:94](../crates/rustdock-vina-core/src/parallel_mc.rs#L94), [vina.rs:21-22, 156, 474, 652, 712, 744, 808](../crates/rustdock-vina-core/src/vina.rs#L21-L22)
- **What happens**:
  - `Vina` holds two full receptor copies (`self.receptor` and `self.model.grid_atoms`).
  - `ParallelMc::run` calls `let mut task_model = model.clone();` **inside the per-task loop** (once per exhaustiveness task), deep-cloning thousands of immutable receptor `grid_atoms` (thousands of individual `Vec<Bond>` heap allocations!), `atoms`, pair lists, and PDBQT `String` contexts.
  - `optimize_model` ([vina.rs:808](../crates/rustdock-vina-core/src/vina.rs#L808)) deep-clones `Model` AND rebuilds `PairPlan::new(...)` on **every refinement pass** (up to `5 × num_modes` times!).
  - `finalize_poses` (line 652), `get_poses` (line 712), and `get_poses_coordinates` (line 744) each clone the full `Model` again.
- **Optimizations**:
  1. Separate immutable receptor & topology data behind `Arc<ReceptorData>` / `Arc<LigandTopology>` from a tiny mutable `SearchState` (`coords`, `minus_forces`, active `Frame`s — **< 5 KB** total) (**Bit-exact**).
  2. Allocate one `SearchState` per worker thread in `ParallelMc::run` and reuse it across tasks (**Bit-exact**).
  3. Build `PairPlan` once in `Vina::recalculate()` (or `finalize_poses`) and reuse it across all refinement passes and poses (**Bit-exact**).

### 1.4 Per-MC-Step Heap Allocations in `bfgs()` and `MonteCarlo::run`
- **Where**: [bfgs.rs:226-244](../crates/rustdock-vina-core/src/bfgs.rs#L226-L244), [monte_carlo.rs:92, 111-112](../crates/rustdock-vina-core/src/monte_carlo.rs#L92)
- **What happens**:
  - `bfgs()` runs on every global MC step (thousands of times per thread) and heap-allocates `h` (`TriangularMatrix`), `g_new`, `x_new`, `g_orig`, `x_orig`, `p`, and `scratch` (`vec![0.0; 4 * n]`) — **~15+ malloc/free calls per step**.
  - `MonteCarlo::run` calls `let mut candidate = tmp.clone();` every step (allocating `Conf` and `coords: Vec<Vec3>`) and allocates a fresh `Vec<Vec3>` inside `heavy_atom_movable_coords()` every time a pose is saved.
  - `Conf` and `Change` ([conf.rs:295-452](../crates/rustdock-vina-core/src/conf.rs#L295-L452)) use two levels of `Vec` (`Vec<LigandConf>` → `torsions: Vec<Fl>`).
- **Optimizations**:
  1. Introduce a reusable `BfgsWorkspace` struct owned by `MonteCarlo::run` (allocated once per worker thread) and a reusable `candidate: OutputType` copied with `clone_from` (**zero heap allocations in the entire MC + BFGS loop**, **Bit-exact**).
  2. Flatten `Conf` and `Change` torsion storage into a single contiguous `Vec<Fl>` (or inline `SmallVec`/fixed buffer for `≤ 24` DoF) so `Conf` / `Change` copies are a single `memcpy` and BFGS can operate directly on the flat slice without `write_flat`/`read_flat` (**Bit-exact**).
  3. Skip saving/restoring `g_orig` in `bfgs()` when the caller (`QuasiNewton::optimize`) ignores the returned gradient (**Bit-exact**).
  4. Provide a `fill_heavy_atom_movable_coords(&mut Vec<Vec3>)` method to reuse `tmp.coords` capacity (**Bit-exact**).

### 1.5 Struct Packing: `Atom`, `AtomType`, `AtomIndex`, `Bond`, `Vec3`
- **Where**: [atom.rs:4-67](../crates/rustdock-vina-core/src/atom.rs#L4-L67), [atom_type.rs:14-19](../crates/rustdock-vina-core/src/atom_type.rs#L14-L19), [atom_base.rs:5-8](../crates/rustdock-vina-core/src/atom_base.rs#L5-L8), [common.rs:17-19](../crates/rustdock-vina-core/src/common.rs#L17-L19)
- **What happens**:
  - `AtomType` is `4 × usize` = **32 bytes** (all indices `< 40` → fits in `4 × u8` = **4 bytes**, **8× smaller**).
  - `AtomIndex` is `usize + bool + 7B pad` = **16 bytes** → fits in a packed `u32` (MSB = `in_grid`) = **4 bytes** (**4× smaller**).
  - `Bond` is **32 bytes** → with packed `AtomIndex(u32)` + `length: f32` + `rotatable` bitflag (or `u8`), shrinks to **8–12 bytes**.
  - `Atom` is **88 bytes + 1 heap allocation per atom** (`bonds: Vec<Bond>`). A 10,000-atom receptor performs 10,000 separate heap allocations just for bonds.
  - `Vec3` is `[f64; 3]` (24 bytes, unaligned to 16/32B SIMD registers).
- **Optimizations**:
  1. Compact `AtomType` to `[u8; 4]`, `AtomIndex` to packed `u32`, and store bonds in a flat CSR array (`bond_offsets: Vec<u32>`, `bonds: Vec<Bond>`) (**Bit-exact**).
  2. Store hot search coordinates/forces in either SoA (`x`, `y`, `z` slices) or 32-byte aligned `Vec3A` (`#[repr(C, align(32))] [f64; 4]`, or `[f32; 4]` = 16 B for `--precision fast`) to enable aligned SIMD loads/stores (**Bit-exact** for `f64`, **ULP-close** for `f32`).

### 1.6 `SzvGrid` CSR Layout, `O(N)` Construction & Sharing
- **Where**: [szv_grid.rs:14-70](../crates/rustdock-vina-core/src/szv_grid.rs#L14-L70), [vina.rs:259-265](../crates/rustdock-vina-core/src/vina.rs#L259-L265)
- **What happens**:
  - `SzvGrid` stores `Array3d<Vec<usize>>` — hundreds/thousands of separate heap allocations with 8-byte indices.
  - `SzvGrid::new` loops over ALL voxels × ALL relevant receptor atoms (`O(V × N)`).
  - `vina.rs:259-265` constructs `SzvGrid` inside `Cache::populate_with_threads`, drops it, and immediately constructs the **exact same `SzvGrid` again** inside `NonCache::new`.
  - `SzvGrid::possibilities` ([szv_grid.rs:84-100](../crates/rustdock-vina-core/src/szv_grid.rs#L84-L100)) recomputes `4.0 * EPSILON_FL * ...` and 3 divisions per call.
- **Optimizations**:
  1. Build `SzvGrid` once and share/move it into `NonCache` (**Bit-exact**).
  2. Invert the `SzvGrid::new` loop: for each relevant receptor atom, iterate only over voxels within its `±cutoff` AABB (~6³ voxels instead of all `V` voxels), turning `O(V × N)` into `O(N)` (**Bit-exact** if atoms are processed in index order).
  3. Flatten `Array3d<Vec<usize>>` into CSR (`offsets: Vec<u32>`, `atoms: Vec<u32>`), or better yet store packed `(x, y, z, xs_type)` directly in the CSR bucket (SoA per cell) so `Cache::populate` and `NonCache` have zero pointer chasing into `grid_atoms` (**Bit-exact**).
  4. Precompute `inv_cell_size[i] = dim(i) / range[i]` and `tolerance[i]` once in `SzvGrid::new` (**Bit-exact** / **ULP-close** for `mul` vs `div`).

### 1.7 Affinity `Grid` Precision & 3D Cache-Blocked (Tiled) Layout
- **Where**: [grid.rs:7-14, 113-128](../crates/rustdock-vina-core/src/grid.rs#L7-L14), [cache.rs:63](../crates/rustdock-vina-core/src/cache.rs#L63)
- **What happens**:
  - Each `Grid` stores `Array3d<f64>`: a `30×30×30 Å` box at `0.375 Å` spacing is `81³ × 8 B = 4.25 MB` per atom type (`~34–42 MB` for 8–10 types, spilling out of L2 cache).
  - In linear `(x, y, z)` layout, the 8 corners of a voxel sit at `base`, `base + sy`, `base + sz`, `base + sz + sy` — spanning **4 different cache lines** up to `52 KB` apart!
- **Optimizations**:
  1. Under `--precision fast`, store affinity grid voxels in `f32` (halves RAM and memory bandwidth; Metal already uses `f32`) (**ULP-close**).
  2. Store grid data in a **4×4×4 or 8×8×8 3D tiled / Morton-blocked layout** (with 1-voxel halo or tile-boundary handling): 7/8ths of trilinear 8-corner fetches hit **1–2 adjacent cache lines** instead of 4 scattered lines, slashing L1/L2/TLB misses (**Bit-exact**).

---

## 2. CPU Inner Loop & Compute Speedups

### 2.1 Skip Unscored Hydrogen Atoms During Search (`15–40%` Free Speedup!)
- **Where**: [tree.rs:91-108](../crates/rustdock-vina-core/src/tree.rs#L91-L108), [cache.rs:150-163](../crates/rustdock-vina-core/src/cache.rs#L150-L163), [non_cache.rs:88-97](../crates/rustdock-vina-core/src/non_cache.rs#L88-L97)
- **What happens**: In Vina/Vinardo (`AtomTyping::Xs`), hydrogen atoms (`xs = XS_TYPE_SIZE`) have **zero** grid energy, **zero** pair interactions, and **zero** force—yet `AtomFrame::set_coords`, `Cache::eval_deriv`, `NonCache::eval_deriv`, and `AtomFrame::sum_force_and_torque` still rotate every hydrogen coordinate, zero its force, and compute its cross product on **every single BFGS evaluation**!
- **Optimization**: Inside `SearchModel`'s compiled representation, exclude unscored atoms (`canonical_xs_map_type(xs).is_none()` and not in any interacting pair) from the active search atom list; only reconstruct hydrogen coordinates once when writing output poses (`write_model`). Cuts `set_conf`, `grid`, and `write_derivatives` work by **15–40%** (**Bit-exact**).

### 2.2 Flatten the Torsion Tree & Eliminate `&mut dyn Iterator` + `Frame::clone()`
- **Where**: [tree.rs:231-444](../crates/rustdock-vina-core/src/tree.rs#L231-L444), [quaternion.rs:70-76](../crates/rustdock-vina-core/src/quaternion.rs#L70-L76), [common.rs:221-236](../crates/rustdock-vina-core/src/common.rs#L221-L236)
- **What happens**:
  - `set_conf` and `derivative` run on **every single energy/gradient evaluation** and currently recurse through heap-allocated `Vec<Tree<Segment>>`, dispatch through `&mut dyn Iterator<Item = Fl>` / `&mut dyn Iterator<Item = &mut Fl>` (virtual call per torsion!), and copy 128-byte `Frame` structs **by value** (`frame.clone()` at lines 302, 337, 384, 415).
  - `AtomFrame::set_coords` reads `atoms[i].coords` out of 88-byte `Atom` structs (strided by `Vec<Bond>`).
  - `angle_axis_to_quaternion` calls `.cos()` and `.sin()` separately instead of `.sin_cos()`, and calls `normalized_angle(angle)` even though `torsions_increment` already normalized torsions to `[-π, π]`.
  - `normalize_angle` ([common.rs:221-236](../crates/rustdock-vina-core/src/common.rs#L221-L236)) is recursive!
- **Optimizations**:
  1. Compile the torsion tree into a flat pre-order `Vec<FlatNode>` (`parent_idx`, `atom_begin..atom_end`, `torsion_idx`, `relative_origin`, `relative_axis`) + contiguous `local_coords: Vec<Vec3>` + flat `frames: Vec<Frame>`. `set_conf` becomes a sequential forward loop; `write_derivatives` becomes a sequential reverse loop with zero recursion, zero virtual calls, and zero `Frame::clone()` (**Bit-exact**).
  2. Replace `.cos()` + `.sin()` with `(angle * 0.5).sin_cos()`, remove recursive `normalize_angle` (fast-path `[-PI, PI]` check), and skip redundant normalization in `angle_axis_to_quaternion` when called from normalized `Conf` (**Bit-exact** / **ULP-close**).

### 2.3 `Grid::evaluate_aux` & `Cache::eval_deriv` Hot Loop
- **Where**: [grid.rs:81-181](../crates/rustdock-vina-core/src/grid.rs#L81-L181), [cache.rs:147-165](../crates/rustdock-vina-core/src/cache.rs#L147-L165), [simd.rs](../crates/rustdock-vina-core/src/simd.rs)
- **What happens**:
  - `Cache::eval_deriv` loops over `model.atoms()` (88 B stride), calls `canonical_xs_map_type`, checks `t >= nat`, and dispatches through `DockingGrid` enum on every evaluation.
  - `evaluate_aux` executes out-of-bounds `miss`/`region`/`penalty` bookkeeping, `fl_to_sz` bounds branches, and `assert!(base + 1 + sy + sz < data.len())` on every atom even though >99% of atoms are strictly inside the box.
  - Trilinear interpolation uses expanded 8-corner sums (~48 multiplies across `fz` and `xy`).
  - `simd.rs` only has `aarch64` NEON; `x86_64` falls back to scalar `[f64; 2]`.
- **Optimizations**:
  1. Pre-resolve a dense `grid_ptrs: Vec<*const Grid>` or `grid_indices: Vec<u8>` in `SearchModel` and monomorphize `SearchModel<'a, Cache>` vs `SearchModel<'a, Ad4Cache>` (**Bit-exact**).
  2. Add an in-bounds fast path (`s[0] >= 0.0 && s[0] < d0 && ...`) using direct `s[i] as usize`, zero `miss`/`region`/`penalty` math, and guaranteeing `dims[i] >= 2` at `Grid::init` to remove the per-atom `assert!` (**Bit-exact**).
  3. Under `--precision fast`, factor trilinear interpolation into 1D lerps (`c00 = f000 + x*(f100-f000)`, etc. — cuts ~48 muls to ~15 FMAs) (**ULP-close**).
  4. Add `x86_64` SSE2/AVX2/FMA implementation in [simd.rs](../crates/rustdock-vina-core/src/simd.rs) and evaluate 2–4 ligand atoms simultaneously in SIMD (with software prefetch of the next atom's grid corners) (**Bit-exact** / **ULP-close**).

### 2.4 Fix `Ad4Cache::eval_deriv` Per-Atom Deep Clone & 3× Redundant Grid Setup
- **Where**: [ad4cache.rs:137-167](../crates/rustdock-vina-core/src/ad4cache.rs#L137-L167)
- **What happens**:
  - Line 140 executes `let atom = model.atoms()[i].clone();` — **deep-cloning `Atom` (including heap-allocating `Vec<Bond>`) on every movable atom on every energy evaluation!**
  - Calls `evaluate_with_deriv` 3 separate times on the identical `coords` (for type map, electrostatic map `e`, and desolvation map `d`), recomputing `(a, s, mx, my, mz, region, miss, base)` 3×!
- **Optimizations**:
  1. Copy only `(ad_type, charge)` (16 bytes, `Copy`) — never clone `Atom` (**Bit-exact**).
  2. Compute voxel indices, fractional weights, and boundary penalty **once** per atom, then interpolate all 3 maps (type, `e`, `d`) reusing the same weights (**Bit-exact**).

### 2.5 `CompiledPairSet::eval_deriv` Inner Loop
- **Where**: [model.rs:1300-1355](../crates/rustdock-vina-core/src/model.rs#L1300-L1355), [curl.rs:19-49](../crates/rustdock-vina-core/src/curl.rs#L19-L49)
- **What happens**:
  - Line 1344 calls branching `curl_with_derivative` instead of the branch-free `curl_with_derivative_vec` already written in [curl.rs:37](../crates/rustdock-vina-core/src/curl.rs#L37).
  - Line 1329 reloads `*coords.get_unchecked(a)` on every pair instead of caching `coord_a` alongside `force_a` when `a` changes.
  - Line 1320 branches `if a != current_a` on every single pair.
  - Line 1333–1334 does `let i1 = r2_factored as usize; let rem = r2_factored - i1 as Fl;` (FP → GPR → FP stall) and scalar linear interpolation of `p1`/`p2`.
- **Optimizations**:
  1. Switch line 1344 to `curl_with_derivative_vec` and hoist `coord_a` into the `if a != current_a` block (**Bit-exact**).
  2. Store pairs in CSR format grouped by `a` (`groups: Vec<(u32, u32, u32)>`, `targets: Vec<(u32, u32)>`) to eliminate the `if a != current_a` branch completely (**Bit-exact**).
  3. Compute `rem = r2_factored - r2_factored.floor()` (stays in FP pipeline) and interpolate `(e, dor)` with a single `F64x2` load + FMA (`p1 + F64x2::splat(rem) * (p2 - p1)`) (**Bit-exact**).
  4. SIMD-filter `r2 < cutoff_sqr` across 2–4 `b` neighbors at once per `a` group (skipping distant pairs before any table load) (**Bit-exact**).

### 2.6 BFGS Matrix Layout, Algebraic Cleanup & Redundant `set_conf`
- **Where**: [bfgs.rs:171-297](../crates/rustdock-vina-core/src/bfgs.rs#L171-L297), [quasi_newton.rs:26-49](../crates/rustdock-vina-core/src/quasi_newton.rs#L26-L49)
- **What happens**:
  - `flat::minus_mat_vec_product` branches `if i <= j` and computes `j*(j+1)/2` on every `(i, j)` pair.
  - `flat::bfgs_update` recomputes loop-invariant `alpha * r` and `alpha * alpha * (r * r * yhy + r)` inside the `O(n²)` loop.
  - Lines 279–280 copy `g.clone_from(&g_new); g.write_flat(gf);` even though `g_new` was just written to `yf` 10 lines earlier (`gf` could be updated directly from `yf + gf` or swapped via two flat slices!).
  - Line 276 computes `.sqrt() < 1e-5` instead of `< 1e-10`.
  - [quasi_newton.rs:47](../crates/rustdock-vina-core/src/quasi_newton.rs#L47) calls `model.set_conf(&out.c)` unconditionally after `bfgs()`, even when the final accepted `x` is already loaded in `model`!
- **Optimizations**:
  1. For `n ≤ 64` (typical `n = 6..20`, `H` is `0.3–3.2 KB` in L1d), store `H` as a **dense `n × n` row-major matrix**: removes the `if i <= j` branch and triangular index arithmetic, allowing LLVM to auto-vectorize `minus_mat_vec_product` and `bfgs_update` with SIMD FMAs (**Bit-exact**).
  2. Hoist loop-invariant scalars in `bfgs_update`, compare `dot(gf, gf) < 1e-10`, eliminate redundant `write_flat` copies, and skip redundant trailing `model.set_conf` when `model` already matches `out.c` (**Bit-exact**).
  3. Under `--precision fast` for high-DoF flexible receptor docking (`n > 40`), offer L-BFGS (`O(m·n)` instead of `O(n²)`) (**Algorithmic**).

### 2.7 `Cache::populate_with_threads` Map Generation Speed
- **Where**: [cache.rs:353-425](../crates/rustdock-vina-core/src/cache.rs#L353-L425)
- **What happens**:
  - Calls `ig.possibilities(probe_coords)` on **every single fine voxel** `(x, y, z)`, even though each 3 Å `SzvGrid` cell covers ~`8×8×8 = 512` fine voxels!
  - Indexes 88-byte `grid_atoms[*i]` and recomputes `triangular_matrix_index_permissive(nat, t1, *t2)` inside the innermost `(x, y, z, atom, needed_type)` loop!
  - Uses a `Mutex<IntoIter>` per z-plane (minor, can be `AtomicUsize`).
- **Optimizations**:
  1. Iterate over fine voxels **grouped by coarse `SzvGrid` cell** (or cache `possibilities` while the coarse cell is unchanged) — cuts `possibilities()` calls by **~500×** (**Bit-exact**).
  2. Pre-pack `grid_atoms` into compact `(Vec3, u8)` (or SoA `x, y, z, xs`) and precompute a small `pair_index[t1][j]` table (`32 × needed.len()`) before the loop (**Bit-exact**).
  3. Vectorize distance checks (`r2 <= cutoff_sqr`) across 4 consecutive `x` voxels at once (same `y, z`, `x_coords = x0 + [0, 1, 2, 3] * spacing`) against each candidate receptor atom! This transforms map generation into a pure SIMD streaming kernel (**Bit-exact** / **ULP-close**).

### 2.8 `NonCache` Explicit Refinement & `finalize_poses`
- **Where**: [non_cache.rs:85-131](../crates/rustdock-vina-core/src/non_cache.rs#L85-L131), [vina.rs:613-660](../crates/rustdock-vina-core/src/vina.rs#L613-L660)
- **What happens**:
  - `finalize_poses` runs the 5-pass explicit BFGS refinement **sequentially** across all `unique` poses (lines 614–629).
  - Lines 625–628 score every pose with `explicit.eval + eval_inter + evalo + evali`, and then lines 641–650 call `score_with_intra` which **re-evaluates all of those exact same explicit energies a SECOND time** AND recomputes `ConfIndependentInputs::from_model(&self.model)` (which is conformation-independent!) for every pose!
  - `NonCache::eval_deriv` chases `*j` into 88-byte `grid_atoms`, re-checks `canonical_xs_map_type` (already filtered by `SzvGrid::new`), and double-indirections through `Precalculate`.
- **Optimizations**:
  1. Parallelize `finalize_poses` explicit refinement across `self.cpu` threads (**Bit-exact**).
  2. Eliminate the duplicate scoring pass in `finalize_poses` (cache `all`, `flex`, `inter_pairs`, `other`, `lig_intra` from pass 1; compute `ConfIndependentInputs::from_model` once) (**Bit-exact**).
  3. In `NonCache`, store compact SoA receptor coordinates/types inside `SzvGrid` cells and SIMD-filter `r2 < cutoff_sqr` across 2–4 receptor atoms at once, indexing directly into flat `smooth` tables (**Bit-exact**).

### 2.9 RNG, Pose Clustering, Threading & Setup (`assign_bonds`, `initialize_pairs`, `potentials`)
- **MT19937 twist loop** ([random.rs:23-28](../crates/rustdock-vina-core/src/random.rs#L23-L28)): Performs `(i + 1) % 624` and `(i + 397) % 624` (1,248 integer modulos per refill). Split into the standard 3 modulo-free loops (`0..227`, `227..623`, `623`) so LLVM auto-vectorizes the twist (**Bit-exact**).
- **`random_int` division** ([random.rs:119-132](../crates/rustdock-vina-core/src/random.rs#L119-L132)): Cache `bucket = (1u64 << 32) / width` in `mutate_conf` where `width` is constant (**Bit-exact**); under `--precision fast`, use `Xoshiro256++` + Lemire range reduction (**Algorithmic**).
- **Pose clustering** ([coords.rs:4-43](../crates/rustdock-vina-core/src/coords.rs#L4-L43)): Compare squared RMSD against `min_rmsd * min_rmsd * n_atoms` to eliminate `sqrt`; skip sorting when `out` wasn't modified; use `O(K)` insertion sift instead of full `sort_by` (**Bit-exact**).
- **Main thread idle in `ParallelMc::run`** ([parallel_mc.rs:83-125](../crates/rustdock-vina-core/src/parallel_mc.rs#L83-L125)): Even when `display_progress == false` (default in `global_search`), creates an `mpsc::channel` and parks the calling thread waiting on `receiver`. Have the calling thread execute work (spawn `workers - 1` threads) and skip channel creation when `display_progress == false`; reuse a thread pool (`rayon`) across batch/server runs (**Bit-exact**).
- **`assign_bonds`** ([model.rs:542-622](../crates/rustdock-vina-core/src/model.rs#L542-L622)): Replace `HashMap<(i32,i32,i32), Vec<usize>>` (SipHash + 27 hash lookups/atom) with a flat dense 3D spatial grid; hoist `relevant` outside the atom loop; cache `(j, coords, r2)` so the `between` test doesn't recompute distances `O(k²)` times; short-circuit `distance_type_between` for rigid receptor atoms (**Bit-exact**).
- **`is_closure_clash` & `bonded_to`** ([model.rs:810-837, 913-975](../crates/rustdock-vina-core/src/model.rs#L810-L837)): Currently allocates **two `Vec<usize>`s per atom pair** (`O(N²)` allocations!) inside `is_closure_clash` even when no `CG0..CG3` macrocycle atoms exist! Precompute a 4-bit `cg_mask: Vec<u8>` once in `O(N)` so `is_closure_clash` becomes `(cg_mask[i] & cg_mask[j]) != 0`, and use a reusable stamp array instead of `Vec<usize>` + `.contains()` in `bonded_to` (**Bit-exact**).
- **Dynamic dispatch & loop-invariant math in `Potentials`** ([scoring_function.rs:24, 146-168](../crates/rustdock-vina-core/src/scoring_function.rs#L24), [potentials.rs:120-450](../crates/rustdock-vina-core/src/potentials.rs#L120-L450), [int_pow.rs](../crates/rustdock-vina-core/src/int_pow.rs)):
  - Replace `Vec<Box<dyn Potential>>` with static enum/specialized table generators that hoist pair-invariant values (`optimal`, `hydrophobic`, `hbond`, `c_12`, `c_6`, `q1q2`, `solv*vol`) outside the `0..n` loop over `r` (**Bit-exact**).
  - Replace linear-loop `int_pow` with exponentiation by squaring (`int_pow::<12>`: 4 muls instead of 12) and reuse `r6` to compute `r12 = r6 * r6` in `Ad4Vdw` (**Bit-exact** / **ULP-close**).
- **Wasted PDBQT formatting in `get_poses_coordinates` / `get_poses_energies`** ([vina.rs:738-779](../crates/rustdock-vina-core/src/vina.rs#L738-L779)): Both call `self.get_poses(how_many, energy_range)?;` just for argument validation, cloning `Model` and formatting every pose to PDBQT strings only to throw the string away! Extract a tiny `validate_pose_query` helper (**Bit-exact**).

---

## 3. Metal GPU Backend (Turning `1.36×` into `10–50×+`)

### 3.1 Host & Launch Pipeline Overhaul
- **Where**: [metal.rs:120-333](../crates/rustdock-vina-cli/src/metal.rs#L120-L333), [main.swift:83-172](../crates/rustdock-vina-cli/metal/main.swift#L83-L172), [build.rs](../crates/rustdock-vina-cli/build.rs)
- **Current overhead on EVERY single docking call**:
  1. Creates temp dir, serializes `maps.bin` (MBs) via triple-nested `g.data.get(x, y, z)` 4-byte writes, writes `input.json`, writes `grid_score.metal`, writes the embedded Swift binary, `chmod`s it, spawns a child process.
  2. Child process parses JSON, reads `maps.bin`, copies into `MTLBuffer`, **compiles `grid_score.metal` from source at runtime** (`device.makeLibrary(source:)`), runs a separate synchronous GPU calibration dispatch, runs `flexibleDock`, writes `candidates.bin` to disk, and exits.
  3. Rust reads `candidates.bin`, allocates `Vec<f64>` per lane, and runs `engine.model.set(&c)` + `get_heavy_atom_movable_coords()` for **all 4,096 lanes** before sorting and clustering!
- **Optimizations**:
  1. **Offline `.metallib` compilation**: Compile `grid_score.metal` in `build.rs` via `xcrun metal` + `xcrun metallib` and embed the compiled `.metallib` binary (**Bit-exact**, removes runtime compiler latency every run).
  2. **In-process Metal + Zero-copy Unified Memory**: Replace the Swift subprocess + temp files with direct in-process Metal calls (`objc2-metal` or statically linked ObjC/Swift FFI), passing `MTLStorageModeShared` buffers directly from Rust without disk I/O or extra copies (**Bit-exact**).
  3. **Persistent GPU context**: Reuse `MTLDevice`, `MTLCommandQueue`, `MTLComputePipelineState`, and receptor map buffers across batch ligands (and expose Metal in `rustdock-vina-server` / Python) (**Bit-exact**).
  4. **Lazy CPU candidate decoding**: Sort the `lanes` records by energy (`values[3]`) first, then only construct `Conf` and call `engine.model.set(&c)` for top candidates until `modes` clusters are full or remaining energies exceed the worst retained pose (**Bit-exact**).

### 3.2 Kernel & Shader Overhaul (`grid_score.metal`)
- **Where**: [grid_score.metal](../crates/rustdock-vina-cli/metal/grid_score.metal), [main.swift:100-156](../crates/rustdock-vina-cli/metal/main.swift#L100-L156)
- **Optimizations**:
  1. **Fuse `scoreFlexiblePose` + `flexibleDofGradient` (~2× immediate speedup)** ([grid_score.metal:567-593](../crates/rustdock-vina-cli/metal/grid_score.metal#L567-L593)): Currently `scoreFlexiblePose` computes energy + grid gradient (discarding gradient into `ignored`), then `flexibleDofGradient` immediately re-fetches all 8 map corners/atom and re-evaluates all intramolecular pairs a **second time**! Fusing into `scoreAndGradient` (returning both from line search, just like CPU BFGS) nearly halves total GPU work (**Bit-exact**).
  2. **Eliminate ~4 KB/thread stack spilling (huge occupancy gain)** ([grid_score.metal:462, 557-561, 650](../crates/rustdock-vina-cli/metal/grid_score.metal#L557-L561)):
     - Reuse a single `packed_float3 coordinates[MAX_ATOMS]` array across `flexibleDock` and `bfgsRefine` (eliminating the duplicate 1 KB array and removing per-thread `atom.w` map indices).
     - **Eliminate `float3 atomGradient[64]` (1 KB!) completely**: accumulate rigid force, rigid torque, and torsion derivatives directly on the fly (for grid terms, accumulate per-atom force straight into `dofGradient` + ancestor torsions; for intramolecular pairs `(a, b)`, accumulate directly into only torsions where `torsionContains(t, a) != torsionContains(t, b)`!).
     - Place read-only `atoms`, `torsions`, `pairs` in the **`constant`** address space (or copy once into `threadgroup` memory) so Apple GPU's constant cache broadcasts reads across the entire SIMD-group.
     - Use **Metal function constants** to specialize `MAX_ATOMS` (`16`, `32`, `64`) and `MAX_TORSIONS` (`0`, `4`, `8`, `16+`) at pipeline creation — slashes register spill for typical ligands and lifts the hard 8-torsion / 64-atom cap.
     - Under `--precision fast`, store `inverseHessian` in `half` (`fp16`, 210 B instead of 420 B) — BFGS self-corrects via secant updates (**ULP-close**).
  3. **SIMD-group / Threadgroup-cooperative pose evaluation (ultimate GPU architecture)**:
     - Instead of 1 thread per pose (high register pressure, divergence, 4 KB stack), assign **1 SIMD-group (32 threads) or 8–16 threads per pose**: each thread holds 1–4 atoms purely in registers (zero stack spill!), evaluates atoms/pairs in parallel, and uses hardware `simd_sum` reductions for energy, force, torque, and torsion gradients. Unlocks near-100% occupancy and arbitrarily large ligands/flexible residues (**Algorithmic**).
  4. **Fix slow shader math**:
     - Replace `pow(d / 0.5f, 2.0f)` and `pow((d - 3.0f) / 2.0f, 2.0f)` ([grid_score.metal:351-352, 383-384](../crates/rustdock-vina-cli/metal/grid_score.metal#L351-L352)) with simple squaring (`t * t`) (**ULP-close**, massive speedup!).
     - Enable `options.fastMathEnabled = true` ([main.swift:101](../crates/rustdock-vina-cli/metal/main.swift#L101)) under `--precision fast` (**ULP-close**).
     - Test `r2 = dot(delta, delta) >= 64.0f` BEFORE `sqrt`, and use `rsqrt(r2)` to avoid both `sqrt` and `/ distance` ([grid_score.metal:348-349, 380-381, 402](../crates/rustdock-vina-cli/metal/grid_score.metal#L348-L349)).
     - Precompute `xsRadius(a) + xsRadius(b)`, `hydroPair`, `hydrogenPair` on CPU inside `PairData` — or upload a compact 1D pair lookup table (`constant`/`texture1d`) to eliminate `exp()` in the shader altogether (**ULP-close**).
     - Hoist `cos(angle)` and `sin(angle)` out of the per-atom loop in `buildFlexibleCoordinates` ([grid_score.metal:294-319](../crates/rustdock-vina-cli/metal/grid_score.metal#L294-L319)) and iterate active atoms via `ctz(mask)` (`mask &= mask - 1`) instead of scanning `0..atomCount` (same in torsion gradient loop lines 510–514) (**Bit-exact**).
     - Precompute `invSpacing = 1.0f / params.spacing` in `GridParams` (**ULP-close**).
     - Precompute a `float3x3` rotation matrix from `orientation` once per pose (or work in lab frame like CPU `tree.rs`) instead of calling `quaternionRotate` 3–4× per atom (**ULP-close**).
     - Factor the 48-multiply trilinear interpolation into 1D lerps (**ULP-close**).
  5. **Hardware 3D textures (`texture3d_array<float>` / `half`)**:
     - Store affinity maps as `texture3d_array` under `--precision fast` to exploit Apple GPU's Morton-swizzled 3D texture cache and dedicated hardware trilinear interpolation units (**ULP-close**).
  6. **Eliminate SIMD-group divergence & tune threadgroup size**:
     - Tune `threadsPerThreadgroup` beyond `32` (`64`, `128`, `256`) ([main.swift:154](../crates/rustdock-vina-cli/metal/main.swift#L154)).
     - Split the monolithic `flexibleDock` loop into smaller kernel dispatches (or persistent wave-compacted queues) to prevent early-converging lanes from idling behind stragglers in `lineSearch`/`bfgsRefine` and prevent macOS GPU watchdog timeouts on high-exhaustiveness runs (**Algorithmic**).
  7. **Eliminate Amdahl's-law CPU phases under `--metal on`**:
     - **GPU map generation**: Compute `Cache::populate` directly on Metal (parallel over `(x, y, z)` voxels) — builds all affinity maps in milliseconds directly in GPU memory with zero CPU↔GPU transfer!
     - **GPU explicit refinement (or async overlap)**: Port `NonCache` refinement for the top-K poses to Metal (or overlap CPU refinement of ligand `i` with GPU search of ligand `i+1` in batch mode).

---

## 4. Batch Mode, Python Bridge, I/O & Build Toolchain

### 4.1 `--batch` Mode Architecture (10–50× Faster Virtual Screening)
- **Where**: [main.rs:405-414](../crates/rustdock-vina-cli/src/main.rs#L405-L414)
- **What happens**: Every ligand in `--batch` creates a brand-new `Vina::new(...)`, re-reads and re-parses the receptor PDBQT (including `assign_bonds` + `assign_types`), and recomputes all affinity maps + `SzvGrid` from scratch!
- **Optimizations**:
  1. **Reuse receptor, `Precalculate`, `SzvGrid`, and `Cache`** across all batch ligands, incrementally populating only newly encountered atom-type maps (`Cache::populate_with_threads` already skips initialized types!) (**Bit-exact**).
  2. **Ligand-level parallelism on CPU**: Add a batch scheduling mode that docks `cpu` ligands concurrently (1–2 threads/ligand) instead of serializing ligands with `cpu`-way exhaustiveness — eliminates tail stragglers and `finalize_poses` bottlenecks (**Bit-exact** per seed).
  3. **Multi-ligand GPU batching**: Dispatch dozens/hundreds of ligands concurrently in a single Metal command buffer sharing the same receptor affinity maps (**Algorithmic**).

### 4.2 Python Bridge (`rustdock-vina-server` → Native Extension)
- **Where**: [vina_wrapper.py](../python/rustdock_vina/vina_wrapper.py), [server.rs](../crates/rustdock-vina-cli/src/server.rs)
- **Optimizations**:
  1. Replace the JSON-lines subprocess with an in-process **PyO3 (`maturin`)** native extension returning NumPy arrays directly (zero IPC/JSON serialization overhead, `py.allow_threads` releases the GIL, and exposes Metal GPU docking to Python) (**Bit-exact**).
  2. If keeping `server.rs`: reuse a `String` line buffer via `BufRead::read_line`, wrap stdout in `BufWriter`, and deserialize into typed `#[derive(Deserialize)]` structs instead of `serde_json::Value` (**Bit-exact**).

### 4.3 Map & Split File I/O
- **Where**: [cache.rs:277-294, 438-497](../crates/rustdock-vina-core/src/cache.rs#L277-L294), [ad4cache.rs:314-331](../crates/rustdock-vina-core/src/ad4cache.rs#L314-L331), [rustdock-vina-split/src/lib.rs:16-79](../crates/rustdock-vina-split/src/lib.rs#L16-L79), [model.rs:840-863, 1454-1468](../crates/rustdock-vina-core/src/model.rs#L840-L863)
- **Optimizations**:
  1. **Buffer writes**: Wrap `File::create` in `BufWriter` in `Cache::write`, `Ad4Cache::write_one_map`, and `rustdock_vina_split::write_pdbqt` (currently 1 `write()` syscall per grid voxel / PDBQT line!) (**Bit-exact**).
  2. **Stream `read_vina_map`**: Parse linearly into `parsed.data.as_mut_slice()` using `BufReader` (and `fast-float2` crate) instead of `read_to_string` + `Vec<&str>` + `(i % nx, (i / nx) % ny, i / (nx * ny))` divisions (**Bit-exact**).
  3. **Binary mmap map cache**: Optional `.rmap` binary cache format so precomputed grids load in `< 1 ms` via `mmap` instead of parsing millions of ASCII floats (**Bit-exact**).
  4. **Zero-intermediate-String PDBQT output**: Rewrite `write_model` / `coords_to_pdbqt_string` to format directly into a single pre-sized `String` / `BufWriter` instead of 4 `String` allocations per atom (**Bit-exact**).
  5. **Streaming `vina_split`**: Stream models directly to buffered output files instead of storing every line of every model as an individual `String` in memory (**Bit-exact**).

### 4.4 Compiler, Release Profile & Runtime Checks
- **Where**: [Cargo.toml](../Cargo.toml), hot modules across `rustdock-vina-core`
- **Optimizations**:
  1. Add `[profile.release]` in root [Cargo.toml](../Cargo.toml):
     ```toml
     [profile.release]
     lto = "fat"           # or "thin" for faster builds
     codegen-units = 1
     panic = "abort"
     strip = "symbols"
     ```
  2. Add `#[inline]` / `#[inline(always)]` to small hot helpers in [common.rs](../crates/rustdock-vina-core/src/common.rs), [quaternion.rs](../crates/rustdock-vina-core/src/quaternion.rs), [tree.rs](../crates/rustdock-vina-core/src/tree.rs), [brick.rs](../crates/rustdock-vina-core/src/brick.rs), [triangular_matrix_index.rs](../crates/rustdock-vina-core/src/triangular_matrix_index.rs), [random.rs](../crates/rustdock-vina-core/src/random.rs) (**Bit-exact**).
  3. Audit hot-loop `assert!` calls ([grid.rs:97, 118](../crates/rustdock-vina-core/src/grid.rs#L97), [precalculate.rs:153, 158, 342, 353](../crates/rustdock-vina-core/src/precalculate.rs#L153), [szv_grid.rs:94-95](../crates/rustdock-vina-core/src/szv_grid.rs#L94-L95), [tree.rs:92-93, 100-101, 389, 404](../crates/rustdock-vina-core/src/tree.rs#L92-L93), [conf.rs:46](../crates/rustdock-vina-core/src/conf.rs#L46)): validate structural invariants once at construction time (`Grid::init`, `SearchModel::new`) and downgrade inner-loop checks to `debug_assert!` (**Bit-exact**).
  4. **PGO & target-cpu tuning**: Build with `RUSTFLAGS="-C target-cpu=native"` for local/Apple Silicon/AVX2 FMA codegen and Profile-Guided Optimization (`cargo-pgo`) trained on representative DUD-E docking runs.
  5. **Fast allocator**: Link `mimalloc` or `jemalloc` as `#[global_allocator]` in `rustdock-vina-cli` for multi-threaded workloads (**Bit-exact**).

### 4.5 Recommended High-Leverage Crates

| Crate | Target Crate(s) | Purpose & Payoff |
|---|---|---|
| `objc2-metal` + `objc2-foundation` | `rustdock-vina-cli` (macOS `metal` feature) | Direct in-process Metal API with zero-copy unified memory (`MTLStorageModeShared` / `newBufferWithBytesNoCopy`), persistent device/queue/pipelines, and offline `.metallib` loading — eliminates Swift subprocess, JSON, and temp-file disk I/O completely |
| `rayon` | `rustdock-vina-core`, `rustdock-vina-cli` | Persistent work-stealing thread pool for `ParallelMc`, `Cache::populate`, `finalize_poses`, `Precalculate` builds, and ligand-level `--batch` parallelism (eliminates OS thread spawn/teardown per task/ligand) |
| `smallvec` | `rustdock-vina-core` | Stack-inline storage for `Conf`/`Change` torsions (`SmallVec<[Fl; 16]>`), ligands (`SmallVec<[LigandConf; 1]>`), and per-atom bonds — eliminates nested `Vec` indirection and heap allocations in hot search structs |
| `fast-float2` | `rustdock-vina-core` | 5–10× faster ASCII floating-point parsing for `.map` files (`read_vina_map`) and PDBQT coordinates (`parse_pdbqt`) |
| `memmap2` | `rustdock-vina-core` | Zero-copy `mmap` loading of optional binary `.rmap` affinity map caches (`< 1 ms` startup) |
| `mimalloc` | `rustdock-vina-cli`, `rustdock-vina-split` | Drop-in `#[global_allocator]` reducing multi-threaded allocation contention and heap fragmentation |
| `rustc-hash` | `rustdock-vina-core` | Fast `FxHashSet` / `FxHashMap` for PDBQT serial deduplication and non-cryptographic setup tables (if any remain after dense spatial grids) |
| `pyo3` + `numpy` (`maturin`) | New `rustdock-vina-py` crate | Native in-process Python extension replacing the JSON-lines `rustdock-vina-server` subprocess; zero-copy NumPy arrays, GIL release (`py.allow_threads`), and Metal support in Python |

---

## Phased Execution Roadmap

| Phase | Scope | Mode / Parity | Expected Impact |
|---|---|---|---|
| **Phase 1: Zero-Risk Quick Wins & Precision Flag** | Add `SearchPrecision::{Exact, Fast}` + `--precision exact\|fast` CLI/benchmark/Python wiring; `[profile.release]` LTO/CGU=1, `#[inline]`, `BfgsWorkspace` + `candidate` hoisting, `curl_with_derivative_vec` in `CompiledPairSet`, `Ad4Cache` clone fix, `BufWriter` map/split I/O, share `SzvGrid`, drop wasted `get_poses()` in coord/energy queries, batch receptor+map reuse, `is_closure_clash` bitmask, MT19937 3-loop twist | Always on (`exact` & `fast`) — **100% Bit-exact** | **1.3–2.0× CPU**, **10×+ batch**, **10–50× map I/O** |
| **Phase 2: Memory & CPU Core Redesign** | Trim `Precalculate`/`PrecalculateByAtom` to active symmetric 8 Å tables (162 MB → ~2 MB), `Arc` shared `Model` + lightweight `SearchState`, skip unscored hydrogens in search, flatten torsion tree (`FlatNode`), pre-resolved grid types + in-bounds fast path, dense L1 BFGS Hessian, CSR `PairPlan` + `SzvGrid` `O(N)` build, parallel `finalize_poses` + single scoring pass, compact `Atom`/`AtomType` | Always on (`exact` & `fast`) — **100% Bit-exact** | **2.5–4.5× CPU**, **5–10× less RAM** |
| **Phase 3: Metal GPU Overhaul** | Offline `.metallib` + in-process zero-copy Metal, fuse `scoreFlexiblePose`+`flexibleDofGradient`, fix `pow()` & hoist `sin`/`cos` & `ctz` masks, eliminate 4 KB/thread spilling (`atomGradient` + duplicate `coordinates` + function constants), GPU map generation, lazy CPU candidate decode; gate `fastMathEnabled=true`, `half` Hessian, and `texture3d_array` behind `--precision fast` | `--metal on` (`exact` keeps strict Metal math; `fast` enables full GPU approximations; `finalize_poses` stays exact `f64`) | **5–20×+ Metal** (end-to-end) |
| **Phase 4: `--precision fast` CPU Engine & Extreme Polish** | Under `--precision fast`: 3D tiled `f32` CPU affinity grids, `f32` quad pair tables, factored FMA trilinear + 4-wide NEON/AVX2 multi-atom SIMD, `Xoshiro256++` fast RNG, optional L-BFGS for `n > 40`. Cross-mode: SIMD-group cooperative Metal kernel (unlocks >64 atoms / >8 torsions), SoA `NonCache` SIMD, PyO3 native Python extension, ligand-level batch parallelism + GPU multi-ligand batching, PGO | Gated by `--precision fast` (CPU/GPU search) + exact `f64` final refinement | **4–8×+ CPU (`fast`)**, maximum hardware saturation across CPU & Apple Silicon |
