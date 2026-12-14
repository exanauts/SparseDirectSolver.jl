# Changelog

All notable changes to SparseDirectSolver.jl are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). Task ids (`TNN`) refer to `TASKS.md`,
whose Report blocks hold the details and the measurements.

## [Unreleased]

### Added

- Real element types outside the BLAS floats: `DirectSolver`, `FusedSolver` and
  `KKTSolver` accept any `isbits` `AbstractFloat`, which the KernelAbstractions
  dense kernels factor. The case in view is a double-word type of two `Float32`
  such as `DoubleFloats.GPUDouble32`, the software double precision of devices
  without `Float64`. Such a type has no constructor from `Float64`, no promotion
  with it and no atomics, so: the options, which are stored as `Float64`, reach
  the kernels through one conversion built from two `Float32` words (exact to
  about 48 bits; a magnitude beyond `floatmax(Float32)` becomes infinite); the
  Bunch–Kaufman constant is computed in the element type; and the fused solve
  takes the atomic-free forward sweep of `deterministic_mode = 1` and reads the
  results of other workgroups with a plain load wherever the backend has no
  atomic add for the element type (the `atomic_add` capability). `Float32` and
  `Float64` keep their code paths. `default_pivot_epsilon(T)` is
  `eps(T)^(13/16)` for such a type. Tested with `GPUDouble32` on the CPU backend
  and CUDA (`test/test_eltype_double.jl`); DoubleFloats is a test dependency
  only. Not supported on oneAPI: Intel's graphics compiler crashes while it
  compiles a kernel on this element type (Intel Data Center GPU Max 1550,
  oneAPI.jl 2.11), so the test leaves that backend out. The package's test
  suite has not been run on Metal.

### Fixed

- Metal: `reshape(view(A, r), dims...)` of a device array could raise
  `ArgumentError: Attempt to use a freed reference` when the element type is a
  struct, because the temporary view was finalized before the reshaped array
  read its reference. The 15 such sites go through one helper that keeps the
  view alive.

## [0.4.1] - 2026-11-17

### Added

- Diagonal pivoting on the fused pipeline (#167): `KKTSolver(...; factorization
  = :ldl, pivoting = :diagonal)` (`pivot_type = 'D'`, with `pivot_threshold`)
  keeps the default pipeline, so it runs fused on CUDA, AMDGPU and oneAPI and
  stock on the CPU backend and Metal; `fused = true`/`false` and the fallback
  of #200 apply as for `:none`. `FusedSolver` takes `pivot_type = 'D'` and
  `pivot_threshold` for `"S"`: the regime-A subtrees and the fronts of width ≤
  64 pivot with the stock 1×1 rule (threshold test against the whole remaining
  column, interchanges inside the fully-summed block, pivot replacement with
  `pivot_sign`), the wider fronts factor without interchanges; the fused solve
  applies the pivot order. Matching, refinement, refactorization with new
  values (a new pivot sequence with the same plans), `analyze!`, deferred
  analysis and the graph replay work as without pivoting. Bunch–Kaufman stays
  on the stock pipeline. MadNLP's binding can pass `pivoting = :diagonal`
  instead of setting `pivot_type` on the stock inner solver.

### Fixed

- `KKTSolver` with the default `fused = nothing` falls back to the stock
  pipeline when the matrix has no front of width ≤ 256 for the fused solve (a
  dense or nearly dense matrix, such as a KKT system with a dense Hessian or
  Jacobian), instead of raising `NotSupportedError: fused solve: no plan entry
  with fronts of width <= 256` at the first factorization (#200). The choice is
  made at the analysis (the constructor's, the first `factorize!` of a
  deferred analysis, or `analyze!`), right after the symbolic phase, keeps every
  other keyword (the stock pipeline's DirectSolver defaults replace the fused
  tuning when no `tuning` was passed), and holds for the later analyses;
  `pipeline(K)` reports `:stock` from then on. Matrices with such a front stay
  on the fused pipeline, and `fused = true` still raises `NotSupportedError`.

## [0.4.0] - 2026-11-13

### Breaking

- The MadNLP extension (`ext/SparseDirectSolverMadNLPExt.jl`) and the exports
  `SDSSolver` and `SDSSolverOptions` are removed, and MadNLP is no longer a
  weak dependency. The binding is MadNLP's own: `MadCoreGPU.SDSSolver` in
  MadNLP 0.12 (the default sparse solver of `rocMadNLP`, `oneMadNLP` and
  `mtlMadNLP`, selectable in `cuMadNLP`), built on `KKTSolver`. The scripts of
  `bench/e2e/` still use the removed `SDSSolver` and need SparseDirectSolver
  0.3 with MadNLP 0.11 until they are ported.

### Added

- `KKTSolver`, the front end for the KKT systems of an interior-point method:
  pipeline choice (the fused pipeline where the backend runs it, else the stock
  `DirectSolver`), the factorization parameters of `:cholesky` and `:ldl` (no
  pivoting or Bunch–Kaufman), `factorize!` for the refactorization, `solve!`
  in place, and the public `inertia` and `pipeline`. The keyword `matching`
  sets the `matching_alg` of an `L D Lᵀ` (`"algo5"`/`"algo6"` also give the
  2×2 pivot pairs, with or without pivoting), `deferred_analysis = true`
  leaves the analysis to the first `factorize!` on the values present then.
  A `SparseMatrixCSC` is read in place, as `csr_of_transpose` reads it: one
  with spare capacity in `rowval`/`nzval` raises `InvalidValueError`. With
  `"algo1"`–`"algo4"` and no pivoting the analysis looks for no 2×2 pivot
  pairs, as without matching.
- `analyze!(K::KKTSolver)` redoes the analysis (ordering unless `user_perm` is
  set, matching and scaling, 2×2 pivot pairs, symbolic) on the values the
  matrix holds now and factorizes, on either pipeline, keeping the parameters
  of the constructor; the later `factorize!` calls refactorize with the new
  analysis. It is the counterpart of cuDSS's `"analysis"` phase on a
  factorized solver, which MadNLP's binding calls when its refinement rejects a
  solve (`sds_reanalyze_on_improve`, as `cudss_reanalyze_on_improve`).
- The fused `L D Lᵀ` (`FusedSolver` with structure `"S"`, and so `KKTSolver`'s
  default `:ldl` pipeline on CUDA, AMDGPU and oneAPI) replaces small pivots as
  the stock no-pivot `L D Lᵀ` does (`pivot_epsilon`, `pivot_sign`; counted in
  `"npivots"`) and runs with a matching (`matching_alg`: scaled values, the
  2×2 pivot pairs of the ordering, the scaling undone in the solve), so
  `KKTSolver` no longer moves an `L D Lᵀ` with `matching`, `pivot_epsilon` or
  `pivot_sign` to the stock pipeline (#193, #194).
- Iterative refinement on the fused pipeline: `FusedSolver` accepts
  `ir_n_steps` (plain refinement, the residual of the caller's unscaled matrix
  values, the corrections through the fused solve, no host synchronization;
  `ir_tol > 0` and `ir_mode = "fgmres"` raise `NotSupportedError`), and
  `KKTSolver` has the keyword `ir_n_steps`, set on either pipeline (#194).
- `SDSTuning` and `default_tuning` are exported from the top module.
- `matching_alg = "none"` is accepted as the cuDSS 1.0 spelling of matching
  off.

### Changed

- On the CPU backend and on Metal, Cholesky and `L D Lᵀ` without pivoting run
  through `KKTSolver` on the stock pipeline; the removed MadNLP extension
  refused them on the CPU backend.
- The fused `L D Lᵀ` (`FusedSolver` with structure `"S"`) factors with the
  stock default `pivot_epsilon` (`1e-13` for `Float64`, `1e-5` for `Float32`)
  where it used `0` and failed on a zero pivot; `pivot_epsilon = 0` keeps the
  old behaviour. A NaN or infinite pivot still fails the factorization (#194).

## [0.3.0] - 2026-11-09

First registered release.

### Added

- The solver as built by tasks T01–T23 and T31 (`STATE.md` §1, milestones
  M0–M9): the CUDSS.jl handle API (`DirectSolver`, `execute!` with the cuDSS
  phase strings, `setparam!`/`getparam`, the named phase wrappers and the
  `LinearAlgebra` layer); host analysis (AMD or METIS nested dissection,
  supernodes, static factor layout); the three-regime multifrontal Cholesky,
  LDLᵀ/LDLᴴ with in-front Bunch–Kaufman pivoting and LU with in-front threshold
  pivoting; solves with multiple right-hand sides, sub-phases, iterative and
  FGMRES refinement; uniform batches; Schur complement mode; MC64 matching and
  scaling; the CUDA, AMDGPU, oneAPI and Metal extensions.
- `FusedSolver`, the fused pipeline (one dependency-counter factorization
  kernel and a partitioned-inverse solve) behind the `DirectSolver` verbs, for
  real `"SPD"` and no-pivot `"S"` matrices on GPU backends; the MadNLP
  extension's `SDSSolver` is a shell over it, or over a `DirectSolver` for
  `sds_pivoting = :bk` (T33, #153).
- Fused pipeline: blocked `L₁₁` inverses, gpu-scope fences through the
  `device_fence` hook, coalesced backward solve, and the `SDSTuning` fields
  `solve_workgroup`, `wide_host_min` and `graph_max_n` (opt-in CUDA-graph
  replay of refactorization and solve) (T34, #178).
- Fused pipeline: bitwise reproducible factorization (parent-pull extend-add,
  ordered wide-front tiles) in both modes; `deterministic_mode = 1` on
  `FusedSolver` selects the pull forward sweep; `memory_estimates` slots 13
  and 14 report the fused buffers (T35, #182).
- `solve_alg = "algo1"` on `DirectSolver`: the partitioned-inverse fused solve
  after the stock factorization (real `"SPD"`/`"HPD"`, `"S"`/`"H"` with
  `pivot_type = 'N'`, one right-hand side, CUDA/AMDGPU/oneAPI), and the
  `forward_progress(backend)` capability that gates the dependency-counter
  kernels (T36, #187).
- Tests of the MadNLP extension (`test/test_madnlp.jl`, #162, #176).
- The cuDSS 1.0 comparison on an H200 (`bench/comparison/`), with
  `solve_alg = "algo1"` rows, the 78k-bus condensed KKT system and a KKT-only
  overview (#190).

### Changed

- The `:ka` dense fallbacks launch allocation-free (static launch
  configurations); `impl = :auto` takes the vendor binding, then `:ka`, never
  `:generic`. On Metal, panel GEMM/SYRK under `:auto` move from MPS to the
  KernelAbstractions kernels (T32, #184).
- `update!` is public but no longer exported, since CUDA.jl 6.5 exports one
  too: write `SparseDirectSolver.update!` (#144, #185).
- A non-default `max_lu_nnz`, `host_nthreads` or `use_cuda_register_memory`
  warns once (stored, no effect); `schedule = "subtree+level"` raises
  `InvalidValueError` (#159, #185).
- `FusedSolver` also refuses backends without forward progress (Metal), next
  to the CPU backend (T36, #187).
- MadNLP `SDSSolver` with `sds_pivoting = :none` reports the inertia from the
  counts of positive and negative entries of `D` (T33, #153).
- The KernelAbstractions compat is `0.10.3` again (no cap at 0.10.5); the CPU
  allocation checks run in a child process per element type (#188, #189).

### Fixed

- CUDA-graph capture of ranges with cuSOLVER/cuBLAS calls: the vendor handles
  are bound to the capture stream (#174, #185).
- MadNLP `SDSSolver` can be built from a `SparseMatrixCSC` (MadNLP's CPU KKT
  systems) on the CPU backend (#175, #176).
- Flaky static-pivot refinement test on AMDGPU (#179, #178).
- A regime-B front wider than 256 under the fused solve raises
  `NotSupportedError` instead of failing an assertion (T36, #187).

## [0.2.0] and earlier

Internal versions, never released or registered; the history is in `TASKS.md`
and the git log.

[0.4.1]: https://github.com/exanauts/SparseDirectSolver.jl/releases/tag/v0.4.1
[0.4.0]: https://github.com/exanauts/SparseDirectSolver.jl/releases/tag/v0.4.0
[0.3.0]: https://github.com/exanauts/SparseDirectSolver.jl/releases/tag/v0.3.0
