# Per-architecture tuning of the fused factorization

How the October 2026 campaign tuned the fused refactorization prototype per GPU
architecture: the knob inventory, the measurement discipline, the step-by-step
procedure for a new device, the mechanisms behind each knob, and the measured
champions. Workload throughout: the 78k-bus ACOPF condensed KKT
(`pglib_opf_case78484_epigrids`, n = 674562, nnz(L) ≈ 14.3M), tuned ordering
(METIS nseps = 4, seed = 3).

## Ground rules (these produced every number below)

1. **Gate every configuration.** A trial is valid only with `info == 0`, the
   residual matching stock, and the factor gate of #177 as restated in T35:
   * (a) **reproducibility**: under `deterministic_mode = 1` the factor, `D`
     and the solution of 20 refactorizations of the same values are bitwise
     equal (run-to-run delta exactly 0). Under `deterministic_mode = 0` the
     run-to-run spread of the atomic extend-add must stay within (b);
   * (b) **accuracy**: the elementwise factor delta of the fused path against
     the stock factorization on the same analysis is no larger than the larger
     of the two paths' own responses to an eps-level perturbation of A (each
     stored entry times `1 + δ`, |δ| ≤ eps: the delta between two roundings of
     one factorization is bounded by the sensitivity of either), and the fused
     factor's backward error ‖PAPᵀ − LDLᵀ‖ is no larger than the stock one's
     within 5%. The eps responses, stock / fused, re-measured on the T35 tree
     (`sens.jl` of #177): 5.5e-8 / 3.7e-8 case118 `"S"`, 7.0e-8 / 6.0e-8
     case1354 `"S"`, 9.8e-8 / 1.4e-7 78k `"S"`; stock 3.6e-8 78k `"SPD"`,
     4.6e-8 case1354 `"SPD"`, 4.9e-11 case118 `"SPD"`. The strict ≤ 1e-8 is
     kept for the well-conditioned harness matrices (bcsstk17/38, lap2d_300,
     lap3d_40; ~1e-13 in practice). The fused `"S"` factor carries a constant
     offset against the stock one (its LDLᵀ kernels round differently: 1.8e-8 /
     2.6e-8 / 1.1e-7 on case118 / case1354 / 78k, each below the fused path's
     own eps response, with backward errors 2.2e-19 / 8.1e-17 / 1.60e-16
     against the stock 2.5e-19 / 8.1e-17 / 1.59e-16); determinism does not
     remove it, (b) bounds it (#181).

   An `info == 0` check alone is insufficient: one race produced a silently
   wrong factor (Δ ≈ 1e-5) with clean info.
2. **Interleave with the baseline.** Shared boxes drift by 2× within an hour;
   A/B/A/B in one process is the only defensible comparison. Three pairs
   minimum; treat sub-2% differences as noise.
3. **Correctness before speed on a new chip.** Run 20 gated refactorizations
   (`bench/e2e/ldl_fused_race.jl`) before believing any timing. This is what caught
   the sm_86/89/Blackwell/gfx906 completion-signal race that sm_70/80/90 hide.
4. **Occupancy arithmetic before submitting sweeps.** Most structural knobs are
   decided by `blocks/SM = min(smem_per_SM ÷ smem_per_block,
   threads_per_SM ÷ workgroup)`; compute it first and you can predict the sign
   of the result (every prediction below held).

## Knob inventory

| knob | where | kind | mechanism |
|---|---|---|---|
| wide-front strategy (`wk`/`mseg`) | plan builder | runtime | host vendor calls vs in-kernel blocked wides + single merged launch; trades ~100 host launches against in-kernel spin residency |
| subtree budget (`subtree_budgets`) | solver option | runtime | regime-A local-memory class; smaller class = more subtree workgroups resident per SM/CU |
| subtree parallelism / amalgamation | solver options | runtime | subtree formation and supernode merging; saturated on every tested arch except amal 32→48 (small win on big-SM parts) |
| ordering (`nd_nseps`, `nd_seed`, `user_perm`) | solver/wrapper | runtime | fill/flops; arch-independent; every instance recomputes (no caching); pin with `user_perm` |
| panel width (`pw`) | plan + kernel `Val` | runtime per-plan | fronts ≤ pw factor in-kernel; packed panel = pw(pw+1)/2 · 8B of shared memory **for every block of the kernel** (one kernel = one shared size) |
| tile size (`tl`) | plan + kernel `Val` | runtime per-plan | syrk tile; shared halves = 2·32·tl · 8B; accumulators = tl²/WGF registers per thread |
| workgroup size (`SDSTuning.workgroup`) | tuning bundle | runtime (>= 128, multiple of 32: the tile roles' register accumulators) | waves per workgroup; latency hiding on wave64 AMD; occupancy on 1536-thread parts |
| spin backoff cap (`SDSTuning.spin_cap`) | tuning bundle | runtime | dependency-counter wake-up latency vs polling traffic |
| CUDA graph replay (`SDSTuning.graph_max_n`) | tuning bundle | runtime | refactorization + inverses and the solve sweeps captured once, replayed as one launch (vendor calls included since the handle binding of #174) |
| fused-solve workgroup (`SDSTuning.solve_workgroup`) | tuning bundle | runtime | work items per front in `fwd2`/`bwd2`: shorter per-front serial work near the root vs idle threads on small fronts |
| per-front wides (`SDSTuning.wide_host_min`) | tuning bundle | runtime | merged plans: fronts wider than it on the host vendor path at a segment boundary |

## Procedure for a new architecture

1. **Correctness:** `bench/e2e/ldl_fused_race.jl` (20 gated refactorizations).
   Any failure: stop, bisect kernel-vs-src-vs-config before timing anything.
2. **Phase profile:** `profile_refact()` — sync-inflated but reveals the split
   (resets / subtrees / mega kernel / host wides / stats). The dominant phase
   picks the first lever: host-wides share ≥50% ⇒ try merged wides first.
3. **Wide strategy:** `mseg_ab.jl`. Decision so far follows one attribute:
   `MAX_THREADS_PER_MULTIPROCESSOR < 2048` (sm_86/89, Blackwell workstation)
   or AMD ⇒ merged wins big (1.6–2.1×); 2048-thread parts (sm_70/80/90) keep
   host wides (merged costs ~1.5 ms there).
4. **Knob sweep:** `tune_platform.jl` (budgets, sp, amal, cw, rows, flip-check
   of the wide strategy), baseline-interleaved. Expect budgets to be the only
   mover: pick the class whose size ≈ `LDS_per_SM ÷ desired_workgroups`.
5. **Structural (only where shared memory allows):** `pw_ab.jl`, `tl_ab.jl`.
   Run the occupancy arithmetic first; on ≤100 KB/SM parts pw=96/tl=64 lose by
   construction, on 228 KB (Hopper) they are free.
6. **Bundle knobs:** `SDSTuning.workgroup` ∈ {128, 256} and `SDSTuning.spin_cap`
   ∈ {128, 16} (runtime, per plan; workgroup has a hard 128 floor). WGF=256 was −20% on wave64 AMD, flat-to-pending on
   NVIDIA; the spin cap matters only on residency-thin parts.
7. **Graphs:** `graph_ab.jl` — small (~1%) and free; keep it on everywhere.
8. **Stack and re-validate:** combine the winners, three gated interleaved
   pairs (`combo_ab.jl`), then 20 gated refactorizations of the final config.

## Mechanisms, compressed

- **2048- vs 1536-thread SMs is the single most predictive attribute.** It
  decides the wide strategy, the subtree budget, and whether the completion
  race (pre-fix) manifested at all.
- **One fused kernel means one shared-memory size.** Any panel/tile growth
  taxes *all* roles' occupancy; it only pays where SM shared memory grew
  faster than the panel (Hopper).
- **Launch overhead doesn't scale with silicon.** The faster the chip, the
  larger the share of host launches and dependency-hop latency; hence merged
  wides and graphs matter more on newer parts, flops-side knobs less.
- **Wave64 wants bigger workgroups.** 128 threads = 2 waves on AMD leaves too
  little in-flight work per workgroup; 256 = 4 waves was −20%.

## Measured champions (fused refactorization, gated, interleaved)

| device | arch | threads/SM | config | SDS | cuDSS |
|---|---|---|---|---|---|
| Quadro GV100 | sm_70 | 2048 | host wides, bud 16K, graph | **24.1 ms** | 24.3 ms |
| A100-80GB | sm_80 | 2048 | host wides, bud 16K | 19–21 ms | 17.3–18.7 ms |
| H200 | sm_90 | 2048 | pending the structural matrix | 13.6 ms so far | 11.1 ms |
| L40S | sm_89 | 1536 | merged, bud 8K, graph | **15.2 ms** | 12.2 ms |
| RTX Pro 6000 | Blackwell | 1536 | merged, bud 8K | **15.8 ms** | 13.5 ms |
| RTX 3080 | sm_86 | 1536 | merged | 32.4 ms (10 GB: kernel-level only) | — |
| Radeon VII | gfx906 | wave64 | merged, bud 8K, WGF 256, cap 16 | **40.0 ms** | — |

All of this is bundled: `SparseDirectSolver.Fused.SDSTuning` holds every knob as a runtime
field, `default_tuning(backend)` is the single per-architecture defaults table,
and `madnlp(m; ..., sds_tuning = SDSTuning(; workgroup = 256))` overrides it.
The portable kernel takes workgroup size and spin cap per plan — nothing is
compile-time or environment-dependent in the wrapper path.

## T34: the fused pipeline on an H200 (sm_90), November 2026

Measured on `kkt` (H200, sm_90, an exclusive Slurm GPU), not on the sm_89 part
the task was written for; the sm_89 defaults are the T33 ones (see below).
Gate as above (info 0, 20 gated refactorizations, interleaved rounds). On the
pglib KKT dumps the fused-vs-stock delta is 1.4e-8 to 1.2e-7 (`"SPD"` 78k;
`"S"` case118/case1354/78k), the same size as the stock path's own
eps-perturbation response and its CPU-vs-CUDA delta on those matrices, and the
backward error of the fused factor equals the stock one to three digits (#177,
measured on this branch), so the rounding-level gate of ground rule 1 holds
there; T34 left every delta at the base's level. The well-conditioned matrices
stay at ≤ 1e-12.

What changed, and the medians of three interleaved rounds (refactorization):

| step | 78k | lap3d_40 | lap2d_300 | bcsstk17 | bcsstk38 |
|---|---|---|---|---|---|
| base (c38e013) | 19.95 | 33.53 | 7.00 | 5.57 | 5.85 |
| 1: `invert_blocked_kernel!` (inverses of L11) | 19.17 | 28.09 | 5.62 | 4.81 | 4.48 |
| 2: gpu-scope `device_fence` | 18.94 | 27.74 | 5.83 | 4.73 | 4.41 |
| 3: one zero + scatter launch for the C groups | 18.82 | 27.48 | 5.68 | 4.63 | 4.37 |

- **Inverses of L11** (#155): `invert_l11_kernel!` spent its time in the fronts
  of width 65..256 (78k: 1.5 of 1.85 ms; lap3d_40: 4.8 ms), where one thread
  walks a column with an O(w²) dependent chain. `invert_blocked_kernel!` (one
  workgroup per front and 32-column block, block forward substitution, the
  diagonal-block inverses in local memory) takes 3 µs on case118 and removes
  that time. Writing the inverse from the PANEL roles (the task's proposal) was
  measured too and dropped: no faster than the blocked kernel over every front
  (78k 18.42 vs 18.25 ms), and the root front's inverse lands on the critical
  path of the counter kernel (+22 µs on case118).
- **Fences** (#154): `SDS.device_fence(A)`, `fence.sc.gpu` through the CUDA
  extension. 1–2% on sm_90 (T33 measured 3.5–8% on sm_89); never slower.
- **Launches**: `czero_scatter_kernel!` replaces `panel_zero_kernel!` and the
  per-C-group `scatter_A!` launches (lap3d_40: 37 → 1). Within noise on the
  device; it and a statically dispatched counter-kernel launch (the plan
  carries the kernel object and its `Val`s) cut the host allocation of a
  refactorization of the 18³ Laplacian from 40.8 KB to 26.7 KB.
- **Subtree budgets / parallelism**: not re-swept (16K stays on 2048-thread
  parts; the subtree launch is one launch, 6.5 µs on case118).

Fused solve (`SDSTuning.solve_workgroup`, coalesced gather in `bwd2_kernel!`,
ms; the base row from the per-process A/B above, the others three in-process
interleaved rounds; the solves of case118/case1354 are launch-bound and noisy):

| | 78k | lap3d_40 | lap2d_300 | bcsstk17 | bcsstk38 | case1354 |
|---|---|---|---|---|---|---|
| base (64, strided gather) | 3.45 | 16.9 | 1.51 | 0.81 | 0.76 | 0.46 |
| coalesced gather, 64 | 2.70 | 11.5 | 1.47 | 0.56 | 0.51 | 0.25 |
| coalesced gather, 128 | **2.23** | 6.48 | 1.19 | 0.34 | 0.32 | 0.24 |
| coalesced gather, 256 | 2.95 | **4.34** | 1.19 | **0.26** | **0.25** | 0.24 |

`bwd2_kernel!` read L21 column by column per work item (32 cache lines per
warp load); 8 work items now share a column. A larger workgroup shortens the
per-front serial work on the fronts near the root; 128 is the 78k optimum
and the sm_90 default (`default_tuning`), 256 wins on the 3-D problems.

Per-front wide strategy (`wide_host_min`, merged plans): on sm_90 `:host`
stays best (lap3d_40: host 27.3, merged 65.7, merged + host above 128 39.3,
above 256 52.6 ms; 78k: 18.4, 19.4, 18.1, 19.3; lap2d_300: 5.45, 8.43, 6.10,
6.41). Off by default; it targets sm_89-class parts (T33: lap3d_40 merged
91.0 vs host 79.3 ms), where it was not measured.

CUDA-graph replay (`graph_max_n`): the solve sweeps gain 3–6% on the small
matrices (case118 0.171 → 0.160, case1354 0.544 → 0.420 (noisy), bcsstk17 0.717
→ 0.696, lap2d_300 1.370 → 1.320 ms), the refactorization is mixed (case118
0.514 vs 0.588, case1354 1.059 vs 1.004 ms; the fronts with host wides are not
captured). Not a clear win: `graph_max_n = 0` in every default. **Capture
constraint (#174), lifted:** cuSOLVER 12.3.5 (CUDA 13.4) invalidates a stream
capture when `cusolverDnSetStream` runs on the stream being captured, which
CUDA.jl 6's pooled capture stream triggers at the first vendor call. The CUDA
extension's `capture_graph` now captures on a fresh non-blocking stream to
which the task's cuSOLVER and cuBLAS handles are bound before the capture
begins (and binds them back afterwards), so the host-wide fronts of the
refactorization and the vendor solve fronts (wider than 256) are captured too;
the guards `isempty(fp.wides)` / `width <= 256` are gone. The permutations of
the solve stay outside the graph, so the graph does not depend on the caller's
vectors; a new values buffer captures again. Measurements with vendor calls in
the graph are in the #174 section below.

## T35: deterministic extend-add, wide tiles and solve (H200, sm_90), November 2026

The fused factorization had three arrival-order (atomic) sums: the extend-add of
C-group parents with several contribution-block children (`ROLE_EA`, every child's
CB chunks pushed with `Atomix.@atomic`), the trailing updates of the in-kernel
wide-front tiles (`ROLE_WTILE`), and the forward-solve scatter. T35 measured two
ordered extend-adds (commit cd94954 has both behind `build_fused_plan(...; ea_mode)`):
*ordered push* (child k's chunks wait until the chunks of children 1..k-1 have
added) and *parent pull* (one role per block of about 8K parent entries, looping
over the children in `child_list` order over host-computed packed ranges), plus
ordered wide tiles (tile `(k, I, J)` waits for panel k-1 on a per-cell Int32
counter) and a pull forward sweep (the PLAN §2.5 update buffers `ws.U`).

One process, all plans built once and swapped, three interleaved rounds, medians
in ms; 20 gated refactorizations per configuration (info 0 everywhere; the run-to-run
factor delta of every ordered configuration is exactly 0). Refactorization:

| matrix | atomic EA (base) | ordered push | parent pull |
|---|---|---|---|
| 78k `"SPD"` | 18.18 | 18.88 | **16.54** |
| 78k `"S"` | 26.66 | 27.00 | **24.86** |
| lap3d_40 `"SPD"` | 27.04 | 27.98 | **24.70** |
| lap3d_40 `"S"` | 65.43 | 66.45 | **63.16** |
| lap2d_300 | 5.38 | 5.60 | **4.82** |
| bcsstk17 | 4.53 | 4.65 | **3.93** |
| bcsstk38 | 3.93 | 3.90 | **3.28** |
| case1354 `"SPD"` / `"S"` | 1.01 / 0.93 | 1.04 / 0.95 | 1.00 / 0.92 |
| case118 `"SPD"` / `"S"` | 0.60 / 0.59 | 0.60 / 0.58 | 0.50 / 0.59 (noise) |

The parent pull is faster than the atomic push everywhere: it enumerates the
packed triangle of each child CB (the push walked the full square and skipped
half), has 2.6x fewer roles on the 78k (3252 vs 8654) and no atomics. The ordered
push is 1-4% slower than the atomic base (the serialized children). Kept: the
parent pull, as the only extend-add (the atomic and push roles are deleted).

Ordered wide tiles cost nothing measurable (parent pull with atomic vs ordered
tiles: 78k `"S"` 24.88 / 24.84, lap3d_40 `"S"` 63.15 / 63.18, `wides = :merged`
`"SPD"`: 78k 17.88 / 17.83, lap3d_40 63.21 / 63.09, lap2d_300 7.90 / 7.90,
bcsstk17 5.68 / 5.66), so they are the only wide-tile path too: the fused
factorization is bitwise reproducible under either `deterministic_mode`.

The pull forward sweep (`deterministic_mode = 1`) costs 4-8% of the solve where
the solve is not launch-bound (78k `"SPD"` 2.23 -> 2.42, `"S"` 2.25 -> 2.42,
lap2d_300 1.17 -> 1.26, `:merged` 78k 2.67 -> 2.80; lap3d_40 6.37 -> 6.45; the
small matrices are within noise): over the 2% noise, so `deterministic_mode = 0`
(the atomic scatter) stays the default. AMDGPU: correctness only (CI).

Gate (b) on the final tree: every matrix passes. The 78k `"S"` fused factor
(now a constant 1.1e-7 against stock, the fused LDLᵀ rounding) is 1.1× the
stock eps response 9.8e-8, as at `main`, and 0.8× the fused path's own
response 1.4e-7; its backward error 1.60e-16 equals the stock 1.59e-16. (b)
was first written against the stock response alone, which that matrix fails
by 1.1× (#181); it now reads against the larger of the two responses plus the
backward error, which is what the #177 analysis supports.

## Scripts

The campaign's one-off sweep drivers (`race_repro.jl`, `fact_lib.jl`'s
`profile_refact`, `mseg_ab.jl`, `pw_ab.jl`, `tl_ab.jl`, `graph_ab.jl`,
`combo_ab.jl`, `tune_platform.jl`, `h200_matrix.jl`, `e2e/amd_tune.jl`) were
not shipped; the committed equivalents are `e2e/ldl_fused_race.jl` (gated
correctness), `e2e/ldl_fused_test.jl` (fused vs stock + same-strategy ratio)
and `e2e/amd_sweep.jl` (knob sweep). Read the procedure above with those
substitutions; CUDA-graph replay (step 7's `graph_ab.jl`) retired with the
consolidation cleanup (no graph kwarg at HEAD). All gates take the
matrix from `bench/data/` and the tuned permutation from `bench/perm_cand3.bin` (not committed).

## #174: graph replay with vendor calls in the captured range (H200, sm_90), November 2026

`capture_graph` binds the cuSOLVER and cuBLAS handles to the capture stream
before capturing (CUDA.jl 6.5.0 / CUDACore 6.5.0, CUDA runtime 13.4,
cuSOLVER 12.3.5), so `_graph_fact_ok`/`_graph_solve_ok` no longer exclude the
host-wide fronts or the solve fronts wider than 256. Reproducer of #174 (256 ×
256 SPD, `vendor_potrf_info!`): plain `CUDA.capture` raises
`CUSOLVER_STATUS_INTERNAL_ERROR`; the new `capture_graph` captures, and five
replays give `info = 0` and a factor bitwise equal to the eager one.

Hazard to keep in mind: the graph bakes in the pointer of the task's cuSOLVER
workspace, which `with_workspace` reallocates when a wider front than any seen
so far asks for a larger buffer. The eager pass before the capture sizes it for
the solver's widest front, so one solver per task is safe; a second, wider
solver in the same task would reallocate it under a replayed graph. T38 (stock
path capture) should size the workspace for every live solver first.

Fused Cholesky (`"SPD"`, `FusedSolver`, `default_tuning` on sm_90 = `wides =
:host`), one NVIDIA H200 idle at the start (`CUDA_VISIBLE_DEVICES=3`, not
through Slurm), Float64. Eager (`graph_max_n = 0`) vs graph (`typemax(Int)`) on
the same solver, same process: 20 graph refactorizations with `info = 0` and
the factor bitwise equal to the eager one on every matrix; the solve under
`deterministic_mode = 1` bitwise equal to the eager solve, and the residuals
under `deterministic_mode = 0` equal to the eager ones to the atomic-order
spread. Times: median of 11 after 3 warm-ups per configuration, three
interleaved rounds; the table gives rounds 2–3 (round 1 still warms the small
matrices), ms.

| matrix | host wides | widest front | refactorization eager → graph | solve eager → graph |
|---|---|---|---|---|
| 78k condensed KKT (n = 674562) | 59 | 182 | 16.75 → 16.11 (−3.8%) | 2.42 → 2.30 |
| lap3d_40 | 42 | 1600 | 24.83 → 24.23 (−2.4%) | 6.56 → 6.49 |
| lap2d_300 | 12 | 300 | 4.67 → 4.51 (−3.4%) | 1.02 → 0.97 |
| bcsstk17 | 13 | 145 | 4.17 → 3.89 (−6.7%) | 0.37 → 0.34–0.49 (noisy) |
| bcsstk38 | 9 | 183 | 3.50 → 3.30 (−5.5%) | 0.35 → 0.32 |
| case1354 condensed_10 | 0 | 46 | 1.05 → 1.00 | 0.24 → 0.23 |
| case118 condensed_10 | 0 | 36 | 0.45–0.68 → 0.58–0.60 (noisy) | 0.166 → 0.156 |
| laplacian3d 18³ (test) | 3 | 324 | 2.31 → 2.19 (−5%) | 0.43 → 0.41 |
| laplacian3d 10³ (test) | 1 | 75 | 0.95 → 0.89 | 0.18 → 0.17 |
| laplacian2d 40² (test) | 0 | 40 | 0.57–0.69 → 0.50–0.63 (noisy) | 0.176 → 0.165 |

Replay now pays a little on every matrix with host-wide fronts (2–7% of the
refactorization, the ~100 host launches of the vendor fronts) and 3–6% of the
solve, at the edge of the 2% noise for the large ones. `graph_max_n` stays 0 in
every default: one GPU, no sm_89/AMD numbers, no MadNLP end-to-end run with
replay, and the gain is within what the T34 ground rules call a marginal win;
turning it on for sm_90 is an owner decision.

## MI300X (gfx942) and the gfx94x defaults, December 2026

Measured end to end, not per refactorization: MadNLP on the 78k instance
(CondensedPreset, SDSSolver, Float64, `tol = 1e-8`, 110 iterations in every run
below), with madsuite-org/MadNLP.jl#808 (fewer host synchronizations) and an SDS
tree carrying #207, #208, #210, #211 and this branch's polls. One process per
sweep; each configuration was solved once to compile and once timed. Single
runs, so treat differences under ~0.3 s as noise. Device: one AMD Instinct
MI300X (a rented VM, exclusive).

Starting point: `wides = :merged`, `subtree_budgets = [8192]`, `workgroup = 256`,
`spin_cap = 16` (the Radeon VII champion above), #209's agent-scope fence,
threaded ordering of #215 with 12 tasks. One knob changed per row:

| configuration | total | factorization | solve |
|---|---|---|---|
| system-scope fence, solve workgroup 128 | 13.99 s | 6.32 s | 5.75 s |
| agent-scope fence, solve workgroup 128 | 14.00 s | 6.14 s | 6.09 s |
| solve workgroup 64 | 15.36 s | 6.34 s | 7.37 s |
| **solve workgroup 256** | 12.55 s | 6.19 s | 4.98 s |
| + spin cap 128 | 13.21 s | 6.42 s | 5.01 s |
| + workgroup 128 | 13.26 s | 6.35 s | 5.01 s |
| + **budgets 16K** | **11.24 s** | 5.90 s | 3.85 s |
| + budgets 12K | 12.58 s | 6.19 s | 4.99 s |
| + budgets 32K | 11.39 s | 6.08 s | 3.71 s |
| + budgets 64K | 11.73 s | 6.48 s | 3.69 s |
| + budgets [16K, 32K] | 11.47 s | 6.14 s | 3.73 s |
| 16K, `nd_nseps = 2` | 13.09 s | 6.92 s | 4.56 s |
| 16K, host wides | 12.00 s | 6.55 s | 3.86 s |
| 16K, threaded ordering with 6 / 24 tasks | 11.92 / 11.84 s | 6.50 / 5.99 s | 3.92 / 3.91 s |
| stock (non-fused) path | 34.39 s | 25.01 s | 7.87 s |

The champion (merged wides, budgets 16K, workgroup 256, spin cap 16, solve
workgroup 256) repeated at 11.32 / 11.50 / 11.68 s. On the MI300X the fence scope
makes no difference, unlike the MI210 below. Most of the gain is in the solve
(the triangular solves): solve workgroup 256 and the larger budget each take
about 1 s off it. In an earlier sweep with the device defaults, libmetis
against the threaded ordering with 16 tasks gave a first factorization of
4.5–4.8 s against 2.3–2.5 s, and 15.5–15.7 s total against 13.8 s.

**Do these settings transfer?** The same instance, each device's previous
default against the champion above (libmetis ordering, two runs each):

| GPU | previous default | MI300X champion |
|---|---|---|
| AMD Instinct MI300X | 15.5–15.7 s | 11.3–11.7 s (with the threaded ordering) |
| AMD Instinct MI210 | 32.2 / 32.4 s | 28.9 / 28.8 s |
| AMD Instinct MI210, with #209's agent-scope fence | 12.0 / 11.8 s | 12.4 / 11.9 s |
| AMD Radeon VII | 18.0 / 17.6 s | 19.0 / 18.9 s |
| NVIDIA RTX 3080 | 14.0 / 14.2 s | 14.8 / 14.8 s |
| Intel Data Center GPU Max 1100 | 30.5 / 29.5 s | 30.3 / 30.7 s |

They help only on gfx94x. On the MI210 the apparent gain disappears once the
agent-scope fence of #209 is in, and the fence alone is worth 20 s there. So
`default_tuning` applies them to `device_arch(backend)` starting with `gfx94`
and nothing else.
