# Element types, tolerances and residuals shared by every test file
# (TASKS.md "Shared test conventions").

using LinearAlgebra
using SparseArrays

# The element types under test: `SELECTED_ELTYPES` (`backends.jl`, from SDS_TEST_ELTYPES; `backends.jl` is
# included before these helpers). `runtests.jl` runs a long test file once per selected element type, each part in
# its own worker: the part sets `Main.SDS_TEST_PART[] = (eltypes, shared)` before the helpers are included
# (`nothing`: all selected element types, one part).
const TEST_PART = isdefined(Main, :SDS_TEST_PART) ? Main.SDS_TEST_PART[] : nothing
const ELTYPES = TEST_PART === nothing ? SELECTED_ELTYPES : TEST_PART[1]
const REAL_ELTYPES = filter(T -> T <: Real, ELTYPES)
const COMPLEX_ELTYPES = filter(T -> T <: Complex, ELTYPES)

"""
    RUN_SHARED

`true` when this run of a test file runs the testsets that do not loop over the
element types (`RUN_SHARED && @testset …`): in the one part of a test file split
by element type that owns them (the `Float64` part, or the first selected type's
when `Float64` is not selected), and always in an unsplit test file.
"""
const RUN_SHARED = TEST_PART === nothing || TEST_PART[2]

"""
    eltypes_among(types) -> Tuple
    eltypes_among(S::Type) -> Tuple

The element types of this part that are among `types` (or subtypes of `S`), for a
testset that runs for some element types only
(`for T in eltypes_among((Float64, ComplexF32))`, `for T in eltypes_among(Complex)`).
When `SDS_TEST_ELTYPES` selects none of `types`, the part that runs the shared
testsets says that the testset is skipped.
"""
function eltypes_among(types)
    if RUN_SHARED && !any(in(types), SELECTED_ELTYPES)
        @info "SDS_TEST_ELTYPES selects none of $(join(types, ", ")): testset skipped"
    end
    return filter(in(types), ELTYPES)
end
eltypes_among(S::Type) = eltypes_among(filter(T -> T <: S, ALL_ELTYPES))

const INTTYPES = (Int32, Int64)

"""
    INT64_ELTYPES

The element types whose parts carry the `Int64` legs of the `INT` loops of the API-level testsets:
one real and one complex carrier, preferring the 8-byte types (`Float64`, `ComplexF64`) when selected
so the historically tested 8-byte-`T` x `Int64` handle-layer pairs survive the default all-four
selection. An `Int64` kernel instance differs from its `Int32` twin in the index type, not in the
precision of `T`, so one part per element-type class covers the API layer while the other parts skip
a second compilation of every kernel family for `Int64` maps (test-suite diet). The deep numeric
Int64 x every-`T` coverage lives in the dedicated "regime-A groups and Int64 maps" testsets and the
cholesky/solve files; host-only index-type tests (`test_matrix.jl`, the symbolic files) still loop
the full `INTTYPES`.
"""
const INT64_ELTYPES = let
    reals = filter(T -> T <: Real, SELECTED_ELTYPES)
    comps = filter(T -> T <: Complex, SELECTED_ELTYPES)
    isempty(reals) && error("SDS_TEST_ELTYPES selected no real type (backends.jl should have refused)")
    creal = Float64 in reals ? Float64 : first(reals)
    ccomp = isempty(comps) ? () : (ComplexF64 in comps ? ComplexF64 : first(comps),)
    (creal, ccomp...)
end

"""
    int_types(T) -> Tuple

`INTTYPES` when `T` is in [`INT64_ELTYPES`](@ref), `(Int32,)` otherwise: the index types a per-eltype
numeric/API testset loops over.
"""
int_types(::Type{T}) where {T} = T in INT64_ELTYPES ? INTTYPES : (Int32,)

"""
    tol(T)

Residual tolerance on well-conditioned generators: `sqrt(eps(real(T)))`.
"""
tol(::Type{T}) where {T} = sqrt(eps(real(T)))

"""
    weak_pivot_tol(T)

Residual tolerance `3·tol(T)` for solves of generators factored without pivoting whose
weak pivots cause element growth, where single precision sits at about `tol(T)`. Measured on
`kkt_matrix(Float32, 300, 150, 1.0; hessian = :indefinite)` with `pivot_type = 'N'` on
oneAPI (Intel Max 1550, IGC 2.34.4; 600 refactorizations): the `solve_alg = "algo1"` residual
reaches 1.63·tol (median 0.97·tol, `deterministic_mode = 1`: 1.13·tol), the stock level-sweep
solve 1.78·tol, no sample above 2·tol.
"""
weak_pivot_tol(::Type{T}) where {T} = 3 * tol(T)

"""
    relres(A, x, b)

Relative residual `‖b - A x‖ / max(‖b‖, 1)`.
"""
relres(A, x, b) = norm(b - A * x) / max(norm(b), one(real(eltype(b))))

"""
    spd_structure(T)

`"SPD"` for real `T`, `"HPD"` for complex `T`.
"""
spd_structure(::Type{T}) where {T} = T <: Real ? "SPD" : "HPD"

"""
    sym_structure(T)

`"S"` for real `T`, `"H"` for complex `T`.
"""
sym_structure(::Type{T}) where {T} = T <: Real ? "S" : "H"

"""
    eigen_inertia(A; atol = 1e-8) -> (npos, nneg, nzero)

Eigenvalue sign counts of a small symmetric/Hermitian matrix (dense eigensolver).
"""
function eigen_inertia(A; atol = 1.0e-8)
    λ = eigvals(Hermitian(Matrix(A)))
    return (count(>(atol), λ), count(<(-atol), λ), count(x -> abs(x) <= atol, λ))
end

"""
    thrown(f) -> Union{Exception, Nothing}

The exception `f()` throws, or `nothing`; for checking exception messages.
"""
function thrown(f)
    try
        f()
    catch e
        return e
    end
    return nothing
end

# ---------------------------------------------------------------------------
# dense layer (T03)

"""
    dense_tol(T)

Relative tolerance of the dense-op tests: `50·eps(real(T))`, applied to a
Frobenius norm of the operands (TASKS.md T03).
"""
dense_tol(::Type{T}) where {T} = 50 * eps(real(T))

"""
    DENSE_SIZES

`(m, n, k)` shapes every dense op is tested on (TASKS.md T03).
"""
const DENSE_SIZES = ((1, 1, 1), (7, 5, 3), (32, 32, 32), (100, 64, 33), (257, 17, 9))

"""
    ipiv_permutation(ipiv, m) -> Vector{Int}

Row permutation `p` of the LAPACK pivot sequence `ipiv` (host vector): applying
the interchanges `i ↔ ipiv[i]` to `1:m` in order, so that `A[p, :] == P * A`.
"""
function ipiv_permutation(ipiv::AbstractVector{<:Integer}, m::Integer)
    p = collect(1:m)
    for (i, q) in enumerate(ipiv)
        p[i], p[q] = p[q], p[i]
    end
    return p
end

# ---------------------------------------------------------------------------
# symbolic engine (T05, T06)

"""
    brute_force_symbolic(A, perm) -> (parent, counts, F)

Dense symbolic elimination of `A[perm, perm]`: the etree (parent = first
off-diagonal nonzero of column `k` of `L`), the column counts (diagonal
included) and the filled pattern `F` (a `BitMatrix`, both triangles).
"""
function brute_force_symbolic(A::SparseMatrixCSC, perm::AbstractVector{<:Integer})
    n = size(A, 1)
    B = A[perm, perm]
    F = falses(n, n)
    for j in 1:n, p in nzrange(B, j)
        F[rowvals(B)[p], j] = true
    end
    for k in 1:n
        F[k, k] = true
    end
    for k in 1:n
        rows = [i for i in (k + 1):n if F[i, k]]
        for i in rows, j in rows
            F[i, j] = true
        end
    end
    parent = zeros(Int, n)
    counts = zeros(Int, n)
    for k in 1:n
        below = findfirst(view(F, (k + 1):n, k))
        parent[k] = below === nothing ? 0 : k + below
        counts[k] = count(view(F, k:n, k))
    end
    return parent, counts, F
end

"""
    offdiag_pattern(A) -> SparseMatrixCSC{Bool}

Off-diagonal stored pattern of `A` as a Boolean sparse matrix.
"""
function offdiag_pattern(A::SparseMatrixCSC)
    I, J, _ = findnz(A)
    keep = I .!= J
    return sparse(I[keep], J[keep], trues(count(keep)), size(A)...)
end

# ---------------------------------------------------------------------------
# numeric phase (T09)

"""
    panel_tol(T)

Elementwise tolerance of device panels against the reference panels, relative
to `max |L|`: `100·eps(real(T))` (TASKS.md T09). This is an exact-order
comparison; use [`growth_tol`](@ref) on generators with element growth (weak
pivots, static pivoting).
"""
panel_tol(::Type{T}) where {T} = 100 * eps(real(T))

"""
    factor_growth(Nr)

Element growth `max(max |L|, max |Uᵀ|) / min σ(pivot)` of the reference factor
`Nr` (`ufactor` is empty for the symmetric structures, then only `L` counts).
The minimum runs over the pivots of `D`: `|d[k]|` of a 1×1 pivot and a lower
bound `|det| / ‖·‖_F` of the smallest singular value of a 2×2 block (whose
diagonal may be zero; the smaller determinant of the symmetric and the
Hermitian block). Perturbed pivots (`±ε`, compared exactly by the tests) are
left out. Also used by `test_numeric_lu.jl`, where `Nr.pivot_kind` can hold
`PIVOT_KIND_PERTURBED`: leaving those out of the minimum only tightens the LU
tolerance.
"""
function factor_growth(Nr)
    n = length(Nr.piv)
    big = max(maximum(abs, Nr.factor; init = zero(real(eltype(Nr.factor)))),
              maximum(abs, Nr.ufactor; init = zero(real(eltype(Nr.ufactor)))))
    d, kind = Nr.d, Nr.pivot_kind
    small = typemax(real(eltype(d)))
    k = 1
    while k <= n
        if kind[k] == SparseDirectSolver.PIVOT_KIND_2X2_FIRST
            a, b, c = d[k], d[n + k], d[k + 1]
            det = min(abs(a * c - b * b), abs(a * c - abs2(b)))
            small = min(small, det / sqrt(abs2(a) + 2 * abs2(b) + abs2(c)))
            k += 2
        else
            kind[k] == SparseDirectSolver.PIVOT_KIND_PERTURBED || (small = min(small, abs(d[k])))
            k += 1
        end
    end
    return big / small
end

"""
    growth_tol(T, Nr)

Elementwise tolerance of device LU/LDLᵀ panels against the reference panels on
matrices with element growth: [`panel_tol`](@ref) scaled by the growth
[`factor_growth`](@ref) of the reference factor, at least `panel_tol(T)`. Two
roundings of the same elimination (the device may fuse multiply-adds, the host
does not) differ by O(eps · growth), not O(eps). The pivot sequence is still
compared exactly.
"""
growth_tol(::Type{T}, Nr) where {T} = panel_tol(T) * max(one(real(T)), real(T)(factor_growth(Nr)))

"""
    ka_cpu_alloc_budget(launches, localmem_bytes) -> Int

Bytes the KernelAbstractions CPU backend itself may allocate for `launches`
kernel launches whose `@localmem` buffers total `localmem_bytes`, on top of
the 1024 B allowed to an allocation-free phase (PLAN §3.9). Without coverage
that is 0: a warmed launch on the KernelAbstractions ≥ 0.10.3 CPU backend
allocates nothing (measured for #145 with a trivial and a `@localmem` kernel:
KA 0.10.3 with and without `--code-coverage=all`, KA 0.10.4 with 1 and 4
threads; `test_helpers` guards it). With `--code-coverage` (CI's
`julia-runtest`) the `@localmem` `MArray`s may be heap-allocated (T09 review
round 1), hence `localmem_bytes` plus 64 B of header per launch. KA 0.10.0–0.10.2
heap-allocated on every launch (96 B measured with a trivial kernel, ~230 B in
PR #133), which a 320 B/launch allowance covered; that allowance hid real
allocations of the numeric phase (~62 KB of headroom, 195 launches, for one
`factorize!` of `random_spd(500, 0.01)`, which itself allocates 512 B), so
it went with the `[compat] KernelAbstractions = "0.10.3"` bound (#145). (Julia
≤ 1.11 also boxed the arguments of every launch behind KA's `__run` inference
barrier; that allowance went with the Julia 1.10 support.)

`@allocated` counts the allocations of the whole process, and KernelAbstractions ≥ 0.10.6
`yield`s after every CPU launch of 50 µs or more, so the other tasks of a test worker
(ParallelTestRunner's communication) are charged to the measured call. The CPU allocation
checks therefore run in a child process without background tasks, `test_allocations.jl`
with `allocations_child.jl` (#188).
"""
function ka_cpu_alloc_budget(launches::Integer, localmem_bytes::Integer)
    b = 1024
    # no per-launch term: KA >= 0.10.3 (the compat bound) launches allocation-free on the
    # CPU backend (#145); only coverage instrumentation may heap-allocate `@localmem`
    Base.JLOptions().code_coverage != 0 && (b += localmem_bytes + 64 * launches)
    return b
end

# A trivial kernel: the per-launch allocation of the KA CPU backend itself (#145), measured by
# `test_allocations.jl` ("KA CPU backend launches allocation-free")
@kernel function ka_launch_probe_kernel!(y)
    i = @index(Global, Linear)
    @inbounds y[i] = i
end

"""
    triangle_view(A, view) -> SparseMatrixCSC

The part of `A` stored for matrix view `view` (`'L'`: `tril(A)`, `'U'`: `triu(A)`, `'F'`: `A`).
"""
triangle_view(A, view) = view == 'L' ? tril(A) : view == 'U' ? triu(A) : A

# Options of the numeric test files, shared with the allocation checks of `test_allocations.jl` (#188).
# T11 (test_numeric_cholesky_a): default budgets (16, 32, 48 KiB): regimes A, B and C on the 3-D Laplacian
# and the random SPD matrix; regime-A subtrees as large as the budgets allow (`subtree_parallelism = 0`; the
# default split leaves these small matrices few or no subtrees, see "subtree_parallelism" in
# test_symbolic_schedule.jl)
const NUMERIC_A_OPTS = Options(subtree_parallelism = 0)
# small budgets and regime-C thresholds: all three regimes on a 2-D Laplacian
const NUMERIC_ABC_OPTS = Options(subtree_budgets = [8192, 16384], regime_c_width = 16, regime_c_rows = 128,
                                 subtree_parallelism = 0)
# Metal only: subtrees of at most 32 fronts, as in the Metal bring-up (T31, which recorded no measured
# reason); the other backends keep the fixture of T11
numeric_abc_opts(backend) =
    backend_name(backend) == "Metal" ? (o = copy(NUMERIC_ABC_OPTS); o.subtree_max_fronts = 32; o) : NUMERIC_ABC_OPTS
# T10 (test_numeric_cholesky_b): regime B below the regime-C thresholds, no regime-A subtrees (T11)
const NUMERIC_B_OPTS = Options(subtree_budgets = Int[])
# both regimes in one analysis: small thresholds send the larger fronts to regime C
const NUMERIC_BC_OPTS = Options(subtree_budgets = Int[], regime_c_width = 16, regime_c_rows = 128)
# T09 (test_numeric_cholesky_c): every front through the level driver: no regime-A subtrees (T11); since T10
# the regime-C path on every front needs `factorization_alg = "algo2"` (regime B: test_numeric_cholesky_b)
const NUMERIC_C_OPTS = Options(subtree_budgets = Int[], factorization_alg = "algo2")
# T12 (test_solve): small budgets and regime-C thresholds: regimes A, B and C on every T09 matrix
const SOLVE_OPTS = Options(subtree_budgets = [8192, 16384], regime_c_width = 16, regime_c_rows = 128)

"""
    numeric_setup(backend, A, INT = Int32; view = 'L', index = 'O', opts) -> (S, Nr, info_ref, Sd, Nd, nz)

Host analysis `S` of the `view` triangle of the SPD/HPD matrix `A` (index base
`index`, options `opts`), its reference factor `Nr` and `info_ref`
(`ref_factorize!`), the analysis adapted to `backend` with `INT` maps, device
storage `Nd` and the values `nz` on `backend` (T09, T10).
"""
function numeric_setup(backend, A::SparseMatrixCSC{T}, ::Type{INT} = Int32; view = 'L', index = 'O',
                       opts = Options(subtree_budgets = Int[])) where {T, INT}
    C = SparseDirectSolver.CSR(triangle_view(A, view); index)
    structure = SparseDirectSolver._structure(spd_structure(T))
    schedule_opts = SparseDirectSolver._backend_schedule_options(backend, structure, opts)
    S = SparseDirectSolver.symbolic_analysis(C, structure, view; opts = schedule_opts,
                                             max_local = SparseDirectSolver.max_local_bytes(backend))
    Nr = SparseDirectSolver.allocate_numeric(S, T)
    info_ref = SparseDirectSolver.ref_factorize!(Nr, S, C.nzval)
    Sd = SparseDirectSolver.adapt(backend, S, INT)
    Nd = SparseDirectSolver.allocate_numeric(Sd, T, backend)
    return S, Nr, info_ref, Sd, Nd, to_device(backend, C.nzval)
end

"""
    panel_error(Nh, Nr)

`max |L_device - L_ref| / max |L_ref|` of a host copy `Nh` of a device factor
and the reference factor `Nr`; compare with [`panel_tol`](@ref).
"""
panel_error(Nh, Nr) = maximum(abs, Nh.factor - Nr.factor) / maximum(abs, Nr.factor)

"""
    ka_dense_localmem(T) -> Int

The largest `@localmem` of one launch of the KernelAbstractions dense fallbacks
(`impl = :ka`, `src/dense/fallback/`) for element type `T`: the two 32×32 tiles
of the GEMM/SYRK kernel (T32). Only counted under `--code-coverage`, see
[`ka_cpu_alloc_budget`](@ref).
"""
ka_dense_localmem(::Type{T}) where {T} = 2 * 32 * 32 * sizeof(T)

# T32 (#53): one call of every `:ka` dense fallback, the flags passed as run-time values, through the
# public entry points and on panel views as in the numeric and solve phases; 15 launches (the allocation
# check of `test_allocations.jl`, #188)
function ka_dense_round!(C, A, B, S, F, P, info, ipiv, C3, A3, F3, X3, flags)
    T = eltype(C)
    for (tA, tB) in flags
        SparseDirectSolver.ka_gemm!(C, A, B, 1, 0; transA = tA, transB = tB)  # 3 launches
    end
    SparseDirectSolver.gemm!(C, A, B, -one(T), one(T); transB = 'C', impl = :ka)
    SparseDirectSolver.syrk!(C, A, 1, 0; uplo = 'U', impl = :ka)
    SparseDirectSolver.herk!(C, A, -1.0, 1.0; uplo = 'L', impl = :ka)
    copyto!(F, S)
    SparseDirectSolver.potrf_info!('L', F, info, 2; impl = :ka)
    SparseDirectSolver.trsm!('R', 'L', 'C', 'N', one(T), F, P; impl = :ka)
    SparseDirectSolver.trsm!('R', 'U', 'T', 'U', one(T), F, P; impl = :ka)
    copyto!(B, A)
    SparseDirectSolver.ka_getrf!(B, ipiv, info)
    SparseDirectSolver.ka_laswp!(C, ipiv; reverse = true)
    SparseDirectSolver.gemm_strided_batched!(C3, A3, A3, one(T), zero(T); transB = 'C', impl = :ka)
    SparseDirectSolver.trsm_strided_batched!('L', 'L', 'N', 'N', one(T), F3, C3; impl = :ka)
    SparseDirectSolver.ka_potrf!('L', X3, info; offset = 1)
    SparseDirectSolver.ka_chol_check_info!(info, 2, F)
    return nothing
end

# bytes allocated by `rounds` calls of `ka_dense_round!` (in a function: a loop in the testset's
# scope would allocate itself)
ka_dense_rounds_allocated(args, rounds) = @allocated for _ in 1:rounds
    ka_dense_round!(args...)
end

"""
    numeric_alloc_budget(S, T; impl = :auto) -> Int

[`ka_cpu_alloc_budget`](@ref) for one `factorize!` of the analysis `S` with
element type `T` and `impl = :auto` on the CPU backend: at most three
assembly launches per launch group, one `ka_chol_check_info!` and one
`pack_add!` per front and the statistics launch; `@localmem` of the statistics
kernel plus, per group, that of the largest fused regime-B kernel (packed
64×64 triangle, status, pivot) or of the largest regime-A kernel (48 KiB).
`impl = :ka` (T32) adds the KA dense launches of a regime-C front (diagonal
clamp, `potrf`, `trsm`, `syrk`/`herk`) with [`ka_dense_localmem`](@ref) each.
"""
function numeric_alloc_budget(S, ::Type{T}; impl::Symbol = :auto) where {T}
    ngroups = length(S.schedule.groups)
    launches = 3 * ngroups + 2 * SparseDirectSolver.nsupernodes(S) + 1
    localmem = SparseDirectSolver.STATS_WORKGROUP * sizeof(Int64) +
               ngroups * max(64 * 65 ÷ 2 * sizeof(T) + sizeof(Int32) + sizeof(real(T)),
                             maximum(SparseDirectSolver.SUBTREE_LOCAL_SIZES))
    if impl === :ka
        dense = 4 * SparseDirectSolver.nsupernodes(S)
        launches += dense
        localmem += dense * ka_dense_localmem(T)
    end
    return ka_cpu_alloc_budget(launches, localmem)
end

"""
    nregime(S, r) -> Int

Number of supernodes of the analysis `S` that the schedule assigns to regime `r`
(`SparseDirectSolver.REGIME_A`, `REGIME_B` or `REGIME_C`).
"""
nregime(S, r) = count(==(r), S.schedule.regime)

# bytes allocated by one `factorize!(N, S, nz)`, checked against `numeric_alloc_budget` by `test_allocations.jl`
# (#188); one (identical) function per numeric test file it stands for (T09 regime C, T10 regime B, T11 regime A)
numeric_a_allocated(N, S, nz) = @allocated SparseDirectSolver.factorize!(N, S, nz)
numeric_b_allocated(N, S, nz) = @allocated SparseDirectSolver.factorize!(N, S, nz)
numeric_c_allocated(N, S, nz; impl::Symbol = :auto) = @allocated SparseDirectSolver.factorize!(N, S, nz; impl)

"""
    pack_lower(C) -> Vector

Column-major packed lower triangle of the square matrix `C` (`m(m+1)/2`
entries), the storage of contribution blocks on the update stack (T11).
"""
pack_lower(C::AbstractMatrix) = [C[i, j] for j in axes(C, 2) for i in j:size(C, 1)]

"""
    unpack_lower(v, m) -> Matrix

The `m×m` lower-triangular matrix (zero strict upper triangle) of the packed
vector `v` ([`pack_lower`](@ref)).
"""
function unpack_lower(v::AbstractVector{T}, m::Integer) where {T}
    C = zeros(T, m, m)
    q = 1
    for j in 1:m, i in j:m
        C[i, j] = v[q]
        q += 1
    end
    return C
end

# ---------------------------------------------------------------------------
# solve phase (T12)

"""
    variant_tol(T)

Relative distance allowed between the atomic and the deterministic forward
sweep, and between a multi-RHS solve and column-by-column solves:
`10·eps(real(T))` of `‖x‖` (TASKS.md T12).
"""
variant_tol(::Type{T}) where {T} = 10 * eps(real(T))

"""
    solve_setup(backend, A, INT = Int32; opts, nrhs = 5) -> (S, Sd, Nd, ws)

[`numeric_setup`](@ref) of the SPD/HPD matrix `A` (lower triangle) followed
by the device factorization (asserted to succeed) and a solve workspace for
`nrhs` right-hand sides on `backend` (T12).
"""
function solve_setup(backend, A::SparseMatrixCSC{T}, ::Type{INT} = Int32; opts = Options(),
                     nrhs::Integer = 5) where {T, INT}
    S, _, _, Sd, Nd, nz = numeric_setup(backend, A, INT; opts)
    SparseDirectSolver.factorize!(Nd, Sd, nz) == 0 || error("solve_setup: the factorization failed")
    return S, Sd, Nd, SparseDirectSolver.allocate_solve(Sd, T, backend, nrhs)
end

"""
    device_solve(backend, ws, Sd, Nd, b; kwargs...) -> host solution

Copy `b` to `backend`, run `sweep_solve!` with `kwargs` and return the solution
on the host.
"""
function device_solve(backend, ws, Sd, Nd, b::AbstractArray; kwargs...)
    bd = to_device(backend, b)
    return to_host(SparseDirectSolver.sweep_solve!(similar(bd), ws, Sd, Nd, bd; kwargs...))
end

"""
    solve_alloc_budget(S, ws; ldlt = false, impl = :auto) -> Int

[`ka_cpu_alloc_budget`](@ref) for one `sweep_solve!` with the plan of `ws`
on the CPU backend: two permutation launches, a forward and a backward launch
per kernel launch of the plan, and per regime-C-path front up to three dense
calls or kernels each way plus one pull launch per dense step; `@localmem` of
the control array (`_SV_CTL` indices) per launch. `ldlt = true` (T15) adds
the diagonal launch and, per regime-C-path front, the local pivot order kernel
each way. `impl = :ka` (T32) adds [`ka_dense_localmem`](@ref) per launch.
"""
function solve_alloc_budget(S, ws; ldlt::Bool = false, impl::Symbol = :auto)
    plan = ws.plan
    launches = ldlt ? 3 : 2
    per_front = ldlt ? 8 : 6
    for k in eachindex(plan.kind)
        launches += plan.kind[k] == SparseDirectSolver.SOLVE_DENSE ? per_front * (plan.last[k] - plan.first[k] + 1) + 1 : 2
    end
    dense_bytes = impl === :ka ? ka_dense_localmem(eltype(ws.Y)) : 0
    return ka_cpu_alloc_budget(launches, launches * (SparseDirectSolver._SV_CTL * sizeof(Int64) + dense_bytes))
end

# bytes allocated by one `sweep_solve!`, checked against `solve_alloc_budget` by `test_allocations.jl` (#188)
solve_allocated(x, ws, S, N, b; kwargs...) = @allocated SparseDirectSolver.sweep_solve!(x, ws, S, N, b; kwargs...)

# --- LDLᵀ/LDLᴴ reference helpers (T14; shared with the 2×2 pivot pair tests of #64) ---

# analysis + numeric storage + LDLᵀ/LDLᴴ factorization of A given through `view`
function reference_ldlt(A::SparseMatrixCSC{T}; view = 'L', opts = Options(), structure = sym_structure(T),
                        max_local = typemax(Int)) where {T}
    C = SparseDirectSolver.CSR(triangle_view(A, view))
    S = SparseDirectSolver.symbolic_analysis(C, structure, view; opts, max_local)
    N = SparseDirectSolver.allocate_numeric(S, T, CPU())
    info = SparseDirectSolver.ref_ldlt!(N, S, C.nzval; opts)
    return S, N, info, C
end

# A[p, p] − L D Lᴴ (Lᵀ for complex symmetric), and |L| |D| |L|ᴴ
function ldlt_residual(A, S, N; herm = true)
    L, D, p = SparseDirectSolver.extract_ldlt(S, N)
    Lc = herm ? L' : transpose(L)
    return A[p, p] - L * D * Lc, abs.(L) * abs.(D) * abs.(L)'
end

# ‖P A Pᵀ − L D Lᴴ‖_F / ‖A‖_F
ldlt_error(A, S, N; herm = true) = norm(first(ldlt_residual(A, S, N; herm))) / norm(A)

# the same error relative to ‖|L| |D| |L|ᴴ‖_F (backward error of the factorization with its growth)
function ldlt_backward_error(A, S, N; herm = true)
    R, G = ldlt_residual(A, S, N; herm)
    return norm(R) / norm(G)
end

ldlt_factor_tol(::Type{T}) where {T} = real(T) == Float64 ? 1.0e-10 : tol(T)

# tolerance of the CPU reference Cholesky ‖P A Pᵀ − L Lᴴ‖_F / ‖A‖_F (T08): tighter than `ldlt_factor_tol`
# (no pivoting, hence no element growth)
cholesky_factor_tol(::Type{T}) where {T} = real(T) == Float64 ? 1.0e-12 : 1.0e-5

# (npos, nneg) of the eigenvalues (test/utils.jl), requiring no zero eigenvalue
function eigen_npos_nneg(A)
    npos, nneg, nzero = eigen_inertia(A)
    @test nzero == 0
    return (npos, nneg)
end

# MadNLP-style inertia correction (T14): δw = 0, 1e-4, ×8 … on H's diagonal until inertia == (nh, nj)
# with no perturbed pivot; returns (done, iterations, S, N, δw)
function madnlp_inertia_loop(A::SparseMatrixCSC{T}, nh, nj, opts) where {T}
    C = SparseDirectSolver.CSR(tril(A))
    S = SparseDirectSolver.symbolic_analysis(C, sym_structure(T), 'L'; opts)
    N = SparseDirectSolver.allocate_numeric(S, T)
    dpos = [C.rowptr[i] - 1 + findfirst(==(i), C.colval[C.rowptr[i]:(C.rowptr[i + 1] - 1)]) for i in 1:nh]
    δw, iterations = 0.0, 0
    nz = similar(C.nzval)
    while iterations < 50
        iterations += 1
        nz .= C.nzval
        nz[dpos] .+= T(δw)
        SparseDirectSolver.ref_ldlt!(N, S, nz; opts)
        if SparseDirectSolver.inertia(N) == (nh, nj) && SparseDirectSolver.pivot_stats(N).nperturbed == 0
            return (true, iterations, S, N, δw)
        end
        δw = δw == 0 ? 1.0e-4 : 8 * δw
    end
    return (false, iterations, S, N, δw)
end

# --- device LDLᵀ/LDLᴴ (T15) ---

"""
    ldlt_setup(backend, A, INT = Int32; view = 'L', opts = Options(), structure = sym_structure(T))
        -> (S, Nr, Sd, Nd, nz)

Host analysis `S` of the `view` triangle of the symmetric/Hermitian matrix `A`
with its reference LDLᵀ/LDLᴴ factor `Nr` ([`reference_ldlt`](@ref)), the
analysis adapted to `backend` with `INT` maps, device storage `Nd` and the
values `nz` on `backend` (T15).
"""
function ldlt_setup(backend, A::SparseMatrixCSC{T}, ::Type{INT} = Int32; view = 'L', opts = Options(),
                    structure = sym_structure(T)) where {T, INT}
    st = SparseDirectSolver._structure(structure)
    schedule_opts = SparseDirectSolver._backend_schedule_options(backend, st, opts)
    S, Nr, info, C = reference_ldlt(A; view, opts = schedule_opts, structure = st,
                                    max_local = SparseDirectSolver.max_local_bytes(backend))
    info == 0 || error("ldlt_setup: the reference factorization failed")
    Sd = SparseDirectSolver.adapt(backend, S, INT)
    Nd = SparseDirectSolver.allocate_numeric(Sd, T, backend)
    return S, Nr, Sd, Nd, to_device(backend, C.nzval)
end

"""
    d_error(Nh, Nr)

`max |D_device - D_ref| / max |D_ref|` (both entries `d[k]` and the 2×2
subdiagonals `d[n + k]`) of a host copy `Nh` of a device LDLᵀ factor and the
reference factor `Nr`; compare with [`growth_tol`](@ref) (T15; `panel_tol`
only on generators without element growth).
"""
d_error(Nh, Nr) = maximum(abs, Nh.d - Nr.d) / maximum(abs, Nr.d)

"""
    ldlt_alloc_budget(S, N; nb = SparseDirectSolver.LDLT_C_NB, lu = false, impl = :auto) -> Int

[`ka_cpu_alloc_budget`](@ref) for one LDLᵀ/LDLᴴ `factorize!` of the numeric
storage `N` (its launch plan `N.plan`) on the CPU backend, counting the
launches the driver makes: one per subtree launch and per fused regime-A/B
launch group; for a group on the blocked path (`ldlt_blocked_path`) the three
assembly launches and, per chunk (`ldlt_c_chunk_end`) and batch member, one
`panel_ldlt_kernel!` and up to two GEMMs per front per block of `nb` pivot
columns, the finish kernel and one contribution-block pack per front; plus the
`max |aᵢⱼ|` and statistics reductions. `lu = true` budgets `factorize_lu!`
instead: every launch group is one fused launch, plus the two Schur assembly
launches. `@localmem` (heap-allocated only under `--code-coverage`):
the largest regime-A kernel (48 KiB) per subtree launch and per launch group,
blocked groups included as before, plus the two reductions (T15). `impl = :ka`
(T32) adds [`ka_dense_localmem`](@ref) per launch of a blocked group (its GEMMs).
"""
function ldlt_alloc_budget(S, N; nb::Integer = SparseDirectSolver.LDLT_C_NB, lu::Bool = false,
                           impl::Symbol = :auto)
    plan, sc = N.plan, S.schedule
    members = N.nbatch
    fused = length(plan.sub_first)
    blocked = lu ? 2 : 0
    nblocked = 0
    for k in eachindex(plan.group_first)
        a, b = plan.group_first[k], plan.group_last[k]
        if !lu && (plan.group_width[k] == 0 || SparseDirectSolver.ldlt_blocked_path(sc, sc.group_nodes[a]))
            blocked += 3
            nblocked += 1
            q = a
            while q <= b
                e = SparseDirectSolver.ldlt_c_chunk_end(sc, S.layout.cb_len, q, b, S.layout.work_len)
                nblocks = maximum(cld(sc.width[sc.group_nodes[r]], nb) for r in q:e)
                blocked += members * (nblocks * (1 + 2 * (e - q + 1)) + 1 + (e - q + 1))
                q = e + 1
            end
        else
            fused += 1
        end
    end
    launches = fused + blocked + 2
    localmem = (fused + nblocked + 2) * maximum(SparseDirectSolver.SUBTREE_LOCAL_SIZES) +
               SparseDirectSolver.STATS_WORKGROUP * SparseDirectSolver.FRONT_STATS_FIELDS * sizeof(Int64)
    impl === :ka && (localmem += blocked * ka_dense_localmem(eltype(N.factor)))
    return ka_cpu_alloc_budget(launches, localmem)
end

"""
    madnlp_inertia_loop_device(backend, A, nh, nj, opts, INT = Int32) -> (done, iterations, solver, δw)

The MadNLP-style inertia correction of [`madnlp_inertia_loop`](@ref) through
the handle layer on `backend` (T15): one `DirectSolver` (`"S"`/`"H"`, lower
triangle, options `opts`), one `"analysis"`; per iteration the regularized
values are written into the solver's `nzval`, then `"factorization"` /
`"refactorization"`, and `getparam(solver, "inertia")`, `"npivots"` decide.
"""
function madnlp_inertia_loop_device(backend, A::SparseMatrixCSC{T}, nh, nj, opts, ::Type{INT} = Int32) where {T, INT}
    C = SparseDirectSolver.CSR(tril(A))
    dpos = [C.rowptr[i] - 1 + findfirst(==(i), C.colval[C.rowptr[i]:(C.rowptr[i + 1] - 1)]) for i in 1:nh]
    solver = DirectSolver(api_matrix(backend, tril(A), INT), sym_structure(T), 'L')
    solver.options = opts
    execute!("analysis", solver, nothing, nothing)
    δw, iterations = 0.0, 0
    nz = similar(C.nzval)
    while iterations < 50
        iterations += 1
        nz .= C.nzval
        nz[dpos] .+= T(δw)
        copyto!(solver.A.nzval, nz)
        execute!(iterations == 1 ? "factorization" : "refactorization", solver, nothing, nothing)
        if getparam(solver, "inertia") == (nh, nj) && getparam(solver, "npivots") == 0
            return (true, iterations, solver, δw)
        end
        δw = δw == 0 ? 1.0e-4 : 8 * δw
    end
    return (false, iterations, solver, δw)
end

"""
    batch_csr(members, view, INT = Int) -> (rowptr, colval, nzval)

Host CSR arrays of the uniform batch `members` (same pattern, see
`batch_members`): the shared one-based pattern of the `view` triangle and the
values of every member one after the other (`length(nzval) = nnz · nbatch`), as
CUDSS.jl's strided uniform-batch storage (T17).
"""
function batch_csr(members::AbstractVector{<:SparseMatrixCSC{T}}, view, ::Type{INT} = Int) where {T, INT}
    Cs = [SparseDirectSolver.CSR(SparseMatrixCSC{T, INT}(triangle_view(A, view))) for A in members]
    all(C -> C.rowptr == Cs[1].rowptr && C.colval == Cs[1].colval, Cs) ||
        error("batch_csr: the members do not share a sparsity pattern")
    return Cs[1].rowptr, Cs[1].colval, reduce(vcat, (C.nzval for C in Cs))
end

"""
    batch_relres(members, X, B) -> Vector

`relres` of every member `k` of a uniform batch: `X`, `B` are host arrays of
`n × nrhs × nbatch` entries in any shape (strided vector, `n × (nrhs nbatch)`
matrix, 3-D array), member `k` owning the `k`-th block of `n · nrhs` entries.
"""
function batch_relres(members, X::AbstractArray, B::AbstractArray)
    n, nb = size(members[1], 1), length(members)
    Xr = reshape(Array(X), n, :, nb)
    Br = reshape(Array(B), n, :, nb)
    return [relres(members[k], Xr[:, :, k], Br[:, :, k]) for k in 1:nb]
end

# ---------------------------------------------------------------------------
# refinement (T16, T18)

"The six solve sub-phases in order; composed they equal `\"solve\"` (T16)."
const SOLVE_SUBPHASES = ("solve_fwd_perm", "solve_fwd", "solve_diag", "solve_bwd", "solve_bwd_perm", "solve_refinement")

"""
    ir_solver(backend, A, structure, INT = Int32; view = 'L', params = ())

A [`DirectSolver`](@ref) on `backend` after `"analysis"` and `"factorization"`
of the `view` triangle of `A`, with the parameters `params` (name/value pairs)
set first (T16, T18).
"""
function ir_solver(backend, A::SparseMatrixCSC{T}, structure, ::Type{INT} = Int32; view = 'L',
                   params = ()) where {T, INT}
    solver = DirectSolver(api_matrix(backend, triangle_view(A, view), INT), structure, view)
    for (name, value) in params
        setparam!(solver, name, value)
    end
    execute!("analysis", solver, nothing, nothing)
    execute!("factorization", solver, nothing, nothing)
    return solver
end

"""
    ir_solve(backend, solver, b; steps = nothing, tol = nothing) -> x

`"solve"` of `b` (host array, moved to `backend`) with `ir_n_steps = steps`
and `ir_tol = tol` when given; returns the solution on the host (T16, T18).
"""
function ir_solve(backend, solver, b; steps = nothing, tol = nothing)
    steps === nothing || setparam!(solver, "ir_n_steps", steps)
    tol === nothing || setparam!(solver, "ir_tol", tol)
    bd = to_device(backend, b)
    xd = similar(bd)
    execute!("solve", solver, xd, bd; asynchronous = false)
    return to_host(xd)
end

# --- LU (T19) ---

"""
    lu_setup(backend, A, INT = Int32; opts = Options()) -> (S, Nr, Sd, Nd, nz)

Host analysis `S` of the general matrix `A` (structure `"G"`, view `'F'`) with
its reference LU factor `Nr` (`ref_lu!`), the analysis adapted to `backend`
with `INT` maps, device storage `Nd` and the values `nz` on `backend` (T19).
"""
function lu_setup(backend, A::SparseMatrixCSC{T}, ::Type{INT} = Int32; opts = Options()) where {T, INT}
    C = SparseDirectSolver.CSR(A)
    schedule_opts = SparseDirectSolver._backend_schedule_options(backend, SparseDirectSolver.STRUCTURE_GENERAL, opts)
    S = SparseDirectSolver.symbolic_analysis(C, "G", 'F'; opts = schedule_opts,
                                             max_local = SparseDirectSolver.max_local_bytes(backend))
    Nr = SparseDirectSolver.allocate_numeric(S, T)
    SparseDirectSolver.ref_lu!(Nr, S, C.nzval; opts) == 0 || error("lu_setup: the reference factorization failed")
    Sd = SparseDirectSolver.adapt(backend, S, INT)
    Nd = SparseDirectSolver.allocate_numeric(Sd, T, backend)
    return S, Nr, Sd, Nd, to_device(backend, C.nzval)
end

"""
    upanel_error(Nh, Nr)

`max |Uᵀ_device - Uᵀ_ref| / max |Uᵀ_ref|` of the `Uᵀ` panels (`ufactor`) of a
host copy `Nh` of a device LU factor and the reference `Nr`; compare with
[`panel_tol`](@ref) (T19).
"""
upanel_error(Nh, Nr) = maximum(abs, Nh.ufactor - Nr.ufactor) / maximum(abs, Nr.ufactor)

"""
    lu_error(A, S, N)

`‖A[p, q] - L D U‖_F / ‖A‖_F` of the LU factor in `N` (`extract_lu`, T19).
"""
function lu_error(A, S, N)
    L, D, U, p, q = SparseDirectSolver.extract_lu(S, N)
    return norm(A[p, q] - L * Diagonal(D) * U) / norm(A)
end

# ---------------------------------------------------------------------------
# Schur complement mode (T20)

"""
    schur_reference(A, flags) -> Matrix

Dense Schur complement `A₂₂ − A₂₁ A₁₁⁻¹ A₁₂` of the rows and columns flagged in
`flags` (`2`), in their increasing order, computed on the host.
"""
function schur_reference(A::SparseMatrixCSC, flags::AbstractVector{Bool})
    s, r = findall(flags), findall(!, flags)
    M = Matrix(A)
    isempty(r) && return M[s, s]
    return M[s, s] - M[s, r] * (M[r, r] \ M[r, s])
end

"""
    schur_pattern_reference(A, flags) -> BitMatrix

Symbolic pattern of the Schur complement by dense Boolean elimination of the
unflagged vertices of the symmetric pattern of `A + Aᵀ`, diagonal included.
"""
function schur_pattern_reference(A::SparseMatrixCSC, flags::AbstractVector{Bool})
    n = size(A, 1)
    F = Matrix((A .!= 0) .| (transpose(A) .!= 0))
    for k in findall(!, flags)
        nb = [i for i in 1:n if i != k && F[i, k]]
        for i in nb, j in nb
            F[i, j] = true
        end
        F[k, :] .= false
        F[:, k] .= false
    end
    s = findall(flags)
    P = F[s, s]
    for i in eachindex(s)
        P[i, i] = true
    end
    return BitMatrix(P)
end

"""
    schur_solver(backend, A, structure, flags, INT = Int32; view, opts = nothing, params = ()) -> solver

Analyzed and factorized [`DirectSolver`](@ref) of `triangle_view(A, view)` in
Schur complement mode (`schur_mode = 1`, `user_schur_indices = flags`), with
the tuning options `opts` and the extra parameters `params` set first.
"""
function schur_solver(backend, A::SparseMatrixCSC, structure, flags, ::Type{INT} = Int32;
                      view = structure == "G" ? 'F' : 'L', opts = nothing, params = ()) where {INT}
    solver = DirectSolver(api_matrix(backend, triangle_view(A, view), INT), structure, view)
    opts === nothing || (solver.options = opts)
    setparam!(solver, "schur_mode", 1)
    setparam!(solver, "user_schur_indices", INT.(flags))
    for (name, value) in params
        setparam!(solver, name, value)
    end
    execute!("analysis", solver, nothing, nothing)
    execute!("factorization", solver, nothing, nothing)
    return solver
end

"""
    schur_solve(backend, solver, S, B; diag = true) -> (X, Bs)

Solve `op(A) X = B` (host `B`, vector or matrix) with the Schur phases as in the
CUDSS.jl docs: `"solve_fwd_schur"`, `"solve_diag"` (when `diag`), the
condensed system `op(S) Xₛ = Bₛ` on the host with the dense `op(S)`, and
`"solve_bwd_schur"`. Returns the host solution and the condensed right-hand
side `Bₛ` (the last `ns` rows written by the forward phase).
"""
function schur_solve(backend, solver, S::AbstractMatrix, B::AbstractVecOrMat; diag::Bool = true)
    n, ns = size(B, 1), size(S, 1)
    Bd = to_device(backend, B)
    Xd = to_device(backend, zero(B))
    execute!("solve_fwd_schur", solver, Xd, Bd)
    diag && execute!("solve_diag", solver, Xd, Xd)
    Xh = to_host(Xd)
    tail = (n - ns + 1):n
    Bs = B isa AbstractVector ? Xh[tail] : Xh[tail, :]
    if B isa AbstractVector
        Xh[tail] = S \ Bs
    else
        Xh[tail, :] = S \ Bs
    end
    copyto!(Xd, Xh)
    Yd = to_device(backend, zero(B))
    execute!("solve_bwd_schur", solver, Yd, Xd)
    return to_host(Yd), Bs
end

# ---------------------------------------------------------------------------
# matching (T21)

"""
    all_permutations(n) -> Vector{Vector{Int}}

Every permutation of `1:n` (brute-force reference of the matching tests; `n ≤ 8`).
"""
function all_permutations(n::Integer)
    n <= 8 || error("all_permutations: n = $n is too large for a brute-force enumeration")
    n == 0 && return [Int[]]
    out = Vector{Int}[]
    for p in all_permutations(n - 1), k in 1:n
        push!(out, insert!(copy(p), k, n))
    end
    return out
end

# ---------------------------------------------------------------------------
# fused pipeline (T33)

"""
    fused_cycle_alloc_budget(backend) -> Int

Host bytes one `refactorize!` plus one `solve!` of a [`FusedSolver`](@ref) may
allocate on a GPU `backend` after the first factorization and solve (PLAN §2.4,
§3.9: no allocation that grows with the problem). What remains is the launch
allowance of the GPU packages: on CUDA (RTX 4080, T33) about 256 B per
KernelAbstractions launch and 240 B per `fill!`/`copyto!` of a view, plus the
host read of `info`, measured at 36–42 KB per cycle for n = 400 to 5832
(Float32 and Float64, `"SPD"` and `"S"`), independent of n; the stock
`DirectSolver` allocates 130–190 KB for the same cycle. oneAPI.jl (2.10,
Aurora, Max 1550, LTS stack) allocates 352 B per launch and per `fill!` of a
view only for a kernel with at most 30 arguments: from 31 arguments on (32
with the KernelAbstractions context) its launch converts the argument tuple
through Base's `map` for long tuples, which is not inferred, and the launch
allocates about 1 KB per argument (30 array arguments 2.8 KB, 31 16 KB, 56
43 KB; #205). The one
launch of the fused factorization kernel per cycle (56 arguments since the
diagonal pivoting of #167) is 42 KB of a cycle measured at 79–82 KB for the
same matrices, and at 101.6 KB for the cycle with the most solves
(`ir_n_steps = 2`, three solves), with or without
`ONEAPI_SYNC_EACH_SUBMISSION`, hence 112 KiB there. oneAPI.jl 2.11 converts the
launch arguments with `ntuple(i -> kernel_convert(args[i], refs), Val(N))`
(`convert_arguments`, `src/compiler/execution.jl`); the closure is not inlined
for the 56-argument kernel, so every `args[i]` indexes the heterogeneous tuple
dynamically and allocates. Measured on an Intel Max 1100 (runner `headroom`,
Julia 1.13, GPUCompiler 2.26.0 under both versions; Float32/Float64):
82.8/83.2 KB (2.10) against 123.8/122.1 KB (2.11) for the `matching_alg`
cycle of `grid_kkt_matrix` 30×30, and 114.6–114.8/106.7 KB against
206.0/197.9 KB for the `ir_n_steps = 2` cycle, of which 94 KB in 823
allocations at that `ntuple` (31 KB at the `map` it replaced); Aurora (Max
1550) measured 188.8 KB for the same cycle. Hence 224 KiB on oneAPI.
"""
fused_cycle_alloc_budget(backend) = 64 * 1024
ONEAPI_LOADED && (fused_cycle_alloc_budget(::oneAPIBackend) = 224 * 1024)
