# Handle-style public API (PLAN §1.2–§1.4, §3.1, §3.2): `DirectSolver`, the
# phase strings of `execute!` (≅ `cudss(phase, solver, x, b)`), the named
# phase wrappers, `update!` (≅ `cudss_update`) and `setparam!`/`getparam`/
# `getparam!` on a solver (≅ `cudss_set`/`cudss_get`).
#
# A solver moves through the stages none → reordered → analyzed → factorized.
# "reordering" computes the fill-reducing ordering on the host;
# "symbolic_factorization" builds supernodes, schedule, layout and maps, moves
# the maps to the device and allocates the numeric storage and a solve
# workspace (the only allocations; growing the number of right-hand sides
# reallocates the workspace once); "factorization"/"refactorization" and the
# solve phases then run without allocation (PLAN §3.9).

"""
    AbstractDirectSolver{T, INT} <: LinearAlgebra.Factorization{T}

Supertype of the solvers of SparseDirectSolver.jl (≅ `AbstractCudssSolver`).
"""
abstract type AbstractDirectSolver{T, INT} <: LinearAlgebra.Factorization{T} end

# stages of a solver, in phase order
const STAGE_NONE = 0
const STAGE_REORDERED = 1
const STAGE_ANALYZED = 2
const STAGE_FACTORIZED = 3

# device array types of a backend (concrete field types of `DirectSolver`)
_symbolic_type(backend, ::Type{INT}) where {INT} =
    Symbolic{INT, typeof(KernelAbstractions.allocate(backend, INT, 0))}
_numeric_type(backend, ::Type{T}) where {T} =
    Numeric{T, typeof(KernelAbstractions.allocate(backend, T, 0)), typeof(KernelAbstractions.allocate(backend, Int64, 0)),
            typeof(KernelAbstractions.allocate(backend, Int32, 0)), typeof(KernelAbstractions.allocate(backend, Int8, 0))}
_workspace_type(backend, ::Type{T}) where {T} = SolveWorkspace{T, typeof(KernelAbstractions.allocate(backend, T, 0, 0))}
_matching_type(backend, ::Type{T}, ::Type{INT}) where {T, INT} =
    MatchingState{typeof(KernelAbstractions.allocate(backend, INT, 0)),
                  typeof(KernelAbstractions.allocate(backend, real(T), 0)),
                  typeof(KernelAbstractions.allocate(backend, T, 0))}
_refinement_type(backend, ::Type{T}, ::Type{INT}) where {T, INT} =
    RefinementWorkspace{T, real(T), typeof(KernelAbstractions.allocate(backend, INT, 0)),
                        typeof(KernelAbstractions.allocate(backend, T, 0, 0)),
                        typeof(KernelAbstractions.allocate(backend, real(T), 0))}

"""
    SchurState

Host state of the Schur complement mode of a [`DirectSolver`](@ref) (PLAN §3.6),
set by `"reordering"` when `schur_mode = 1`: `flags` (the Schur rows and
columns of `user_schur_indices`), `indices` (them, increasing: row `k` of `S`
is row `indices[k]` of A), `rowptr`/`colval` (the symbolic pattern of `S`,
[`schur_pattern`](@ref): 1-based CSR, both triangles, diagonal included) and
`dest`, `dest_view` (the destination registered with
`setparam!(solver, "schur_matrix", …)`, or `nothing`).
"""
mutable struct SchurState
    flags::BitVector
    indices::Vector{Int}
    rowptr::Vector{Int}
    colval::Vector{Int}
    dest::Any
    dest_view::MatrixView
end

"""
    MatchingState{VI, VR, VT}

Device state of the matching and scaling of a [`DirectSolver`](@ref)
(`matching_alg ≠ "default"`), built by `"symbolic_factorization"` from the host
[`Matching`](@ref): `io` (the [`SolveScaling`](@ref) of the solve phases),
`weights` (`rᵢ cⱼ` of every stored entry, [`entry_scaling`](@ref)) and `values`
(the scaled values of every batch member, the input of the numeric phase,
[`scale_values!`](@ref)).
"""
struct MatchingState{VI <: AbstractVector, VR <: AbstractVector, VT <: AbstractVector}
    io::SolveScaling{VI, VR}
    weights::VR
    values::VT
end

@kernel function _scale_values_kernel!(out, w, nzval, nnz)
    q = @index(Global, Linear)
    @inbounds out[q] = w[(q - 1) % nnz + 1] * nzval[q]
end

"""
    scale_values!(out, weights, nzval) -> out

`out[k + (m - 1) nnz] = weights[k] nzval[k + (m - 1) nnz]` for the `nnz =
length(weights)` stored entries of every batch member `m` (one launch,
asynchronous): the values `rᵢ aᵢⱼ cⱼ` the numeric phase factors with matching.
"""
function scale_values!(out::AbstractVector, weights::AbstractVector, nzval::AbstractVector)
    length(out) == length(nzval) ||
        throw(DimensionMismatch("scale_values!: $(length(out)) outputs for $(length(nzval)) values"))
    isempty(out) && return out
    kernel! = _scale_values_kernel!(KernelAbstractions.get_backend(out), PERMUTE_WORKGROUP)
    kernel!(out, weights, nzval, length(weights); ndrange = length(out))
    return out
end

"""
    DirectSolver{T, INT, M, B, SY, NU, WS, RF, MS} <: AbstractDirectSolver{T, INT}

Sparse direct solver handle (≅ `CudssSolver`), PLAN §3.1–§3.2.

    DirectSolver(A::CSR, structure::String, view::Char; index = A.index)
    DirectSolver(rowptr, colval, nzval, structure::String, view::Char; index = 'O')
    DirectSolver(A::SparseMatrixCSC, structure::String, view::Char; index = 'O')
    DirectSolver(A::CuSparseMatrixCSR, structure, view; index = 'O')   # CUDA extension
    DirectSolver(A::CuSparseMatrixCSC, structure, view; index = 'O')   # CUDA extension

`structure` is `"G"`, `"S"`, `"H"`, `"SPD"` or `"HPD"` and `view` is `'L'`,
`'U'` or `'F'` (the triangle of the matrix that is read; `'F'` reads the lower
triangle of a symmetric or Hermitian structure, and for `"G"` the view is ignored
and every stored entry is read, as in cuDSS), as in CUDSS.jl;
`index` (`'O'`/`'Z'`) is the base of the row pointers and column indices. The
CSR arrays are wrapped without copies and live on a KernelAbstractions backend
(the solver's `backend`), except for a `SparseMatrixCSC`, which is converted to
host CSR arrays once. A CSC matrix (`CuSparseMatrixCSC`, or a [`CSR`](@ref) with
`transposed = true`, e.g. from [`csr_of_transpose`](@ref)) is read as the CSR
of its transpose with the view flipped (`'L'` ↔ `'U'`); for complex Hermitian
matrices that transpose is the conjugate, and the solve phases conjugate the
right-hand side and the solution (as for `solve_mode`, see
[`solve_conjugated`](@ref)).

Implemented at this point: structures `"SPD"` (real `T`), `"HPD"`, `"S"`
(LDLᵀ; complex symmetric for complex `T`), `"H"` (LDLᴴ) and `"G"` (LU on the
symmetric pattern of `A + Aᵀ` with row pivoting inside the fully-summed block
of each front, `P_r P A Pᵀ = L D U`; any view, ignored), single matrices
and uniform batches (see below), the phases `"reordering"`, `"symbolic_factorization"`,
`"analysis"`, `"factorization"`, `"refactorization"`, `"solve"`,
`"solve_fwd_perm"`, `"solve_fwd"`, `"solve_diag"`, `"solve_bwd"`,
`"solve_bwd_perm"` and `"solve_refinement"` ([`execute!`](@ref)), and the
Schur complement mode with `"solve_fwd_schur"` and `"solve_bwd_schur"` (below).

Uniform batch (PLAN §1.6, §3.5, ≅ CUDSS.jl's uniform batch): `nbatch`
matrices with the pattern of `rowptr`/`colval` and values `nzval`, either a
vector of `nbatch · nnz` entries (member after member) or an `nnz × nbatch`
matrix; `nbatch` is deduced from the values (`length(nzval) ÷ length(colval)`),
and `"ubatch_size"` must be `0` (deduced) or equal to it. One analysis serves
every member; each member has its own factor, `"info"`, `"inertia"`,
`"npivots"` and `"pivot_stats"` (vectors over the members). Right-hand sides
and solutions hold `nrhs` columns per member, member after member: a strided
vector of `n · nrhs · nbatch` entries, an `n × (nrhs · nbatch)` matrix, an
`n × nrhs × nbatch` array or a [`MatrixDescriptor`](@ref) with `nbatch`.
`"ubatch_index"` (0-based member, `-1` = all) and `"ubatch_mask"` (one 0/1
flag per member) restrict the factorization and solve phases to a subset of
the members: the other members' factors and solutions are left untouched.
`"pivot_sign"` and the other options apply to every member; the 2×2 pivot
pairs of `"S"`/`"H"` (`"pivot_pairs"`) come from the first member's values.

Fields: `A` (the current [`CSR`](@ref), re-pointed by [`update!`](@ref)),
`structure`, `view` (as given), `options` ([`Options`](@ref), set through
[`setparam!`](@ref)), `backend`, `nbatch`, `fresh_factorization` (`true` until
the first `"factorization"` after an analysis; the `LinearAlgebra` layer then
switches `cholesky!` to `"refactorization"`), `info` (the `"info"` data
parameter), the analysis (`ordering`, host `host_symbolic`, device `symbolic`),
the numeric storage `numeric`, the solve `workspace`, the refinement storage
`refinement` (allocated by the first solve that refines) and `ir_steps` (the
`"ir_n_steps"` data parameter: refinement steps of the last solve, `-1` before
one) and `schur` (the [`SchurState`](@ref) of an analysis with `schur_mode = 1`,
else `nothing`), `host_matching` (the host [`Matching`](@ref) of
`matching_alg ≠ "default"`, else `nothing`), `analysis_colval` (the column
indices the analysis runs on: those of `(Dr A Dc)[:, q]` for `"G"` with
matching, else `host_colval`) and `matching` (the device
[`MatchingState`](@ref), or `nothing`).

Matching and scaling (PLAN §1.3, M9, `"matching_alg"` = `"algo1"`–`"algo6"`
before the analysis; [`compute_matching`](@ref), from the first batch member's
values): `"G"` factors `M = (Dr A Dc)[:, q]`, whose diagonal holds the matched
entries (job 5: `|mᵢᵢ| = 1 ≥ |mᵢⱼ|`), and the symmetric structures factor
`D A D` (same inertia as `A`; for `"S"`/`"H"` with `"algo5"`/`"algo6"` the 2×2
pivot pairs come from the cycles of the matching, [`matching_pairs`](@ref); jobs
1–4 have no scaling and keep the pairs of `"pivot_pairs"` without matching). The solve phases apply the
permutation and the scalings (`"solve_fwd_perm"`: `Dr`, `"solve_bwd_perm"`:
`Dc Q`, as in cuDSS) and refinement measures the residual of `A` itself;
`"diag"` and the pivot statistics are those of the scaled matrix. Not with the
Schur complement mode.

Schur complement mode (PLAN §3.6, ≅ CUDSS.jl's Schur complement): with
`"schur_mode" = 1` and `"user_schur_indices"` (`n` flags 0/1) set before the
analysis, the flagged rows and columns are ordered last and the factorization
stops before them: `getparam(solver, "schur_shape")` and
`getparam(solver, "schur_matrix")` export `S = A₂₂ − A₂₁ A₁₁⁻¹ A₁₂` (`2` = the
flagged block), and the solve phases are `"solve_fwd_schur"`, `"solve_diag"`
and `"solve_bwd_schur"` (see [`execute!`](@ref)). Single matrices only.
"""
mutable struct DirectSolver{T, INT, M <: CSR{T, INT}, B <: KernelAbstractions.Backend, SY, NU, WS, RF, MS} <:
               AbstractDirectSolver{T, INT}
    A::M
    structure::Structure
    view::MatrixView
    options::Options
    backend::B
    nbatch::Int
    fresh_factorization::Bool
    info::Vector{Int}
    stage::Int
    host_rowptr::Vector{INT}
    host_colval::Vector{INT}
    ordering::Union{Nothing, Ordering}
    host_symbolic::Union{Nothing, Symbolic{Int, Vector{Int}}}
    symbolic::Union{Nothing, SY}
    numeric::Union{Nothing, NU}
    workspace::Union{Nothing, WS}
    refinement::Union{Nothing, RF}
    ir_steps::Int
    schur::Union{Nothing, SchurState}
    host_matching::Union{Nothing, Matching}
    analysis_colval::Vector{INT}
    host_pattern::Union{Nothing, SymmetricPattern}
    matching::Union{Nothing, MS}
    fsolve::Any              # the partitioned-inverse fused solve of solve_alg = "algo1" (T36), or nothing
    # explicit parameters only: the default outer constructor would leave SY, NU, WS, RF, MS unbound
    # (they occur only in `Union{Nothing, …}` fields; Aqua on Julia 1.10)
    function DirectSolver{T, INT, M, B, SY, NU, WS, RF, MS}(A, structure, view, options, backend, nbatch,
                                                            fresh_factorization, info, stage, host_rowptr,
                                                            host_colval, ordering, host_symbolic, symbolic,
                                                            numeric, workspace, refinement, ir_steps, schur,
                                                            host_matching, analysis_colval, host_pattern,
                                                            matching, fsolve = nothing) where {T, INT, M, B, SY, NU,
                                                                                               WS, RF, MS}
        return new{T, INT, M, B, SY, NU, WS, RF, MS}(A, structure, view, options, backend, nbatch,
                                                     fresh_factorization, info, stage, host_rowptr, host_colval,
                                                     ordering, host_symbolic, symbolic, numeric, workspace,
                                                     refinement, ir_steps, schur, host_matching, analysis_colval,
                                                     host_pattern, matching, fsolve)
    end
end

const SOLVER_ELTYPES = Union{Float32, Float64, ComplexF32, ComplexF64}

function DirectSolver(A::CSR{T, INT}, structure, view; index = A.index) where {T, INT}
    T <: SOLVER_ELTYPES ||
        throw(NotSupportedError("element type $T is not supported; use Float32, Float64, ComplexF32 or ComplexF64"))
    INT <: Union{Int32, Int64} || throw(NotSupportedError("index type $INT is not supported; use Int32 or Int64"))
    s = _structure(structure)
    v = _matrix_view(view)
    base = _index_base(index)
    A.nrows == A.ncols || throw(InvalidValueError("the matrix must be square, got $(A.nrows) × $(A.ncols)"))
    if base != A.index
        A = CSR(A.rowptr, A.colval, A.nzval, A.nrows, A.ncols; index = base, transposed = A.transposed)
    end
    nb = nbatch(A)
    backend = KernelAbstractions.get_backend(A)
    SY, NU, WS = _symbolic_type(backend, INT), _numeric_type(backend, T), _workspace_type(backend, T)
    RF = _refinement_type(backend, T, INT)
    MS = _matching_type(backend, T, INT)
    return DirectSolver{T, INT, typeof(A), typeof(backend), SY, NU, WS, RF, MS}(
        A, s, v, Options(), backend, nb, true, zeros(Int, nb), STAGE_NONE, INT[], INT[], nothing, nothing, nothing,
        nothing, nothing, nothing, -1, nothing, nothing, INT[], nothing, nothing)
end

function DirectSolver(rowptr::AbstractVector{<:Integer}, colval::AbstractVector{<:Integer}, nzval::AbstractVecOrMat,
                      structure, view; index = INDEX_ONE)
    return DirectSolver(CSR(rowptr, colval, nzval; index), structure, view)
end

DirectSolver(A::SparseMatrixCSC, structure, view; index = INDEX_ONE) =
    DirectSolver(CSR(A; index), structure, view)

Base.size(solver::DirectSolver) = (solver.A.nrows, solver.A.nrows)
Base.size(solver::DirectSolver, d::Integer) =
    d < 1 ? throw(BoundsError(size(solver), d)) : d <= 2 ? solver.A.nrows : 1

const _STAGE_NAMES = ("created", "reordered", "analyzed", "factorized")

function Base.show(io::IO, solver::DirectSolver{T, INT}) where {T, INT}
    print(io, "DirectSolver{", T, ", ", INT, "}(n = ", size(solver, 1), ", nnz = ", nnz(solver.A), ", structure = \"",
          convert(String, solver.structure), "\", view = '", convert(Char, solver.view), "', backend = ",
          nameof(typeof(solver.backend)), ", ", _STAGE_NAMES[solver.stage + 1])
    solver.nbatch > 1 && print(io, ", nbatch = ", solver.nbatch)
    if solver.host_symbolic !== nothing
        print(io, ", ", nsupernodes(solver.host_symbolic), " supernodes, nnz(L) = ",
              solver.host_symbolic.partition.nnz_L)
    end
    solver.stage == STAGE_FACTORIZED && print(io, ", info = ", _info_value(solver))
    print(io, ")")
    return nothing
end

# the view of the stored CSR arrays (a transposed CSR stores the other triangle)
function _stored_view(solver::DirectSolver)
    solver.A.transposed || return solver.view
    solver.view == VIEW_LOWER && return VIEW_UPPER
    solver.view == VIEW_UPPER && return VIEW_LOWER
    return solver.view
end

# ---------------------------------------------------------------------------
# update!

"""
    update!(solver::DirectSolver, A)
    update!(solver::DirectSolver, rowptr, colval, nzval)

Point `solver` at new matrix data without copying (≅ `cudss_update`): a
[`CSR`](@ref) of the same type, a `SparseMatrixCSC` (converted on the host), a
`CuSparseMatrixCSR`/`CuSparseMatrixCSC` (CUDA extension), or raw CSR arrays
(with the index base and orientation of the solver's matrix). The sparsity
pattern must be the one of the analysis (only the sizes are checked, as in
cuDSS); new values are used by the next `"factorization"` or
`"refactorization"`. Raises [`InvalidValueError`](@ref) for a different size,
number of stored entries, index base, orientation or array type.

`update!` is not exported (CUDA.jl ≥ 6.5 exports an `update!` of its own, issue
#144): call it as `SparseDirectSolver.update!(solver, A)`, or bring it into scope
with `using SparseDirectSolver: update!`.
"""
function update!(solver::DirectSolver{T, INT, M}, A::CSR) where {T, INT, M}
    old = solver.A
    (A.nrows == old.nrows && A.ncols == old.ncols && nnz(A) == nnz(old)) ||
        throw(InvalidValueError("update!: the new matrix is $(A.nrows) × $(A.ncols) with $(nnz(A)) stored entries, " *
                                "the solver has $(old.nrows) × $(old.ncols) with $(nnz(old))"))
    (A.index == old.index && A.transposed == old.transposed) ||
        throw(InvalidValueError("update!: the index base and orientation must match the solver's matrix"))
    nbatch(A) == solver.nbatch ||
        throw(InvalidValueError("update!: $(nbatch(A)) batch members, the solver has $(solver.nbatch)"))
    A isa M || throw(InvalidValueError("update!: the solver holds a $M, got a $(typeof(A))"))
    solver.A = A
    return solver
end

function update!(solver::DirectSolver, rowptr::AbstractVector{<:Integer}, colval::AbstractVector{<:Integer},
                 nzval::AbstractVecOrMat)
    n = solver.A.nrows
    return update!(solver, CSR(rowptr, colval, nzval, n, n; index = solver.A.index,
                               transposed = solver.A.transposed))
end

update!(solver::DirectSolver, A::SparseMatrixCSC) = update!(solver, CSR(A; index = solver.A.index))

# ---------------------------------------------------------------------------
# execute!

_phase_error(phase, msg) = FactorizationError(0, "phase \"$phase\": $msg")

function _parse_phase(phase::AbstractString)
    for (spelling, p) in enum_spellings(Phase)
        spelling == phase && return p
    end
    expected = join((repr(first(p)) for p in enum_spellings(Phase)), ", ")
    throw(ArgumentError("unknown phase \"$phase\"; expected one of $expected"))
end

"""
    execute!(phase::String, solver::DirectSolver, X, B; asynchronous = true) -> nothing

Execute `phase` on `solver` (≅ `cudss(phase, solver, x, b)`), PLAN §1.2:

* `"reordering"`: fill-reducing ordering on the host (`reordering_alg`, `user_perm`, …);
* `"symbolic_factorization"`: supernodes, schedule, layout and device maps;
  allocates the numeric storage and the solve workspace (needs `"reordering"`);
* `"analysis"`: both;
* `"factorization"`: numeric factorization with the current values of the
  matrix (needs the analysis); sets `"info"` (`0` or, for `"SPD"`/`"HPD"`, the
  original column of the first non-positive pivot; LDLᵀ/LDLᴴ and LU perturb tiny
  pivots instead and report `0`, see `"npivots"`, except for an exactly zero
  pivot with `pivot_epsilon = 0`, whose original column they report) and clears
  `fresh_factorization`;
* `"refactorization"`: the same with the analysis and storage reused, `"info"`
  reset first (needs a previous `"factorization"`);
* `"solve"`: `X = op(A)⁻¹ B` (`solve_mode` 0: `A`, 1: `Aᵀ`, 2: `Aᴴ`), followed by
  `ir_n_steps` steps of iterative refinement (`solve_alg = "algo1"`: the
  partitioned-inverse fused solve instead of the level sweeps, see below); the sub-phases `"solve_fwd_perm"`
  (permute `B` into the workspace), `"solve_fwd"` (forward sweep),
  `"solve_diag"` (`D⁻¹` of LDLᵀ/LDLᴴ, the identity for Cholesky), `"solve_bwd"`
  (backward sweep), `"solve_bwd_perm"` (inverse permutation into `X`) and
  `"solve_refinement"` (refine `X` in place, [`refine!`](@ref)) do the same in
  six calls with the same `X`, `B` (bitwise equal to `"solve"`).

`X` and `B` are only read by the solve phases (pass anything, e.g. `nothing`,
to the others): vectors, `n × nrhs` matrices, strided vectors or
[`MatrixDescriptor`](@ref)s (row-major when `transposed`) on the solver's
backend; `X === B` is allowed in every phase but `"solve_refinement"` (it needs
the original `B`; `"solve"` keeps a copy of `B` when they alias). A failed
factorization does not throw (as in cuDSS): check `getparam(solver, "info")`;
solving with it gives garbage.

Refinement (PLAN §2.5): each step computes the residual `R = B - op(A) X` with
the solver's current matrix values (KA SpMV over the full pattern), and, when
`ir_tol > 0`, stops once `‖Rₖ‖₂ ≤ ir_tol ‖Bₖ‖₂` for every right-hand side `k`
(this costs one host synchronization per step; `ir_tol = 0`, the default, never
stops early and never synchronizes), then adds the correction `op(A)⁻¹ R`. The
steps performed are the data parameter `"ir_n_steps"` ([`getparam`](@ref)).
With `ir_mode = "fgmres"` (needs `using Krylov`, else [`NotSupportedError`](@ref))
the refinement is FGMRES on the correction system, right-preconditioned by the
factorization ([`fgmres_refine!`](@ref)): at most `ir_n_steps` iterations (one
SpMV and one solve each, as a plain step), stopping once every relative
residual is below `ir_tol` (`ir_tol = 0`: all `ir_n_steps` iterations);
`"ir_n_steps"` then reports the FGMRES iterations.

The flag `"user_host_interrupt"` (a `Threads.Atomic{Bool}`, [`setparam!`](@ref))
is polled at the start of the analysis phases, between the launch groups of the
factorization and between refinement steps: when set, the phase raises
[`InterruptedError`](@ref). An interrupted factorization leaves the solver
analyzed (the next phase must be `"factorization"`); an interrupted refinement
leaves the last completed iterate in `X` and reports the steps completed in
`"ir_n_steps"`.

Schur complement mode (`schur_mode = 1` at the analysis, PLAN §3.6, as in the
CUDSS.jl docs): `"factorization"`/`"refactorization"` factor `A₁₁` (the rows and
columns outside `"user_schur_indices"`) and assemble the Schur complement `S`
([`getparam`](@ref) `"schur_matrix"`). The solve phases then read `B` and write
`X` (`X === B` allowed), with intermediate vectors in factor order, where the
last `ns` entries are the Schur block in increasing original order:

* `"solve_fwd_schur"` (permutation and forward sweep): the last `ns` entries of
  `X` are the condensed right-hand side `bₛ = b₂ − A₂₁ A₁₁⁻¹ b₁`;
* `"solve_diag"`: `D⁻¹` of LDLᵀ/LDLᴴ on the factored part (the identity on the
  Schur block, and for Cholesky and LU, whose diagonal is applied by
  `"solve_bwd_schur"` as in cuDSS);
* `"solve_bwd_schur"` (backward sweep and inverse permutation): with the
  solution `x₂` of `S x₂ = bₛ` in the last `ns` entries of `B`, `X` is the
  solution of `A x = b`.

`solve_mode` 1/2 solve with `Aᵀ`/`Aᴴ` (condensed system `Sᵀ`/`Sᴴ`); the other solve
phases raise [`NotSupportedError`](@ref) in Schur mode, and the Schur phases
without it [`FactorizationError`](@ref). Unknown phase strings raise
`ArgumentError`. Executing a phase before the phases it depends on raises
[`FactorizationError`](@ref).
`solve_alg = "algo1"` (T36; set before the analysis, PLAN §1.3, §2.5): the analysis
builds the inverse storage of the diagonal blocks `L₁₁` of the fronts of width
≤ 256 and the dependency-counter solve segment of the fused pipeline
(`src/fused.jl`; slot 14 of `"memory_estimates"`), every factorization ends
with one launch computing the inverses of the new factor, and the solve phases
run the fused solve (one dependency-counter kernel per direction, the fronts
wider than 256 on the vendor dense sweeps; `deterministic_mode = 1`, read at
every solve, selects the pull forward sweep): `"solve"` and the sub-phases
`"solve_fwd_perm"` … `"solve_bwd_perm"` (the parts of the fused solve, bitwise
equal to `"solve"` under `deterministic_mode = 1`), with refinement (plain or
FGMRES) and matching as for the level sweeps. Scope: real `T`, `"SPD"`/`"HPD"`
and `"S"`/`"H"` with `pivot_type = 'N'`, a single matrix, no Schur mode, a
backend with inter-workgroup forward progress (CUDA, AMDGPU, oneAPI; not the
KernelAbstractions CPU backend or Metal) at the analysis; `pivot_type = 'N'` at
the factorization; one right-hand side and `solve_mode = 0` at the solve.
Everything else raises [`NotSupportedError`](@ref), never a fallback to the
level sweeps, as does an `"algo1"` solve after an analysis or a factorization
run with `solve_alg = "default"`.

With `asynchronous = false` the backend is synchronized before returning
(`KernelAbstractions.synchronize`). Phase summaries are logged (see
[`SparseDirectSolver.set_log_level!`](@ref)).
"""
function execute!(phase::AbstractString, solver::DirectSolver, X, B; asynchronous::Bool = true)
    p = _parse_phase(phase)
    if p == PHASE_REORDERING
        _reorder!(solver)
    elseif p == PHASE_SYMBOLIC_FACTORIZATION
        _symbolic!(solver)
    elseif p == PHASE_ANALYSIS
        _reorder!(solver)
        _symbolic!(solver)
    elseif p == PHASE_FACTORIZATION || p == PHASE_REFACTORIZATION
        _factorize!(solver, p)
    else
        _solve!(solver, p, X, B)
    end
    asynchronous || KernelAbstractions.synchronize(solver.backend)
    return nothing
end

# options that no phase implements yet: refuse them instead of silently ignoring them
function _check_analysis_supported(solver::DirectSolver{T}) where {T}
    s = solver.structure
    T <: Complex && s == STRUCTURE_SPD &&
        throw(InvalidValueError("a complex positive definite matrix needs structure \"HPD\""))
    opts = solver.options
    opts.ubatch_size == 0 || opts.ubatch_size == solver.nbatch ||
        throw(InvalidValueError("ubatch_size = $(opts.ubatch_size), but the matrix values hold $(solver.nbatch) " *
                                "batch member(s) (length(nzval) ÷ nnz)"))
    opts.matching_alg == MATCHING_NONE || opts.schur_mode == 0 ||
        throw(NotSupportedError("matching_alg = \"$(convert(String, opts.matching_alg))\" is not supported with " *
                                "schur_mode = 1"))
    opts.schur_mode == 0 || solver.nbatch == 1 ||
        throw(NotSupportedError("schur_mode = 1 is not supported for uniform batches"))
    opts.user_nd_partition_tree === nothing ||
        throw(NotSupportedError("user_nd_partition_tree is not implemented yet (T30)"))
    opts.schedule == SCHEDULE_SYNCFREE && throw(NotSupportedError("schedule = \"syncfree\" is not implemented yet"))
    opts.factor_precision === nothing || opts.factor_precision === real(T) ||
        throw(NotSupportedError("factor_precision = $(opts.factor_precision) for $T input is not implemented yet"))
    opts.solve_alg == SOLVE_PARTITIONED_INVERSE && _check_algo1_analysis(solver)
    return nothing
end

# solve_alg = "algo1" (T36): the scope of the partitioned-inverse fused solve, checked at the analysis (never a
# silent fallback to the level sweeps)
_algo1_unsupported(what) =
    throw(NotSupportedError("solve_alg = \"algo1\": $what is not supported; use solve_alg = \"default\""))

function _check_algo1_analysis(solver::DirectSolver{T}) where {T}
    be = solver.backend
    be isa KernelAbstractions.CPU &&
        _algo1_unsupported("the KernelAbstractions CPU backend (the dependency-counter kernels spin on resident " *
                           "workgroups, which the CPU backend runs one after another)")
    forward_progress(be) ||
        _algo1_unsupported("the backend $(nameof(typeof(be))) (no inter-workgroup forward progress, PLAN §2.7)")
    T <: Real || _algo1_unsupported("complex element type $T (the fused kernels have no conjugation)")
    solver.structure == STRUCTURE_GENERAL && _algo1_unsupported("structure \"G\" (LU)")
    _check_algo1_pivoting(solver)
    solver.nbatch == 1 || _algo1_unsupported("a uniform batch ($(solver.nbatch) members)")
    solver.options.schur_mode == 0 || _algo1_unsupported("schur_mode = 1")
    return nothing
end

# LDLᵀ: the fused solve has no local pivot order and no 2×2 pivots, so only pivot_type = 'N'
function _check_algo1_pivoting(solver::DirectSolver)
    p = solver.options.pivot_type
    _is_ldlt_structure(solver.structure) && p != PIVOT_NONE &&
        _algo1_unsupported("structure \"$(convert(String, solver.structure))\" with pivot_type = " *
                           "'$(convert(Char, p))' (the fused solve applies no local pivot order; set pivot_type = 'N')")
    return nothing
end

_check_algo1_factorization(solver::DirectSolver, name) = _check_algo1_pivoting(solver)

# the fused solve of a solve phase with solve_alg = "algo1", after the checks of the phase
function _algo1_solve_state(solver::DirectSolver, p::Phase, nu::Int)
    fs = solver.fsolve
    name = convert(String, p)
    # solve_alg is read at the analysis (the inverse storage and the solve segment) and by the factorization (the
    # inverses): set later, it is refused here, never run on the level sweeps
    fs === nothing &&
        _algo1_unsupported("phase \"$name\" after an \"analysis\" with solve_alg = \"default\" (set it before " *
                           "the analysis)")
    _fused_current(fs) ||
        _algo1_unsupported("phase \"$name\" after a factorization with solve_alg = \"default\" (the L₁₁ " *
                           "inverses are those of an earlier factor; refactorize with \"algo1\")")
    nu == 1 || _algo1_unsupported("$nu right-hand sides (the fused solve takes one)")
    o = solver.options.solve_mode
    o == 0 || _algo1_unsupported("solve_mode = $o (transposed solve)")
    return fs
end

# the backend when the symbolic maps may be built on it (device.jl), else nothing
_device_backend(solver::DirectSolver) =
    solver.backend isa KernelAbstractions.CPU ? nothing : solver.backend

# Pairs for static 2×2 pivots without a weighted matching. A row is weak when its diagonal is absent or
# at most `tau` times its largest off-diagonal entry. The edges with a weak endpoint are taken in the
# order of decreasing weight |a_ij| / sqrt(max_i max_j), and an edge becomes a pair when both of its
# endpoints are still free. `rp`, `cv` are 1-based CSR arrays (any triangle or the full matrix).
const GREEDY_PAIRS = Ref(false)
const GREEDY_PAIR_TAU = Ref(1.0e-6)
const GREEDY_PAIR_THETA = Ref(0.1)

function greedy_pairs(rp::AbstractVector{<:Integer}, cv::AbstractVector{<:Integer}, vals::AbstractVector, n::Integer;
                      tau::Real = GREEDY_PAIR_TAU[], theta::Real = GREEDY_PAIR_THETA[])
    d = zeros(Float64, n)
    rmax = zeros(Float64, n)
    for i in 1:n, q in rp[i]:(rp[i + 1] - 1)
        j = Int(cv[q])
        a = Float64(abs(vals[q]))
        if i == j
            d[i] += a
        else
            a > rmax[i] && (rmax[i] = a)
            a > rmax[j] && (rmax[j] = a)
        end
    end
    weak = [d[i] <= tau * rmax[i] for i in 1:n]
    # adjacency of the weak rows to the other rows (both orientations of every stored entry), heaviest first
    cnt = zeros(Int, n + 1)
    for i in 1:n, q in rp[i]:(rp[i + 1] - 1)
        j = Int(cv[q])
        i == j && continue
        iszero(vals[q]) && continue
        weak[i] && !weak[j] && (cnt[i + 1] += 1)
        weak[j] && !weak[i] && (cnt[j + 1] += 1)
    end
    ptr = cumsum(cnt) .+ 1
    adj = Vector{Int}(undef, ptr[end] - 1)
    wgt = Vector{Float64}(undef, ptr[end] - 1)
    pos = copy(ptr)
    for i in 1:n, q in rp[i]:(rp[i + 1] - 1)
        j = Int(cv[q])
        i == j && continue
        a = Float64(abs(vals[q]))
        iszero(a) && continue
        if weak[i] && !weak[j]
            adj[pos[i]] = j; wgt[pos[i]] = a; pos[i] += 1
        end
        if weak[j] && !weak[i]
            adj[pos[j]] = i; wgt[pos[j]] = a; pos[j] += 1
        end
    end
    for i in 1:n
        r = ptr[i]:(ptr[i + 1] - 1)
        length(r) > 1 || continue
        o = sortperm(view(wgt, r); rev = true)
        adj[r] = adj[r][o]
        wgt[r] = wgt[r][o]
    end
    # maximum matching of the weak rows by augmenting paths (depth-first, heaviest edges first): first on the
    # edges of at least `theta` times the row's largest entry, then on all of them for the rows left over
    mate = zeros(Int, n)                      # partner of a row, 0 when free
    seen = zeros(Int, n)
    stack = Int[]; edge = Int[]
    weakrows = sort!([i for i in 1:n if weak[i] && ptr[i + 1] > ptr[i]]; by = i -> -rmax[i])
    stamp = 0
    for thr in (Float64(theta), 0.0)
        for u0 in weakrows
            mate[u0] != 0 && continue
            stamp += 1
            empty!(stack); empty!(edge)
            push!(stack, u0); push!(edge, ptr[u0])
            found = 0
            while !isempty(stack)
                u = stack[end]
                e = edge[end]
                advanced = false
                while e < ptr[u + 1]
                    v = adj[e]
                    e += 1
                    wgt[e - 1] >= thr * rmax[u] || break       # sorted: the rest of the row is lighter
                    seen[v] == stamp && continue
                    seen[v] = stamp
                    edge[end] = e
                    if mate[v] == 0
                        found = v
                    else
                        push!(stack, mate[v]); push!(edge, ptr[mate[v]])
                    end
                    advanced = true
                    break
                end
                found != 0 && break
                if !advanced
                    pop!(stack); pop!(edge)
                end
            end
            if found != 0
                # the path alternates stack[k] (weak) -> adj[edge[k] - 1]; flip it from the free end
                v = found
                for k in length(stack):-1:1
                    u = stack[k]
                    w = mate[u]                # the partner u gives up (0 for the root)
                    mate[u] = v
                    mate[v] = u
                    v = w
                end
            end
        end
    end
    pairs = Tuple{Int, Int}[]
    for i in 1:n
        weak[i] && mate[i] != 0 && push!(pairs, minmax(i, mate[i]))
    end
    sort!(pairs; by = last)
    return pairs
end

const REORDER_TIMES = Dict{Symbol, Float64}()     # wall seconds of the last reordering, by step (diagnostic)
_rtic!(name::Symbol, t0) = (REORDER_TIMES[name] = get(REORDER_TIMES, name, 0.0) + (time() - t0); time())

function _reorder!(solver::DirectSolver{T}) where {T}
    _check_analysis_supported(solver)
    _poll_interrupt(solver.options.user_host_interrupt)
    tic = time_ns()
    empty!(REORDER_TIMES); t0 = time()
    A = solver.A
    solver.host_rowptr = Array(A.rowptr)
    solver.host_colval = Array(A.colval)
    t0 = _rtic!(:host_copy, t0)
    greedy = GREEDY_PAIRS[] && solver.options.user_perm === nothing && solver.options.schur_mode != 1 &&
             _pairs_structure(_structure(solver.structure))
    if greedy
        # 2×2 pivot pairs from a heavy-edge matching of the rows with a weak diagonal: no MC64, no scaling
        solver.host_matching = nothing
        solver.analysis_colval = solver.host_colval
        P = SymmetricPattern(solver.host_rowptr, solver.analysis_colval, A.nrows, solver.structure;
                             view = _stored_view(solver), index = A.index, device = _device_backend(solver))
        solver.host_pattern = P
        t0 = _rtic!(:pattern, t0)
        rp, cv = _host_pattern(solver.host_rowptr, solver.host_colval, A.nrows, A.index)
        pairs = greedy_pairs(rp, cv, Array(_first_member(A)), A.nrows)
        t0 = _rtic!(:greedy_pairs, t0)
        solver.ordering = compute_ordering(P, solver.options; T, pairs)
        t0 = _rtic!(:compute_ordering, t0)
        solver.schur = nothing
    else
    # matching and scaling (from the values of the first batch member); "G": the analysis runs on (Dr A Dc)[:, q]
    m = compute_matching(solver.host_rowptr, solver.host_colval, _first_member(A), A.nrows, solver.structure,
                         solver.options; view = _stored_view(solver), index = A.index)
    solver.host_matching = m
    t0 = _rtic!(:matching, t0)
    solver.analysis_colval = m === nothing || m.symmetric ? solver.host_colval :
                             matched_colval(m, solver.host_colval, A.index)
    P = SymmetricPattern(solver.host_rowptr, solver.analysis_colval, A.nrows, solver.structure;
                         view = _stored_view(solver), index = A.index, device = _device_backend(solver))
    solver.host_pattern = P                 # reused by _symbolic! (same arrays, same analysis)
    t0 = _rtic!(:pattern, t0)
    if solver.options.schur_mode == 1
        # Schur complement mode: the Schur rows and columns last, no 2×2 pivot pairs
        flags = schur_flags(solver.options.user_schur_indices, A.nrows)
        solver.ordering = compute_schur_ordering(P, solver.options, flags; T)
        rowptr, colval = schur_pattern(P, flags)
        solver.schur = SchurState(flags, findall(flags), rowptr, colval, nothing, VIEW_FULL)
    elseif m !== nothing && m.symmetric && matching_job(m.alg) == 5
        # 2×2 pivot pairs ("S"/"H") from the cycles of the scaled symmetric matching (issue #67); jobs 1–4 (no
        # scaling; job 1 ignores the values) keep the pairs of the analysis without matching
        pairs = pairs_enabled(solver.structure, solver.options) ?
                matching_pairs(m, solver.host_rowptr, solver.host_colval, _first_member(A), A.nrows, solver.structure,
                               solver.options; view = _stored_view(solver), index = A.index) : Tuple{Int, Int}[]
        t0 = _rtic!(:matching_pairs, t0)
        solver.ordering = compute_ordering(P, solver.options; T, pairs)
        t0 = _rtic!(:compute_ordering, t0)
        solver.schur = nothing
    else
        # 2×2 pivot pairs ("S"/"H"): the only host copy of the values, at analysis (of the first batch member)
        pp = analysis_pairs(P, solver.host_rowptr, solver.host_colval, _first_member(A), A.nrows, solver.structure,
                            solver.options; view = _stored_view(solver), index = A.index)
        t0 = _rtic!(:analysis_pairs, t0)
        solver.ordering = compute_ordering(P, solver.options; T, pp.pairs, pp.candidates)
        t0 = _rtic!(:compute_ordering, t0)
        solver.schur = nothing
    end
    end
    solver.host_symbolic = solver.symbolic = solver.numeric = solver.workspace = solver.refinement = nothing
    solver.matching = solver.fsolve = nothing
    solver.stage = STAGE_REORDERED
    _log(LOG_INFO, () -> "reordering: n = $(A.nrows), nnz = $(nnz(A)), $(_elapsed(tic))")
    return solver
end

# the device matching state of the analysis `Sh` (host) / `Sd` (device maps)
function _matching_state(solver::DirectSolver{T, INT}, Sh::Symbolic, Sd::Symbolic) where {T, INT}
    m = solver.host_matching
    R = real(T)
    be = solver.backend
    cperm = m.symmetric ? Sd.perm : _index_vector(be, m.perm[Sh.perm], INT, :perm_matching)
    dev(x) = (y = KernelAbstractions.allocate(be, R, length(x)); copyto!(y, R.(x)); y)
    io = SolveScaling(Sd.perm, cperm, dev(m.rscale), dev(m.cscale))
    weights = dev(entry_scaling(m, solver.host_rowptr, solver.host_colval, solver.A.nrows; index = solver.A.index))
    values = KernelAbstractions.zeros(be, T, length(solver.A.nzval))
    return MatchingState(io, weights, values)
end

# the values the numeric phase factors: the user's, or scaled by the matching
function _factor_values(solver::DirectSolver)
    nz = _flat(solver.A.nzval)
    st = solver.matching
    st === nothing && return nz
    return scale_values!(st.values, st.weights, nz)
end

# the matching permutations and scalings of the solve phases (`nothing` without matching)
_solve_scaling(solver::DirectSolver) = solver.matching === nothing ? nothing : solver.matching.io

# the values of the first batch member (all of them for a single matrix)
_first_member(A::CSR) = nbatch(A) == 1 ? A.nzval : A.nzval isa AbstractMatrix ? view(A.nzval, :, 1) :
                        view(A.nzval, 1:nnz(A))

function _symbolic!(solver::DirectSolver{T, INT}) where {T, INT}
    solver.stage >= STAGE_REORDERED ||
        throw(_phase_error("symbolic_factorization", "needs \"reordering\" (or run \"analysis\")"))
    _check_analysis_supported(solver)
    _poll_interrupt(solver.options.user_host_interrupt)
    tic = time_ns()
    opts = solver.options
    A = solver.A
    ord = solver.ordering
    P = solver.host_pattern                 # built by _reorder! from the same arrays
    P === nothing &&
        (P = SymmetricPattern(solver.host_rowptr, solver.analysis_colval, A.nrows, solver.structure;
                              view = _stored_view(solver), index = A.index, device = _device_backend(solver)))
    if solver.schur === nothing
        sp = supernode_partition(factor_pattern(P, ord), ord.perm, opts; etree_hint = ord.etree_hint)
        schur = 0
    else
        sp = schur_supernode_partition(factor_pattern(P, ord), ord.perm, length(solver.schur.indices), opts)
        schur = nsupernodes(sp)
    end
    schedule_opts = _backend_schedule_options(solver.backend, solver.structure, opts, solver.nbatch)
    sc = build_schedule(sp, schedule_opts, T; reserve = subtree_local_reserve(solver.structure),
                         elsize = schedule_elsize(solver.structure, T), schur,
                         max_local = max_local_bytes(solver.backend))
    layout = build_layout(sp, sc; ldlt = _is_ldlt_structure(solver.structure))
    Sh = Symbolic(sp, sc, layout, solver.host_rowptr, solver.analysis_colval, A.nrows, solver.structure;
                  view = _stored_view(solver), index = A.index, device = _device_backend(solver))
    nrhs = solver.workspace === nothing ? solver.nbatch : max_rhs(solver.workspace)
    Sd = adapt(solver.backend, Sh, INT)
    solver.host_symbolic = Sh
    solver.symbolic = Sd
    solver.numeric = allocate_numeric(Sd, T, solver.backend; nbatch = solver.nbatch)
    solver.workspace = allocate_solve(Sd, T, solver.backend, nrhs)
    solver.matching = solver.host_matching === nothing ? nothing : _matching_state(solver, Sh, Sd)
    solver.refinement = nothing
    solver.fsolve = nothing
    # the inverse storage and the solve segment of the fused solve, sized once per analysis (T36)
    opts.solve_alg == SOLVE_PARTITIONED_INVERSE && (solver.fsolve = _fused_solve_plan(solver))
    solver.stage = STAGE_ANALYZED
    solver.fresh_factorization = true
    fill!(solver.info, 0)
    _log(LOG_INFO, () -> "symbolic_factorization: $(nsupernodes(Sh)) supernodes, nnz(L) = $(sp.nnz_L), " *
                         "flops = $(sp.flops), $(_elapsed(tic))")
    return solver
end

function _factorize!(solver::DirectSolver, p::Phase)
    name = convert(String, p)
    solver.stage >= STAGE_ANALYZED || throw(_phase_error(name, "needs \"analysis\""))
    p == PHASE_REFACTORIZATION && solver.stage < STAGE_FACTORIZED &&
        throw(_phase_error(name, "needs a previous \"factorization\""))
    N, S = solver.numeric, solver.symbolic
    _set_members!(solver)
    if p == PHASE_REFACTORIZATION
        for j in 1:N.plan.nact[]
            solver.info[N.plan.members_host[j]] = 0
        end
    end
    fs = solver.fsolve
    algo1 = fs !== nothing && solver.options.solve_alg == SOLVE_PARTITIONED_INVERSE
    algo1 && _check_algo1_factorization(solver, name)
    tic = time_ns()
    try
        _numeric_phase!(solver)
    catch err
        if err isa InterruptedError
            # the panels are partly overwritten: back to "analyzed", a "factorization" must follow
            solver.stage = STAGE_ANALYZED
            solver.fresh_factorization = true
            fill!(solver.info, 0)
            _log(LOG_INFO, () -> "$name: interrupted")
        end
        rethrow()
    end
    # solve_alg = "algo1": the L₁₁ inverses of the new factor (one launch, asynchronous); a factorization
    # under another solve_alg leaves them stale, and an "algo1" solve then raises
    fs === nothing || (algo1 ? _fused_invert!(fs) : _fused_stale!(fs))
    member_info!(solver.info, N, S)
    solver.stage = STAGE_FACTORIZED
    p == PHASE_FACTORIZATION && (solver.fresh_factorization = false)
    _log(LOG_INFO, () -> "$name: info = $(_info_value(solver)), $(_elapsed(tic)) (launches, asynchronous)")
    return solver
end

# the members the next numeric or solve phase processes (`ubatch_index`, `ubatch_mask`)
function _set_members!(solver::DirectSolver)
    opts = solver.options
    nb = solver.nbatch
    if opts.ubatch_index == -1 && opts.ubatch_mask === nothing
        N = solver.numeric
        N.plan.nact[] == nb || set_members!(N, 1:nb)
        return N
    end
    members = active_members(nb, opts.ubatch_index, opts.ubatch_mask)
    isempty(members) && throw(InvalidValueError("ubatch_index and ubatch_mask select no batch member"))
    return set_members!(solver.numeric, members)
end

# the "info" data parameter: an `Int` for a single matrix, a vector over the members of a batch
_info_value(solver::DirectSolver) = solver.nbatch == 1 ? solver.info[1] : copy(solver.info)

_elapsed(tic) = string(round((time_ns() - tic) / 1.0e6; digits = 3), " ms")

# The numeric phase of the structure, behind a barrier: the structure is a run-time value, and a static call
# would compile the Cholesky, LDLᵀ/LDLᴴ and LU paths with every solver, on the CPU backend all their kernels (most
# of the test suite's compile time). The barrier takes the mutable handle only: the dynamic call boxes nothing
# (an immutable `Numeric` or `Symbolic` argument would be copied to the heap on every call).
function _numeric_phase!(solver::DirectSolver)
    if _is_ldlt_structure(solver.structure)
        Base.inferencebarrier(_numeric_phase_ldlt!)(solver)
    elseif solver.structure == STRUCTURE_GENERAL
        Base.inferencebarrier(_numeric_phase_lu!)(solver)
    else
        Base.inferencebarrier(_numeric_phase_cholesky!)(solver)
    end
    return nothing
end

function _numeric_phase_cholesky!(solver::DirectSolver)
    factorize_cholesky!(solver.numeric, solver.symbolic, _factor_values(solver); opts = solver.options)
    return nothing
end

function _numeric_phase_ldlt!(solver::DirectSolver)
    factorize_ldlt!(solver.numeric, solver.symbolic, _factor_values(solver); opts = solver.options)
    return nothing
end

function _numeric_phase_lu!(solver::DirectSolver)
    factorize_lu!(solver.numeric, solver.symbolic, _factor_values(solver); opts = solver.options)
    return nothing
end

_flat(nzval::AbstractVector) = nzval
_flat(nzval::AbstractMatrix) = vec(nzval)

# user data of a right-hand side / solution: (array, transposed); an `n × nrhs × nbatch` array is the
# `n × (nrhs nbatch)` matrix with the same memory (uniform batch)
_rhs_data(X::AbstractVecOrMat) = (X, false)
function _rhs_data(X::MatrixDescriptor)
    X.data === nothing && throw(InvalidValueError("MatrixDescriptor has no data; call update! first"))
    X.nbatch == 1 || !X.transposed ||
        throw(NotSupportedError("row-major (transposed) right-hand sides of a uniform batch are not supported"))
    return (_rhs_matrix(X.data), X.transposed)
end
_rhs_data(X::AbstractArray{<:Any, 3}) = (_rhs_matrix(X), false)
_rhs_data(X::AbstractArray) = throw(InvalidValueError("$(ndims(X))-D right-hand sides are not supported"))
_rhs_data(X) = throw(InvalidValueError("the solve phases need a vector, a matrix, an n × nrhs × nbatch array or a " *
                                       "MatrixDescriptor, got $(typeof(X))"))

_rhs_matrix(X::AbstractVecOrMat) = X
_rhs_matrix(X::AbstractArray{<:Any, 3}) = reshape(X, size(X, 1), size(X, 2) * size(X, 3))

function _check_rhs_backend(solver::DirectSolver, X, name)
    typeof(KernelAbstractions.get_backend(X)) == typeof(solver.backend) ||
        throw(InvalidValueError("$name lives on $(typeof(KernelAbstractions.get_backend(X))), the solver on " *
                                "$(typeof(solver.backend))"))
    return nothing
end

# the workspace for `nrhs` right-hand sides (reallocated only when nrhs grows)
function _workspace!(solver::DirectSolver{T}, nrhs::Int) where {T}
    ws = solver.workspace
    max_rhs(ws) >= nrhs && return ws
    ws = allocate_solve(solver.symbolic, T, solver.backend, nrhs)
    solver.workspace = ws
    return ws
end

# the refinement workspace for `nrhs` right-hand sides (the device map is built at the first use after an
# analysis, the residual storage reallocated only when nrhs grows)
function _refinement!(solver::DirectSolver{T, INT}, nrhs::Int) where {T, INT}
    W = solver.refinement
    if W === nothing
        F = full_pattern_map(solver.host_rowptr, solver.host_colval, solver.A.nrows, solver.structure;
                             view = _stored_view(solver), index = solver.A.index)
        W = allocate_refinement(refinement_map(F; transpose = solver.structure == STRUCTURE_GENERAL), T, INT,
                                solver.backend, max(nrhs, max_rhs(solver.workspace)); n = solver.A.nrows)
    elseif max_rhs(W) < nrhs
        W = _grow_refinement(W, nrhs)
    end
    solver.refinement = W
    return W
end

function _solve!(solver::DirectSolver{T}, p::Phase, X, B) where {T}
    name = convert(String, p)
    solver.stage >= STAGE_FACTORIZED || throw(_phase_error(name, "needs a \"factorization\""))
    opts = solver.options
    Bd, bt = _rhs_data(B)
    Xd, xt = _rhs_data(X)
    xt == bt || throw(InvalidValueError("X and B must have the same layout (transposed or not)"))
    eltype(Bd) == T && eltype(Xd) == T ||
        throw(InvalidValueError("X ($(eltype(Xd))) and B ($(eltype(Bd))) must have the solver's element type $T"))
    _check_rhs_backend(solver, Bd, "B")
    _check_rhs_backend(solver, Xd, "X")
    _solve_phase!(solver, p, Xd, Bd, bt)
    return solver
end

function _solve_phase!(solver::DirectSolver, p::Phase, X::AbstractVecOrMat, B::AbstractVecOrMat, transposed::Bool)
    S, N = solver.symbolic, solver.numeric
    opts = solver.options
    n = S.n
    nu = rhs_count(B, n; transposed)                   # user columns: nrhs per member × nbatch
    rhs_count(X, n; transposed) == nu ||
        throw(DimensionMismatch("X has $(rhs_count(X, n; transposed)) right-hand sides, B has $nu"))
    nb = solver.nbatch
    nb == 1 || !transposed ||
        throw(NotSupportedError("row-major (transposed) right-hand sides of a uniform batch are not supported"))
    nu % nb == 0 ||
        throw(DimensionMismatch("$nu right-hand side columns do not split over the $nb members of the batch"))
    nrhs = nu ÷ nb
    _set_members!(solver)
    ws = _workspace!(solver, nu)
    bm = batch_map(N; nrhs)
    det = opts.deterministic_mode == 1
    cj = solve_conjugated(solver.structure, eltype(ws), solver.A.transposed, opts.solve_mode)
    tm = solve_transposed(solver.structure, solver.A.transposed, opts.solve_mode)   # LU: solve with Mᵀ
    S.schedule.schur > 0 && return _schur_solve_phase!(solver, p, X, B, transposed, nrhs, ws, bm, det, cj, tm)
    (p == PHASE_SOLVE_FWD_SCHUR || p == PHASE_SOLVE_BWD_SCHUR) &&
        throw(_phase_error(convert(String, p), "needs an analysis with schur_mode = 1"))
    pin, sin, pout, sout = solve_io(S, _solve_scaling(solver), tm)
    # solve_alg = "algo1": the partitioned-inverse fused solve of the analysis (`nothing`: the level sweeps)
    fs = opts.solve_alg == SOLVE_PARTITIONED_INVERSE ? _algo1_solve_state(solver, p, nu) : nothing
    refine = opts.ir_n_steps > 0 && (p == PHASE_SOLVE || p == PHASE_SOLVE_REFINEMENT)
    if p == PHASE_SOLVE_REFINEMENT && refine && Base.mightalias(X, B)
        throw(InvalidValueError("\"solve_refinement\" needs the original right-hand side: X and B must not alias"))
    end
    W = refine ? _refinement!(solver, nu) : nothing
    if p == PHASE_SOLVE
        Bs, bt = B, transposed
        if refine && Base.mightalias(X, B)     # the solve overwrites B: keep a copy for the residual
            copy_rhs!(W.Bc, B; nrhs = nu, transposed)
            Bs, bt = W.Bc, false
        end
        permute_rhs!(ws.Y, B, pin; transposed, conjugate = cj, bm, scale = sin)
        if fs === nothing
            forward_sweep!(ws, S, N; nrhs, deterministic = det, transpose = tm)
            diagonal_sweep!(ws, S, N; nrhs)
            backward_sweep!(ws, S, N; nrhs, transpose = tm)
        else
            _fused_sweeps!(fs, ws, S, N, det)
        end
        unpermute_solution!(X, ws.Y, pout; transposed, conjugate = cj, bm, scale = sout)
        refine ? _refine_phase!(solver, W, ws, X, Bs, transposed, bt, cj, det, tm, fs) : (solver.ir_steps = 0)
    elseif p == PHASE_SOLVE_FWD_PERM
        permute_rhs!(ws.Y, B, pin; transposed, conjugate = cj, bm, scale = sin)
    elseif p == PHASE_SOLVE_FWD
        fs === nothing ? forward_sweep!(ws, S, N; nrhs, deterministic = det, transpose = tm) :
                         _fused_forward!(fs, ws, S, N, det)
    elseif p == PHASE_SOLVE_DIAG
        fs === nothing ? diagonal_sweep!(ws, S, N; nrhs) : _fused_diagonal!(fs, ws, S, N)
    elseif p == PHASE_SOLVE_BWD
        fs === nothing ? backward_sweep!(ws, S, N; nrhs, transpose = tm) : _fused_backward!(fs, ws, S, N)
    elseif p == PHASE_SOLVE_BWD_PERM
        unpermute_solution!(X, ws.Y, pout; transposed, conjugate = cj, bm, scale = sout)
    else  # PHASE_SOLVE_REFINEMENT
        refine ? _refine_phase!(solver, W, ws, X, B, transposed, transposed, cj, det, tm, fs) : (solver.ir_steps = 0)
    end
    return nothing
end

# Schur complement mode (PLAN §3.6, ≅ cuDSS): the phases read `B` and write `X`, the intermediate vectors are
# in factor order (the Schur block last, in increasing original order); LU's diagonal is part of the backward
# sweep, as in cuDSS, so `"solve_diag"` only applies D⁻¹ of LDLᵀ/LDLᴴ
function _schur_solve_phase!(solver::DirectSolver, p::Phase, X, B, transposed::Bool, nrhs::Int, ws::SolveWorkspace,
                             bm, det::Bool, cj::Bool, tm::Bool)
    S, N = solver.symbolic, solver.numeric
    lu = solver.structure == STRUCTURE_GENERAL
    id = Base.OneTo(S.n)
    if p == PHASE_SOLVE_FWD_SCHUR
        permute_rhs!(ws.Y, B, S.perm; transposed, conjugate = cj, bm)
        forward_sweep!(ws, S, N; nrhs, deterministic = det, transpose = tm)
        unpermute_solution!(X, ws.Y, id; transposed, conjugate = cj, bm)
    elseif p == PHASE_SOLVE_DIAG
        permute_rhs!(ws.Y, B, id; transposed, conjugate = cj, bm)
        lu || diagonal_sweep!(ws, S, N; nrhs)
        unpermute_solution!(X, ws.Y, id; transposed, conjugate = cj, bm)
    elseif p == PHASE_SOLVE_BWD_SCHUR
        permute_rhs!(ws.Y, B, id; transposed, conjugate = cj, bm)
        lu && diagonal_sweep!(ws, S, N; nrhs)
        backward_sweep!(ws, S, N; nrhs, transpose = tm)
        unpermute_solution!(X, ws.Y, S.perm; transposed, conjugate = cj, bm)
    else
        throw(NotSupportedError("phase \"$(convert(String, p))\" with schur_mode = 1: the factorization is partial; " *
                                "use \"solve_fwd_schur\", \"solve_diag\" and \"solve_bwd_schur\""))
    end
    solver.ir_steps = 0
    return nothing
end

function _refine_phase!(solver::DirectSolver, W::RefinementWorkspace, ws::SolveWorkspace, X, B, xt::Bool, bt::Bool,
                        cj::Bool, det::Bool, tm::Bool, fs = nothing)
    opts = solver.options
    done = Ref(0)   # the corrections applied, also when the refinement is interrupted
    try
        driver = opts.ir_mode == IR_FGMRES ? fgmres_refine! : refine!
        if fs === nothing
            driver(X, B, W, ws, solver.symbolic, solver.numeric, vec(solver.A.nzval); nsteps = opts.ir_n_steps,
                   tol = opts.ir_tol, transposed = xt, b_transposed = bt, conjugate = cj, deterministic = det,
                   interrupt = opts.user_host_interrupt, progress = done, transpose_matrix = tm,
                   scaling = _solve_scaling(solver))
        else            # solve_alg = "algo1": the corrections through the fused solve
            driver(X, B, W, ws, solver.symbolic, solver.numeric, vec(solver.A.nzval); nsteps = opts.ir_n_steps,
                   tol = opts.ir_tol, transposed = xt, b_transposed = bt, conjugate = cj, deterministic = det,
                   interrupt = opts.user_host_interrupt, progress = done, transpose_matrix = tm,
                   scaling = _solve_scaling(solver), fused = fs)
        end
    finally
        solver.ir_steps = done[]
    end
    steps = done[]
    unit = opts.ir_mode == IR_FGMRES ? "FGMRES iterations" : "steps"
    _log(LOG_INFO, () -> "solve_refinement: $steps of $(opts.ir_n_steps) $unit")
    return nothing
end

"""
    analyze!(solver, X = nothing, B = nothing; asynchronous = true) -> solver

`execute!("analysis", solver, X, B; asynchronous)`.
"""
function analyze!(solver::DirectSolver, X = nothing, B = nothing; asynchronous::Bool = true)
    execute!("analysis", solver, X, B; asynchronous)
    return solver
end

"""
    factorize!(solver, X = nothing, B = nothing; asynchronous = true) -> solver

`execute!("factorization", solver, X, B; asynchronous)`.
"""
function factorize!(solver::DirectSolver, X = nothing, B = nothing; asynchronous::Bool = true)
    execute!("factorization", solver, X, B; asynchronous)
    return solver
end

"""
    refactorize!(solver, X = nothing, B = nothing; asynchronous = true) -> solver

`execute!("refactorization", solver, X, B; asynchronous)`.
"""
function refactorize!(solver::DirectSolver, X = nothing, B = nothing; asynchronous::Bool = true)
    execute!("refactorization", solver, X, B; asynchronous)
    return solver
end

"""
    solve!(solver, X, B; asynchronous = true) -> X

`execute!("solve", solver, X, B; asynchronous)`.
"""
function solve!(solver::DirectSolver, X, B; asynchronous::Bool = true)
    execute!("solve", solver, X, B; asynchronous)
    return X
end

# ---------------------------------------------------------------------------
# parameters

# data parameters the solver computes (PLAN §1.4, §1.7)
const SOLVER_OUTPUTS = ("lu_nnz", "flops", "nsuperpanels", "memory_estimates", "perm_reorder_row",
                        "perm_reorder_col", "perm_row", "perm_col", "diag", "npivots", "inertia", "pivot_stats",
                        "schur_shape", "schur_matrix", "perm_matching", "scale_row", "scale_col")

# task that provides the other computed data parameters
function _output_task(name)
    name == "nd_partition_tree" && return "T30"
    return "T27"   # hybrid_device_memory_min
end

"""
    setparam!(solver::DirectSolver, name::String, value)

Set a configuration or user-input data parameter of `solver` (≅ `cudss_set`):
everything [`setparam!`](@ref)`(::Options, …)` accepts, stored in
`solver.options` and used by the next phase that reads it, plus the data
parameter `"info"` (an integer, or for a uniform batch an integer for every
member or a vector of `nbatch` integers; CUDSS.jl resets it before a
refactorization). Uniform batch: `"ubatch_size"` (`0` or the batch size),
`"ubatch_index"` (0-based member, `-1` = all) and `"ubatch_mask"` (`nbatch`
flags 0/1, or `nothing`) select the members of the next phases; the index and
the mask are checked against the batch size when a phase runs.
`"pivot_sign"` (PLAN §1.7: a vector of `n` entries in `(-1, 0, 1)`, host or
device, or `nothing`) is checked against the size of the matrix; the next
`"factorization"`/`"refactorization"` copies it to the device; it steers the
perturbation of LDLᵀ/LDLᴴ only and is ignored for `"G"` (LU perturbs with the
sign of the pivot) and the Cholesky structures. Setting
`"ir_n_steps"` (the number of refinement steps requested) makes
[`getparam`](@ref) report that value again until the next solve.
`"schur_matrix"` (Schur complement mode, after `"reordering"`/`"analysis"`)
registers the destination that `getparam(solver, "schur_matrix")` fills (≅
`cudss_set(solver, "schur_matrix", S)` then `cudss_get`): a dense `ns × ns`
matrix on the solver's backend (or a [`MatrixDescriptor`](@ref) holding one),
a [`CSR`](@ref) (or a backend CSR matrix, e.g. `CuSparseMatrixCSR`) with
`ns + 1` row pointers and room for exactly the entries of the exported pattern,
or a tuple `(csr, view)` with `view` `'L'`, `'U'` or `'F'` (the default) to
export one triangle; `nothing` unregisters it.
Computed data parameters (`"lu_nnz"`, `"diag"`, `"perm_row"`, …) cannot be set
(`ArgumentError`): read them with [`getparam`](@ref) or [`getparam!`](@ref),
which replaces cuDSS's set-buffer-then-get protocol.
"""
function setparam!(solver::DirectSolver, name::AbstractString, value)
    if name == "info"
        if value isa AbstractVector && solver.nbatch > 1
            length(value) == solver.nbatch && all(x -> x isa Integer && !(x isa Bool), value) ||
                throw(InvalidValueError("invalid value $(repr(value)) for parameter \"info\"; expected " *
                                        "$(solver.nbatch) integers"))
            solver.info .= value
        else
            (value isa Integer && !(value isa Bool)) ||
                throw(InvalidValueError("invalid value $(repr(value)) for parameter \"info\"; expected an integer"))
            fill!(solver.info, Int(value))
        end
    elseif name == "schur_matrix"
        _set_schur_dest!(solver, value)
    elseif name == "pivot_sign" && value !== nothing && length(value) != size(solver, 1)
        throw(InvalidValueError("pivot_sign has $(length(value)) entries, the matrix has $(size(solver, 1)) rows"))
    else
        setparam!(solver.options, name, value)
        name == "ir_n_steps" && (solver.ir_steps = -1)
    end
    return nothing
end

function _need_stage(solver::DirectSolver, stage::Int, name)
    solver.stage >= stage ||
        throw(FactorizationError(0, "the data parameter \"$name\" needs the " *
                                    "$(stage == STAGE_FACTORIZED ? "\"factorization\"" : "\"analysis\"") phase"))
    return nothing
end

"""
    getparam(solver::DirectSolver, name::String)

Value of a parameter of `solver` (≅ `cudss_get`). Configuration and user-input
parameters come from `solver.options` ([`getparam`](@ref)`(::Options, …)`).
The data parameters computed by the solver:

| name | value | available after |
| --- | --- | --- |
| `"info"` | `Int`: `0`, or the original column (1-based) of the first failed pivot (Cholesky: non-positive; LDLᵀ/LDLᴴ and LU: exactly zero with `pivot_epsilon = 0`, the other tiny pivots are perturbed) | always |
| `"ubatch_mask"` | the `"ubatch_mask"` set (or `nothing`) | always |
| `"ir_n_steps"` | `Int`: refinement steps performed by the last `"solve"`/`"solve_refinement"` (≤ the configured `ir_n_steps`, fewer when `ir_tol` stopped early); the configured value before the first solve and after `setparam!(solver, "ir_n_steps", k)` | always |
| `"lu_nnz"` | `Int64`: nonzeros of `L` (diagonal included, amalgamation zeros excluded) | analysis |
| `"flops"` | `Float64`: factorization flops of the stored panels | analysis |
| `"nsuperpanels"` | `Int`: supernodes after amalgamation | analysis |
| `"memory_estimates"` | `Vector{Int64}` (16 entries, see [`memory_estimates`](@ref)) | analysis |
| `"perm_reorder_row"`, `"perm_reorder_col"` | `Vector{Int}`: the fill-reducing permutation, 1-based (`perm[k]` = original index of the `k`-th pivot) | reordering |
| `"perm_row"`, `"perm_col"` | `Vector{Int}`: the final permutation of the factor (= the reordering for Cholesky and LDLᵀ/LDLᴴ); LU (`"G"`) after a factorization: `perm_row[k]` is the original row of factor row `k` (the reordering composed with the local row interchanges of batch member 1), `perm_col` the reordering (with matching: composed with the matching, `perm_matching[reordering]`), so `A[perm_row, perm_col] = L D U` (with matching `Dr[perm_row] A[perm_row, perm_col] Dc[perm_col] = L D U`, the scalings `Dr`, `Dc` of `"scale_row"`/`"scale_col"` as diagonal matrices in the original numbering). For a CSC input (`CuSparseMatrixCSC`, [`csr_of_transpose`](@ref)) `A` is the stored CSR matrix, the transpose of the matrix given | analysis |
| `"perm_matching"` | `Vector{Int}`: the matching permutation ([`Matching`](@ref)): row `i` is matched to column `perm_matching[i]` (`"G"`: `A[:, perm_matching]` has the matched entries on its diagonal; symmetric structures: only its cycles are used, for the 2×2 pivot pairs) | reordering (`matching_alg ≠ "default"`) |
| `"scale_row"`, `"scale_col"` | `Vector{real(T)}`: the row and column scaling factors `Dr`, `Dc` of the factored matrix, in the original numbering (ones for `"algo1"`–`"algo4"`; equal for the symmetric structures) | reordering (`matching_alg ≠ "default"`) |
| `"diag"` | vector of `T` on the solver's backend: the diagonal of `L` (Cholesky), of `D` (LDLᵀ/LDLᴴ; for a 2×2 block its two diagonal entries) or of `D` in `L D U` (LU, = the diagonal of `U` in `L U`) in factor order; Schur complement mode: `1` on the (unfactored) Schur block | factorization |
| `"npivots"` | `INT`: perturbed pivots (LDLᵀ/LDLᴴ, LU; `0` for Cholesky); valid when `"info"` is `0` (after a failed front the counts of the fronts above it are stale) | factorization |
| `"inertia"` | `Tuple{INT, INT}`: `(npos, nneg)` of D (after perturbation, so the inertia of `A + E`; read it with `"npivots"`); `(0, 0)` for complex symmetric `"S"` and for `"G"`; Cholesky: `(number of positive pivots, 0)`; valid when `"info"` is `0`, as `"npivots"` | factorization |
| `"pivot_stats"` | `NamedTuple` `(npos, nneg, nzero, nperturbed, n2x2)` of `Int64` (PLAN §1.7); in Schur complement mode `"npivots"`, `"inertia"` and `"pivot_stats"` count the factored block `A₁₁` only; valid when `"info"` is `0`, as `"npivots"` | factorization |
| `"schur_shape"` | `(nrows, ncols, nnz)` of `Int64`: the size `ns` of the Schur complement and the nonzeros of its symbolic pattern ([`schur_pattern`](@ref)); for the symmetric structures one triangle with the diagonal (as the sparse export of one triangle) | analysis (`schur_mode = 1`) |
| `"schur_matrix"` | the Schur complement `S = A₂₂ − A₂₁ A₁₁⁻¹ A₁₂` of the rows and columns of `"user_schur_indices"` (in their increasing order), written into the destination registered with [`setparam!`](@ref) and returned; without one, a new dense `ns × ns` matrix on the solver's backend. Symmetric structures: a dense destination gets the full matrix, a sparse one the triangle of its view | factorization (`schur_mode = 1`) |

Uniform batch (`nbatch > 1`): `"info"`, `"npivots"`, `"inertia"` and
`"pivot_stats"` are vectors with one entry per batch member, `"diag"` is the
`n · nbatch` vector of the members' diagonals one after the other; the
analysis outputs are shared by the members. A factorization restricted by
`"ubatch_index"`/`"ubatch_mask"` updates the active members only: the others
keep the `"info"`, `"npivots"`, `"inertia"` and `"pivot_stats"` of their last
factorization. `"perm_row"` of an LU batch is
batch member 1's row order, by design: cuDSS returns the vector outputs of a
uniform batch (`"diag"`) for member 1 only and does not implement
`"perm_row"` at all (cuDSS 0.8). `"diag"` is the deliberate exception and
returns every member.

The pivot statistics are reduced on the device ([`reduce_stats!`](@ref)) and
copied to the host when read (one synchronization). The reordering
permutation after `"reordering"` alone is the ordering algorithm's; `"symbolic_factorization"` composes it with the supernodal
renumbering, and from then on both permutations are the one the factor uses.
Data parameters of later tasks (`"nd_partition_tree"`, `"hybrid_device_memory_min"`) raise
[`NotSupportedError`](@ref); reading one before the phase that computes it raises [`FactorizationError`](@ref), and
the matching outputs without matching [`InvalidValueError`](@ref).
"""
function getparam(solver::DirectSolver, name::AbstractString)
    spec = parameter_spec(name)
    name == "info" && return _info_value(solver)
    name == "ir_n_steps" && solver.ir_steps >= 0 && return solver.ir_steps
    spec.status === :output || spec.status === :solver || return getparam(solver.options, name)
    name in SOLVER_OUTPUTS ||
        throw(NotSupportedError("the data parameter \"$name\" is not implemented yet ($(_output_task(name)))"))
    if name == "perm_reorder_row" || name == "perm_reorder_col"
        _need_stage(solver, STAGE_REORDERED, name)
        Sh = solver.host_symbolic
        return Sh === nothing ? copy(solver.ordering.perm) : copy(Sh.partition.perm)
    end
    if name in ("perm_matching", "scale_row", "scale_col")
        _need_stage(solver, STAGE_REORDERED, name)
        m = solver.host_matching
        m === nothing && throw(InvalidValueError("the data parameter \"$name\" needs matching " *
                                                 "(matching_alg ≠ \"default\" at the analysis)"))
        name == "perm_matching" && return copy(m.perm)
        return Vector{real(eltype(solver))}(name == "scale_row" ? m.rscale : m.cscale)
    end
    if name == "diag"
        _need_stage(solver, STAGE_FACTORIZED, name)
        return _factor_diag(solver)
    end
    if name == "schur_shape" || name == "schur_matrix"
        _need_stage(solver, name == "schur_shape" ? STAGE_ANALYZED : STAGE_FACTORIZED, name)
        state = _schur_state(solver, name)
        name == "schur_shape" && return _schur_shape(solver, state)
        dest = state.dest === nothing ? KernelAbstractions.zeros(solver.backend, eltype(solver), _schur_size(state),
                                                                _schur_size(state)) : state.dest
        _write_schur!(solver, state, dest, state.dest === nothing ? VIEW_FULL : state.dest_view)
        return dest
    end
    if name in ("npivots", "inertia", "pivot_stats")
        _need_stage(solver, STAGE_FACTORIZED, name)
        return _pivot_output(solver, name)
    end
    _need_stage(solver, STAGE_ANALYZED, name)
    Sh = solver.host_symbolic
    sp = Sh.partition
    name == "lu_nnz" && return Int64(sp.nnz_L)
    name == "flops" && return sp.flops
    name == "nsuperpanels" && return nsuperpanels(sp)
    name == "memory_estimates" && return _memory_estimates(solver)
    if name == "perm_row" && solver.structure == STRUCTURE_GENERAL && solver.stage >= STAGE_FACTORIZED
        piv = Array(view(solver.numeric.piv, 1:Sh.n))    # local row order of member 1
        return sp.perm[piv]
    end
    m = solver.host_matching
    name == "perm_col" && m !== nothing && !m.symmetric && return m.perm[sp.perm]   # "G": the matched columns
    return copy(sp.perm)   # perm_row, perm_col
end

# the estimates of the analysis plus, with matching, its device buffers: the scaled values (every member), the
# entry weights, the two scale vectors and, for "G", the column permutation
function _memory_estimates(solver::DirectSolver{T, INT}) where {T, INT}
    est = memory_estimates(solver.host_symbolic, T, INT)
    fs = solver.fsolve
    if fs !== nothing           # solve_alg = "algo1": slot 14, the buffers of the fused solve
        est[14] = _fused_bytes(fs)
        for k in (1, 2, 5)
            est[k] += est[14]
        end
    end
    m = solver.host_matching
    m === nothing && return est
    n = solver.A.nrows
    extra = Int64(length(solver.A.nzval)) * sizeof(T) + Int64(nnz(solver.A) + 2 * n) * sizeof(real(T)) +
            (m.symmetric ? 0 : Int64(n) * sizeof(INT))
    for k in (1, 2, 5)
        est[k] += extra
    end
    return est
end

"""
    getparam!(buffer, solver::DirectSolver, name::String) -> buffer

Write the vector-valued data parameter `name` (`"perm_reorder_row"`,
`"perm_reorder_col"`, `"perm_row"`, `"perm_col"`, `"diag"`,
`"memory_estimates"`, `"user_perm"`) of [`getparam`](@ref) into `buffer`, a host
or device vector of the right length (converted to its element type), without
the C-style set-buffer-then-get protocol of CUDSS.jl. `"schur_matrix"`: `buffer`
is any destination [`setparam!`](@ref) accepts for it (dense matrix, CSR,
`(csr, view)`), filled without registering it.
"""
function getparam!(buffer, solver::DirectSolver, name::AbstractString)
    name == "schur_matrix" && return _getparam_schur!(buffer, solver)
    throw(InvalidValueError("getparam!: the buffer of \"$name\" must be a vector, got $(typeof(buffer))"))
end

function getparam!(buffer::AbstractVector, solver::DirectSolver, name::AbstractString)
    name == "schur_matrix" && return _getparam_schur!(buffer, solver)
    value = getparam(solver, name)
    value isa AbstractVector ||
        throw(InvalidValueError("getparam!: the parameter \"$name\" is not a vector; use getparam"))
    length(buffer) == length(value) ||
        throw(DimensionMismatch("getparam!: \"$name\" has $(length(value)) entries, the buffer $(length(buffer))"))
    if eltype(value) == eltype(buffer)
        copyto!(buffer, value)
    else
        copyto!(buffer, convert(Vector{eltype(buffer)}, Array(value)))
    end
    return buffer
end

# work item (s, member k of nb): the diagonal of the panel of supernode s of member k into d[(k - 1) n + …]
@kernel function _factor_diag_kernel!(d, factor, super_ptr, front_ptr, front_nrows, ns, nb, schur)
    q = @index(Global, Linear)
    s = (q - 1) % ns + 1
    k = (q - 1) ÷ ns + 1
    @inbounds if k <= nb
        dk = _mview(d, k, nb)
        c0 = Int(super_ptr[s])
        w = Int(super_ptr[s + 1]) - c0
        f = Int(front_nrows[s])
        p0 = Int(member_panels(front_ptr, k, nb)[s])
        for j in 0:(w - 1)
            dk[c0 + j] = s == schur ? one(eltype(dk)) : factor[p0 + j * f + j]   # the Schur root is not factored
        end
    end
end

# npivots / inertia / pivot_stats from the statistics reduced on the device (Cholesky: reduced on demand),
# per member for a batch
function _pivot_output(solver::DirectSolver{T, INT}, name) where {T, INT}
    S, N = solver.symbolic, solver.numeric
    if !_is_ldlt_structure(S.structure) && S.structure != STRUCTURE_GENERAL
        _set_members!(solver)
        reduce_stats!(N, S)
    end
    totals = Array(N.totals)
    out(st) = name == "npivots" ? INT(st.nperturbed) : name == "inertia" ? (INT(st.npos), INT(st.nneg)) : st
    solver.nbatch == 1 && return out(pivot_totals(totals, 1, 1))
    return [out(pivot_totals(totals, solver.nbatch, k)) for k in 1:solver.nbatch]
end

# diagonal of L (Cholesky) or D (LDLᵀ/LDLᴴ, LU) in factor order, on the solver's backend, the members of a batch one
# after the other (Cholesky: one launch, one work item per (supernode, member))
function _factor_diag(solver::DirectSolver{T}) where {T}
    S, N = solver.symbolic, solver.numeric
    n, nb = S.n, solver.nbatch
    d = KernelAbstractions.zeros(solver.backend, T, n * nb)
    if _is_ldlt_structure(S.structure) || S.structure == STRUCTURE_GENERAL
        for k in 1:nb
            copyto!(d, (k - 1) * n + 1, N.d, (k - 1) * 2n + 1, n)
        end
        return d
    end
    ns = nsupernodes(S)
    ns > 0 || return d
    _factor_diag_kernel!(solver.backend, 64)(d, N.factor, S.super_ptr, S.front_ptr, S.front_nrows, ns, nb,
                                             S.schedule.schur; ndrange = ns * nb)
    return d
end

# ---------------------------------------------------------------------------
# Schur complement export (PLAN §3.6)

function _schur_state(solver::DirectSolver, name)
    solver.schur === nothing &&
        throw(InvalidValueError("the data parameter \"$name\" needs an analysis with schur_mode = 1"))
    return solver.schur
end

_schur_size(state::SchurState) = length(state.indices)

# nonzeros of the exported pattern for a view: one triangle with the diagonal, or all of it
function _schur_nnz(state::SchurState, view::MatrixView)
    view == VIEW_FULL && return length(state.colval)
    lower = 0
    for i in eachindex(state.indices), p in state.rowptr[i]:(state.rowptr[i + 1] - 1)
        state.colval[p] <= i && (lower += 1)
    end
    return lower      # the pattern is symmetric: as many entries in the upper triangle
end

function _schur_shape(solver::DirectSolver, state::SchurState)
    ns = _schur_size(state)
    view = solver.structure == STRUCTURE_GENERAL ? VIEW_FULL : VIEW_LOWER
    return (Int64(ns), Int64(ns), Int64(_schur_nnz(state, view)))
end

# a destination of "schur_matrix": (array or CSR, view)
_schur_destination(x::DenseMatrix) = (x, VIEW_FULL)
_schur_destination(x::CSR) = (x, VIEW_FULL)
function _schur_destination(x::MatrixDescriptor)
    (x.data isa DenseMatrix && !x.transposed && x.nbatch == 1) ||
        throw(InvalidValueError("a dense Schur complement descriptor must hold an ns × ns column-major matrix"))
    return (x.data, VIEW_FULL)
end
function _schur_destination(x::Tuple{Any, Any})
    d, _ = _schur_destination(x[1])
    d isa CSR || throw(InvalidValueError("a view only applies to a sparse (CSR) Schur complement destination"))
    return (d, _matrix_view(x[2]))
end
# a backend sparse matrix (`CuSparseMatrixCSR`, …) through its zero-copy `CSR` wrapper (extensions); not a host
# `SparseMatrixCSC`, whose `CSR` is a copy
function _schur_destination(x)
    (x isa DenseArray || x isa SparseMatrixCSC || !applicable(CSR, x)) &&
        throw(InvalidValueError("schur_matrix: expected a dense matrix, a MatrixDescriptor, a CSR matrix (or a " *
                                "backend CSR such as CuSparseMatrixCSR) or (csr, view), got $(typeof(x))"))
    return (CSR(x), VIEW_FULL)
end

function _check_schur_destination(solver::DirectSolver{T}, state::SchurState, d, view::MatrixView) where {T}
    ns = _schur_size(state)
    size(d) == (ns, ns) ||
        throw(InvalidValueError("schur_matrix: the Schur complement is $ns × $ns, the destination $(size(d))"))
    eltype(d) == T || throw(InvalidValueError("schur_matrix: the destination holds $(eltype(d)), the solver $T"))
    backend = KernelAbstractions.get_backend(d)
    typeof(backend) == typeof(solver.backend) ||
        throw(InvalidValueError("schur_matrix: the destination lives on $(typeof(backend)), the solver on " *
                                "$(typeof(solver.backend))"))
    if d isa CSR
        nz = _schur_nnz(state, view)
        nbatch(d) == 1 && length(d.nzval) == nz && nnz(d) == nz ||
            throw(InvalidValueError("schur_matrix: the sparse Schur complement with view " *
                                    "'$(convert(Char, view))' has $nz entries, the destination $(nnz(d)) " *
                                    "(colval) and $(length(d.nzval)) (nzval); see \"schur_shape\""))
    end
    return nothing
end

function _set_schur_dest!(solver::DirectSolver, value)
    state = _schur_state(solver, "schur_matrix")
    if value === nothing
        state.dest = nothing
        state.dest_view = VIEW_FULL
        return nothing
    end
    d, view = _schur_destination(value)
    _check_schur_destination(solver, state, d, view)
    state.dest = value isa Tuple ? value[1] : value
    state.dest_view = view
    return nothing
end

function _getparam_schur!(dest, solver::DirectSolver)
    _need_stage(solver, STAGE_FACTORIZED, "schur_matrix")
    state = _schur_state(solver, "schur_matrix")
    d, view = _schur_destination(dest)
    _write_schur!(solver, state, d, view)
    return dest
end

# write S into the destination `dest` (a user object, see `_schur_destination`) with `view`
function _write_schur!(solver::DirectSolver{T, INT}, state::SchurState, dest, view::MatrixView) where {T, INT}
    d, _ = _schur_destination(dest)
    _check_schur_destination(solver, state, d, view)
    tr = solver.A.transposed
    if d isa CSR
        # a transposed CSR destination stores Sᵀ: the other triangle, transposed values
        d.transposed && (tr = !tr; view = view == VIEW_LOWER ? VIEW_UPPER : view == VIEW_UPPER ? VIEW_LOWER : view)
        base = d.index == INDEX_ZERO ? 0 : 1
        keep(i, j) = view == VIEW_FULL || (view == VIEW_LOWER ? j <= i : j >= i)
        ns = _schur_size(state)
        rp = Vector{eltype(d.rowptr)}(undef, ns + 1)
        cv = Vector{eltype(d.colval)}(undef, nnz(d))
        rp[1] = base
        q = 0
        for i in 1:ns
            for p in state.rowptr[i]:(state.rowptr[i + 1] - 1)
                j = state.colval[p]
                keep(i, j) && (q += 1; cv[q] = j - 1 + base)
            end
            rp[i + 1] = q + base
        end
        copyto!(d.rowptr, rp)
        copyto!(d.colval, cv)
    end
    schur_matrix!(d, solver.numeric, solver.symbolic; transposed = tr)
    return dest
end
