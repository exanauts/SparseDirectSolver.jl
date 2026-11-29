# KKTSolver: the front end for the linear systems of an interior-point method (one
# symmetric matrix with a fixed pattern, factorized again with new values at every
# iteration, one right-hand side, the inertia read after each factorization). It picks
# the pipeline (the fused one of src/fused.jl where the backend runs it and the matrix has a
# front of width <= 256 for its solve, else the stock DirectSolver), sets the parameters of
# the chosen factorization and drives the phases.
# MadNLP's SparseDirectSolver binding (MadCoreGPU's MadCoreGPUSDSExt) is a shell over it.

"""
    KKTSolver(A, view::Char = 'L'; kwargs...)
    KKTSolver(rowptr, colval, nzval, view::Char = 'L'; kwargs...)

Solver for a real symmetric matrix that is factorized many times with the same
sparsity pattern and solved for one right-hand side at a time, as the KKT
systems of an interior-point method are. `A` is anything
[`DirectSolver`](@ref) accepts (a [`CSR`](@ref), a `SparseMatrixCSC`, a vendor
CSR or CSC matrix such as `CuSparseMatrixCSC`, `ROCSparseMatrixCSC` or
`oneSparseMatrixCSC`) and `view` the stored triangle (`'L'`, `'U'` or `'F'`); a
CSC matrix, `SparseMatrixCSC` included, is read without a copy, as the CSR of
its transpose (a `SparseMatrixCSC` with spare capacity in `rowval`/`nzval`
raises [`InvalidValueError`](@ref), see [`csr_of_transpose`](@ref)). The
backend is the one of the arrays.

The constructor chooses the pipeline, sets the parameters, runs the analysis
and factorizes the values `A` holds; with `deferred_analysis = true` it stops
after the parameters, and the first [`factorize!`](@ref) runs the analysis on
the values present then. The values alias the caller's `nzval`: write the new
values into it and call [`factorize!`](@ref), then [`solve!`](@ref) and
[`inertia`](@ref SparseDirectSolver.inertia). [`analyze!`](@ref analyze!(::KKTSolver))
redoes the analysis on the values present then and factorizes; the later
[`factorize!`](@ref) calls use the new analysis.

```julia
K = KKTSolver(A, 'L'; factorization = :ldl)   # analysis and first factorization
nonzeros(A) .= new_values                      # same pattern
factorize!(K)
getparam(K, "info") == 0 || error("factorization failed")
npos, nzero, nneg = SparseDirectSolver.inertia(K)
solve!(K, xb)                                  # xb holds b, then x
```

Keywords:

* `factorization::Symbol = :cholesky`: `:cholesky` factors `A = L Lᵀ`
  (structure `"SPD"`), `:ldl` factors `A = L D Lᵀ` (structure `"S"`) and gives
  the inertia from `D`.
* `pivoting::Symbol = :none`: `:ldl` only. `:none` factors in the pivot order
  of the analysis (static pivoting: a pivot below `pivot_epsilon` is
  replaced); `:diagonal` uses 1×1 diagonal pivoting inside the fronts
  (`pivot_type = 'D'`: a pivot that fails the `pivot_threshold` test against
  its column is exchanged for the acceptable diagonal entry of largest modulus
  of the front's fully-summed block; a pivot below `pivot_epsilon` is still
  replaced), on both pipelines: the fused one pivots in the regime-A subtrees
  and the fronts of width ≤ 64 and factors the wider fronts without
  interchanges (see [`FusedSolver`](@ref)), the stock one pivots in every
  front; `:bk` uses Bunch–Kaufman pivoting inside the fronts, which the stock
  pipeline provides.
* `matching::AbstractString = "none"`: `:ldl` only, the `"matching_alg"` of the
  analysis (`"none"` or `"default"` off, `"algo1"`–`"algo6"`; `"algo5"` and
  `"algo6"` also scale the matrix and choose the 2×2 pivot pairs of the
  ordering from the cycles of the matching, with every `pivoting`; with
  `"algo1"`–`"algo4"` and `pivoting = :none` or `:diagonal` the analysis looks
  for no pairs, as without matching), on both pipelines. It reads the values present
  at the analysis, so pass
  `deferred_analysis = true` when the matrix holds no real values yet, and call
  [`analyze!`](@ref analyze!(::KKTSolver)) to redo the analysis on the current
  values when the matching of an earlier matrix has gone stale.
* `fused::Union{Nothing, Bool} = nothing`: `true` runs the fused pipeline (a
  [`FusedSolver`](@ref)), `false` the stock one (a [`DirectSolver`](@ref)).
  `nothing` selects the fused pipeline where it runs: `pivoting = :none` or
  `:diagonal` on a backend with forward progress between workgroups (CUDA,
  AMDGPU, oneAPI). The CPU backend, Metal and `pivoting = :bk` get the stock
  pipeline. The
  fused solve needs a front of width ≤ 256: when the analysis finds none (a
  dense or nearly dense matrix), `nothing` falls back to the stock pipeline,
  with every other keyword kept, and stays on it for the later analyses;
  `pipeline(K)` then reports `:stock`. With `deferred_analysis = true` this is
  decided at the first factorization, so `pipeline(K)` may change from
  `:fused` to `:stock` there. `fused = true` raises
  [`NotSupportedError`](@ref) for such a matrix instead.
* `pivot_threshold = nothing`: `:diagonal` and `:bk` only, the
  `"pivot_threshold"` of the acceptance test (`nothing`: `0.01`).
* `pivot_epsilon = nothing`: the `"pivot_epsilon"` below which a pivot is
  replaced (`nothing`: `1e-13` for `Float64`, `1e-5` for `Float32`, as in
  cuDSS), on both pipelines. With `:ldl` and `pivoting = :none` or
  `:diagonal` a pivot `d` with `|d| < pivot_epsilon` becomes
  `±pivot_epsilon`; `0` replaces none, and a zero pivot then fails the
  factorization. On the fused pipeline a NaN or infinite pivot fails the
  factorization (`info ≠ 0`); with `:diagonal` only in the fronts wider than
  64, the others follow the stock rule.
* `matching_scaling = true`: with `matching`, factor the values scaled by the
  matching (`D A D`); `false`: the matching shapes the ordering and the 2×2
  pivot pairs only and the values are factored unscaled, so that
  `pivot_epsilon` bounds the pivots in the units of `A`.
* `matching_diagonal_shift = 0`: with `matching`, a shift of the stored diagonal
  seen by the matching only: `+δ` for the rows with `pivot_sign ≥ 0` (or no
  `pivot_sign`), `−δ` for the rows with `pivot_sign < 0`; it bounds the
  matching's scale factors on structurally zero diagonals and never reaches the
  factorization.
* `pivot_sign = nothing`: `:ldl` only, a vector of `n` entries in
  `(-2, -1, 0, 1, 2)`, the `"pivot_sign"` a replaced pivot takes (an
  interior-point method passes `1` for the primal and `-1` for the dual rows;
  `±2`: that sign for a pivot that is exactly zero, and its own sign for a
  nonzero one; `0` or `nothing`: the sign of the pivot), on both pipelines.
* `ir_n_steps::Union{Nothing, Integer} = nothing`: the `"ir_n_steps"` of the
  solve, on both pipelines: every [`solve!`](@ref) is followed by that many
  steps of plain iterative refinement against the matrix values the caller
  passed (not the scaled values of a matching, not the replaced pivots), which
  recovers accuracy lost to static pivot replacement. `nothing` or `0`: no
  refinement. The steps run without a host synchronization; `getparam(K,
  "ir_n_steps")` reports the steps of the last solve.
* `reordering::String = "algo4"`: the `"reordering_alg"` of the analysis
  (`"algo4"` nested dissection, `"algo3"` AMD, `"default"` the choice of the
  cost model).
* `user_perm = nothing`: a 1-based permutation of length `n` that replaces the
  reordering.
* `tuning::Union{Nothing, SDSTuning} = nothing`: the performance settings, see
  [`SDSTuning`](@ref SparseDirectSolver.Fused.SDSTuning). The fused pipeline
  takes [`default_tuning`](@ref SparseDirectSolver.Fused.default_tuning) of the
  backend for `nothing`; the stock pipeline keeps the defaults of
  [`DirectSolver`](@ref) for `nothing`.
* `deferred_analysis::Bool = false`: `true` leaves the analysis and the first
  factorization to the first [`factorize!`](@ref), for a matrix whose values
  are not assembled yet when the solver is built (the matching and the 2×2
  pivot pairs are decided from the values of the analysis). Until then
  `getparam(K, "info")` is `0`, and [`solve!`](@ref) and
  [`inertia`](@ref SparseDirectSolver.inertia) raise
  [`FactorizationError`](@ref).

`nothing` keeps the default of the parameter. The inner solver is the field
`inner`; [`getparam`](@ref) is forwarded to it, and
[`pipeline`](@ref SparseDirectSolver.pipeline) tells which one runs.

Raises [`InvalidValueError`](@ref) for an unknown `factorization`, `pivoting`
or `matching`, for `:diagonal` or `:bk` without `:ldl`, for `:bk` with
`fused = true`, for matching without `:ldl`, for `pivot_threshold` without
`:diagonal` or `:bk` and for `pivot_sign`
without `:ldl`; [`NotSupportedError`](@ref) for a complex element type, a
uniform batch and `fused = true` on a backend that cannot run the fused
pipeline (and, at the analysis, `fused = true` on a matrix without a front of
width ≤ 256). Every option is checked by the constructor, also with
`deferred_analysis = true`.
"""
mutable struct KKTSolver{T, INT, S <: AbstractDirectSolver{T, INT}, V <: AbstractVector{T}}
    # with `fused = nothing` on a fused-capable backend `S` is `Union{FusedSolver{T, INT, D}, D}` (D the
    # DirectSolver the FusedSolver wraps): an analysis that finds no front of width <= 256 replaces the
    # FusedSolver by its DirectSolver (`_fall_back!`); the hot paths split on the two concrete types
    inner::S
    x::V
    b::V
    info::Int
    factorized::Bool          # false until the first factorization (deferred_analysis = true)
    factorization::Symbol
    pivoting::Symbol
    auto::Bool                # fused = nothing chose the fused pipeline: it may fall back to the stock one
    stock_options::NamedTuple # the DirectSolver options the fused tuning replaced, restored by the fallback
end

KKTSolver(A, view::Char = 'L'; kwargs...) = _kkt_solver(structure -> DirectSolver(A, structure, view); kwargs...)

# a SparseMatrixCSC is read in place as the CSR of its transpose (`DirectSolver(::SparseMatrixCSC, …)` converts to
# CSR, a copy the caller's new values would not reach); the solver flips the view of a transposed CSR, and
# csr_of_transpose refuses spare capacity in rowval/nzval
KKTSolver(A::SparseMatrixCSC, view::Char = 'L'; kwargs...) =
    _kkt_solver(structure -> DirectSolver(csr_of_transpose(A), structure, view); kwargs...)

function KKTSolver(rowptr::AbstractVector{<:Integer}, colval::AbstractVector{<:Integer}, nzval::AbstractVector,
                   view::Char = 'L'; kwargs...)
    return _kkt_solver(structure -> DirectSolver(rowptr, colval, nzval, structure, view); kwargs...)
end

function _kkt_solver(make; factorization::Symbol = :cholesky, pivoting::Symbol = :none,
                     matching::AbstractString = "none", fused::Union{Nothing, Bool} = nothing,
                     pivot_threshold = nothing, pivot_epsilon = nothing, pivot_sign = nothing,
                     matching_scaling::Bool = true, matching_diagonal_shift::Real = 0.0,
                     ir_n_steps::Union{Nothing, Integer} = nothing, reordering::AbstractString = "algo4",
                     user_perm = nothing,
                     tuning::Union{Nothing, Fused.SDSTuning} = nothing, deferred_analysis::Bool = false)
    factorization in (:cholesky, :ldl) ||
        throw(InvalidValueError("factorization must be :cholesky or :ldl, got $(repr(factorization))"))
    pivoting in (:none, :diagonal, :bk) ||
        throw(InvalidValueError("pivoting must be :none, :diagonal or :bk, got $(repr(pivoting))"))
    ldl = factorization === :ldl
    bk = pivoting === :bk
    diagonal = pivoting === :diagonal
    pivoting === :none || ldl || throw(InvalidValueError("pivoting = $(repr(pivoting)) needs factorization = :ldl"))
    bk && fused === true &&
        throw(InvalidValueError("fused = true needs pivoting = :none or :diagonal (the fused pipeline has no " *
                                "Bunch–Kaufman pivoting)"))
    bk || diagonal || pivot_threshold === nothing ||
        throw(InvalidValueError("pivot_threshold needs pivoting = :diagonal or :bk"))
    ldl || pivot_sign === nothing || throw(InvalidValueError("pivot_sign needs factorization = :ldl"))

    d = make(ldl ? "S" : "SPD")
    T = eltype(d.A.nzval)
    T <: Real || throw(NotSupportedError("KKTSolver: complex element type $T is not supported; use DirectSolver"))
    d.nbatch == 1 ||
        throw(NotSupportedError("KKTSolver: a uniform batch ($(d.nbatch) members) is not supported; use DirectSolver"))
    # the parsed option decides whether matching is on ("none" and "default" are off); bad strings raise here
    setparam!(d, "matching_alg", matching)
    matched = d.options.matching_alg != MATCHING_NONE
    matched && !ldl &&
        throw(InvalidValueError("matching = $(repr(matching)) needs factorization = :ldl"))
    # the matching's scaling of the factored values, and the diagonal shift it alone sees
    d.options.matching_scaling = matching_scaling
    d.options.matching_diagonal_shift = _parse_tuning(Val(:matching_diagonal_shift), matching_diagonal_shift)
    backend = d.backend
    # the fused pipeline factors without pivoting or with diagonal pivoting (#167); it has the matching and the static
    # pivot replacement of the stock LDLᵀ (#194), so only Bunch–Kaufman and a backend without forward progress need
    # the stock one
    use_fused = something(fused, !bk && forward_progress(backend))
    auto = fused === nothing && use_fused
    # the stock pipeline keeps the defaults of DirectSolver for tuning = nothing: the options the fused tuning
    # replaces, put back if the automatic choice falls back to the stock pipeline (`_fall_back!`)
    stock_options = auto && tuning === nothing ? _tuned_options(d.options) : (;)
    inner = if use_fused
        # "S": pivot_type = 'N'; the pivot pairs follow the matching at every analysis (`Fused._fused_pairs!`)
        Fused._fused_solver(d, tuning)
    else
        tuning === nothing || Fused._apply_tuning!(d, Fused._resolved_tuning(tuning, backend))
        if bk
            pivot_threshold === nothing || setparam!(d, "pivot_threshold", pivot_threshold)
        elseif ldl
            setparam!(d, "pivot_type", diagonal ? 'D' : 'N')
            # 1×1 pivots consume no 2×2 pair, but the pairs of the cycles of a job-5 matching ("algo5", "algo6")
            # shape the ordering; jobs 1–4 would fall back to the value-based detection, skipped as without matching
            matched && matching_job(d.options.matching_alg) == 5 || setparam!(d, "pivot_pairs", "none")
        end
        d
    end
    # diagonal pivoting on either pipeline (the fused one: the subtrees and the narrow fronts, see FusedSolver)
    if diagonal
        use_fused && setparam!(inner, "pivot_type", 'D')
        pivot_threshold === nothing || setparam!(inner, "pivot_threshold", pivot_threshold)
    end
    ldl && pivot_sign !== nothing && setparam!(inner, "pivot_sign", pivot_sign)
    pivot_epsilon === nothing || setparam!(inner, "pivot_epsilon", pivot_epsilon)
    ir_n_steps === nothing || setparam!(inner, "ir_n_steps", ir_n_steps)
    if user_perm !== nothing
        setparam!(inner, "user_perm", user_perm)
    else
        setparam!(inner, "reordering_alg", reordering)
    end
    n = size(d, 1)
    x = similar(d.A.nzval, n)
    b = similar(d.A.nzval, n)
    INT = eltype(d.A.rowptr)
    S = auto ? Union{typeof(inner), typeof(d)} : typeof(inner)
    K = KKTSolver{T, INT, S, typeof(x)}(inner, x, b, 0, false, factorization, pivoting, auto, stock_options)
    deferred_analysis || _first_factorization!(K)
    return K
end

# the DirectSolver options `Fused._apply_tuning!` sets (reordering_alg aside, which KKTSolver sets after it)
function _tuned_options(o::Options)
    names = (Fused.TUNED_OPTION_FIELDS..., Fused.TUNED_PARAMETERS...)
    return NamedTuple{names}(map(names) do name
        value = getproperty(o, name)
        value isa AbstractArray ? copy(value) : value
    end)
end

# the automatic choice falls back to the stock pipeline: the DirectSolver the FusedSolver wraps (analyzed with the
# options of the fused pipeline, which are those of the stock one but the tuning) becomes the inner solver, with
# the DirectSolver defaults of the tuned options when the constructor had no `tuning`. Returns whether the analysis
# must be redone (it must when options were restored)
function _fall_back!(K::KKTSolver)
    d = K.inner.inner
    o = d.options
    for (name, value) in pairs(K.stock_options)
        setproperty!(o, name, value)
    end
    K.inner = d
    _log(LOG_INFO, () -> "KKTSolver: no front of width <= $(Fused.MW) for the fused solve; stock pipeline")
    return !isempty(K.stock_options)
end

# the analysis of the inner solver; with `fused = nothing` a fused analysis that finds no front of width <= 256
# falls back to the stock pipeline, for good (the later analyses are the stock pipeline's)
function _analyze_inner!(K::KKTSolver)
    inner = K.inner
    if K.auto && inner isa Fused.FusedSolver
        Fused._try_analysis!(inner) && return K
        _fall_back!(K) || return K
    end
    analyze!(K.inner, K.x, K.b; asynchronous = false)
    return K
end

# the analysis and the first factorization (a refactorization needs one), on the values the matrix holds now
function _first_factorization!(K::KKTSolver)
    _analyze_inner!(K)
    factorize!(K.inner, K.x, K.b; asynchronous = false)
    K.factorized = true
    K.info = Int(getparam(K.inner, "info"))
    return K
end

_check_factorized(K::KKTSolver, what) =
    K.factorized || throw(FactorizationError(0, "KKTSolver: $what needs a factorization; with " *
                                                "deferred_analysis = true call factorize!(K) first"))

Base.size(K::KKTSolver) = size(K.inner)
Base.size(K::KKTSolver, d::Integer) = size(K.inner, d)

function Base.show(io::IO, K::KKTSolver{T, INT}) where {T, INT}
    print(io, "KKTSolver{", T, ", ", INT, "}(n = ", size(K, 1), ", factorization = :", K.factorization,
          ", pivoting = :", K.pivoting, ", pipeline = :", pipeline(K))
    K.factorized ? print(io, ", info = ", K.info, ")") : print(io, ", not factorized)")
    return nothing
end

"""
    pipeline(K::KKTSolver) -> Symbol

`:fused` when `K` runs the fused pipeline (`K.inner` is a
[`FusedSolver`](@ref)), `:stock` when it runs the stock one (a
[`DirectSolver`](@ref)). With `fused = nothing` an analysis that finds no
front of width ≤ 256 switches `K` from `:fused` to `:stock` (see
[`KKTSolver`](@ref)).
"""
pipeline(K::KKTSolver) = K.inner isa Fused.FusedSolver ? :fused : :stock

"""
    factorize!(K::KKTSolver) -> K

Factorize the values the matrix of `K` holds now, with the analysis of the
constructor or of the last [`analyze!`](@ref analyze!(::KKTSolver)). With `deferred_analysis = true` the first call runs the analysis
(ordering, matching, 2×2 pivot pairs) on these values and then the first
factorization; the later calls refactorize with that analysis. The call returns
when the factorization is complete. A failed factorization does not throw:
`getparam(K, "info")` is then the column of the first failed pivot, and `0`
otherwise.
"""
function factorize!(K::KKTSolver)
    K.factorized || return _first_factorization!(K)
    refactorize!(K.inner, K.x, K.b; asynchronous = false)
    K.info = Int(getparam(K.inner, "info"))
    return K
end

"""
    analyze!(K::KKTSolver) -> K

Redo the analysis on the values the matrix of `K` holds now and factorize
them: the ordering (unless `user_perm` is set), the matching and its scaling,
the 2×2 pivot pairs and the symbolic factorization, then the factorization, on
either pipeline. The parameters of the constructor (`pivot_epsilon`,
`pivot_sign`, `ir_n_steps`, `tuning`, …) are kept, and the later
[`factorize!`](@ref) calls refactorize with the new analysis. Before the first
factorization (`deferred_analysis = true`) it is the first factorization. With
`fused = nothing`, a new analysis that finds no front of width ≤ 256 for the
fused solve falls back to the stock pipeline, as the first one does.

An interior-point method calls it when the analysis of an earlier matrix has
gone stale, for instance when iterative refinement rejects a solve: the
matching and the pivot pairs are decided from the values of the analysis
(MadNLP's `sds_reanalyze_on_improve`, the counterpart of cuDSS's
`analysis` phase on a factorized solver). The call returns when the
factorization is complete; as with [`factorize!`](@ref) a failed factorization
does not throw, `getparam(K, "info")` is then the column of the first failed
pivot, and `0` otherwise. If the analysis throws, the next
[`factorize!`](@ref) runs the analysis again.
"""
function analyze!(K::KKTSolver)
    K.factorized = false          # as before the first factorization until the analysis completes
    K.info = 0
    return _first_factorization!(K)
end

"""
    solve!(K::KKTSolver, xb::AbstractVector) -> xb
    solve!(K::KKTSolver, x::AbstractVector, b::AbstractVector) -> x

Solve `A x = b` with the last factorization; with one vector, `xb` holds `b` on
entry and `x` on return. The vectors are on the backend of `K`. The call
returns when the solution is complete. Before the first factorization
(`deferred_analysis = true`) it raises [`FactorizationError`](@ref).
"""
function solve!(K::KKTSolver, x::AbstractVector, b::AbstractVector)
    _check_factorized(K, "solve!")
    copyto!(K.b, b)
    solve!(K.inner, K.x, K.b)
    copyto!(x, K.x)
    KernelAbstractions.synchronize(KernelAbstractions.get_backend(K.x))
    return x
end

solve!(K::KKTSolver, xb::AbstractVector) = solve!(K, xb, xb)

"""
    inertia(K::KKTSolver) -> (npos, nzero, nneg)

The numbers of positive, zero and negative eigenvalues of the matrix `K`
factorized last, which sum to `n`: for `factorization = :ldl` from the signs of
`D` (2×2 blocks included), for `:cholesky` the number of positive pivots and
`0` negative ones. It is the inertia of the factorized matrix, so a replaced
pivot counts with the sign it was given. Valid when `getparam(K, "info")` is
`0`; before the first factorization (`deferred_analysis = true`) it raises
[`FactorizationError`](@ref).
"""
function inertia(K::KKTSolver)
    _check_factorized(K, "inertia")
    n = size(K, 1)
    npos, nneg = getparam(K.inner, "inertia")
    return (Int(npos), n - Int(npos) - Int(nneg), Int(nneg))
end

# "info" is the one of the last factorization of `K`, read once (a scalar read of device memory)
getparam(K::KKTSolver, name::AbstractString) = name == "info" ? K.info : getparam(K.inner, name)
