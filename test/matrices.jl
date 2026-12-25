# Matrix generators shared by every test file (TASKS.md "Shared test conventions").
#
# Every generator returns a `SparseMatrixCSC{T,Int}` (the doc examples return
# NamedTuples holding them). Symmetric generators return exactly symmetric
# (real) or exactly Hermitian (complex) matrices. Random generators draw from
# `rng` (default: the global RNG, which the test runner seeds with 666). The
# methods without a `T` argument use `Float64`.

using LinearAlgebra
using Random
using SparseArrays

# tridiag(-1, 2, -1): 1-D Laplacian with Dirichlet boundary conditions.
function _laplacian1d(::Type{T}, n::Integer) where {T}
    return spdiagm(-1 => fill(-one(T), n - 1), 0 => fill(T(2), n), 1 => fill(-one(T), n - 1))
end

_speye(::Type{T}, n::Integer) where {T} = sparse(one(T) * I, n, n)

# Sum of |a_ij| over the stored entries of each row.
function _row_abs_sums(A::SparseMatrixCSC)
    r = zeros(real(eltype(A)), size(A, 1))
    rows = rowvals(A)
    vals = nonzeros(A)
    for j in axes(A, 2), k in nzrange(A, j)
        r[rows[k]] += abs(vals[k])
    end
    return r
end

# A without its diagonal entries (structurally removed).
_offdiag(A::SparseMatrixCSC) = dropzeros!(A - spdiagm(0 => diag(A)))

"""
    laplacian2d(T, nx, ny)

5-point Laplacian on an `nx × ny` grid with Dirichlet boundary conditions
(SPD, `n = nx·ny`, natural row-major grid numbering).
"""
function laplacian2d(::Type{T}, nx::Integer, ny::Integer) where {T}
    return kron(_speye(T, ny), _laplacian1d(T, nx)) + kron(_laplacian1d(T, ny), _speye(T, nx))
end
laplacian2d(nx::Integer, ny::Integer) = laplacian2d(Float64, nx, ny)

"""
    laplacian3d(T, nx, ny, nz)

7-point Laplacian on an `nx × ny × nz` grid with Dirichlet boundary conditions (SPD).
"""
function laplacian3d(::Type{T}, nx::Integer, ny::Integer, nz::Integer) where {T}
    Ix, Iy, Iz = _speye(T, nx), _speye(T, ny), _speye(T, nz)
    Lx, Ly, Lz = _laplacian1d(T, nx), _laplacian1d(T, ny), _laplacian1d(T, nz)
    return kron(Iz, kron(Iy, Lx)) + kron(Iz, kron(Ly, Ix)) + kron(Lz, kron(Iy, Ix))
end
laplacian3d(nx::Integer, ny::Integer, nz::Integer) = laplacian3d(Float64, nx, ny, nz)

"""
    random_spd(T, n, density; rng)

`B Bᴴ + n I` with `B = sprand(T, n, n, density)`: symmetric positive definite
for real `T`, Hermitian positive definite for complex `T`.
"""
function random_spd(::Type{T}, n::Integer, density::Real; rng::AbstractRNG = Random.default_rng()) where {T}
    B = sprand(rng, T, n, n, density)
    A = B * B' + n * I
    return (A + A') / 2  # exact symmetry; the sparse product may round (i,j) and (j,i) differently
end
random_spd(n::Integer, density::Real; kwargs...) = random_spd(Float64, n, density; kwargs...)

"""
    random_pattern_csr(n, density, view) -> (rowptr, colval)

The `Vector{Int}` CSR pattern (one-based) of the stored triangle of
`random_spd(Float64, n, density)` for matrix view `view` (`'U'`: upper,
otherwise lower), the input of the symbolic map kernels (`src/symbolic/device.jl`).
"""
function random_pattern_csr(n::Integer, density::Real, view)
    A = random_spd(Float64, n, density)
    T = view == 'U' ? triu(A) : tril(A)
    C = SparseDirectSolver.CSR(SparseMatrixCSC{Float64, Int}(T))
    return (Vector{Int}(C.rowptr), Vector{Int}(C.colval))
end

"""
    badly_scaled_spd(T, n, density; exponent = 4, rng)

`D A D` with `A = random_spd(T, n, density)` and `D` diagonal with entries
`10^(±exponent)` (random signs): symmetric (Hermitian) positive definite, row
`i` scaled by `dᵢ` on top of the column scaling, so the entries span
`10^(±2 exponent)` relative to `A` (the default: rows scaled by up to `10^(±8)`).
"""
function badly_scaled_spd(::Type{T}, n::Integer, density::Real; exponent::Real = 4,
                          rng::AbstractRNG = Random.default_rng()) where {T}
    A = random_spd(T, n, density; rng)
    D = Diagonal([real(T)(10)^(exponent * rand(rng, (-1, 1))) for _ in 1:n])
    S = D * A * D
    return (S + S') / 2
end

"""
    random_hpd(T, n, density; rng)

Hermitian positive definite `B Bᴴ + n I` for complex `T`.
"""
function random_hpd(::Type{T}, n::Integer, density::Real; kwargs...) where {T <: Complex}
    return random_spd(T, n, density; kwargs...)
end
random_hpd(n::Integer, density::Real; kwargs...) = random_hpd(ComplexF64, n, density; kwargs...)

"""
    random_symindef(T, n, density; hermitian = true, rng)

Symmetric (real `T`) or Hermitian (complex `T`, `hermitian = true`) indefinite
matrix: random off-diagonal part `B + Bᴴ` plus a diagonal `dᵢ = ±(rᵢ + 1)`,
where `rᵢ` is the off-diagonal absolute row sum and the signs alternate in a
random order. By Gershgorin, every eigenvalue satisfies `|λ| ≥ 1` and the
inertia is `(count(d .> 0), count(d .< 0))`: nonsingular, both signs present
for `n ≥ 2`, condition number `≤ 2 max(r) + 1`. With `hermitian = false` and
complex `T` the result is complex symmetric (`B + Bᵀ`) instead.
"""
function random_symindef(::Type{T}, n::Integer, density::Real; hermitian::Bool = true,
                         rng::AbstractRNG = Random.default_rng()) where {T}
    B = sprand(rng, T, n, n, density)
    S = _offdiag(hermitian ? B + B' : B + transpose(B))
    r = _row_abs_sums(S)
    signs = shuffle(rng, [isodd(i) ? 1 : -1 for i in 1:n])
    return S + spdiagm(0 => T[signs[i] * (r[i] + 1) for i in 1:n])
end
random_symindef(n::Integer, density::Real; kwargs...) = random_symindef(Float64, n, density; kwargs...)

"""
    kkt_matrix(T, nh, nj, δ; hessian = :spd, hessian_scale = 1, density_h, density_j, rng)

KKT matrix `[H Jᴴ; J -δI]` of size `nh + nj` (`nj ≤ nh`). `H` is
`random_spd(T, nh, density_h)` (`hessian = :spd`) or
`random_symindef(T, nh, density_h)` (`hessian = :indefinite`). `J` has full row
rank (its first `nj` columns are row diagonally dominant). The `-δI` block is
always stored, also for `δ = 0`, as in MadNLP's KKT systems. With
`hessian = :spd` and `δ ≥ 0` the inertia is `(nh, nj, 0)`. `H` is multiplied
by `hessian_scale` (a small value makes 1×1 pivots on the primal diagonal
unacceptable next to `J`, so Bunch–Kaufman needs 2×2 pivots).
"""
function kkt_matrix(::Type{T}, nh::Integer, nj::Integer, δ::Real; hessian::Symbol = :spd, hessian_scale::Real = 1,
                    density_h::Real = min(1.0, 5 / nh), density_j::Real = min(1.0, 3 / nh),
                    rng::AbstractRNG = Random.default_rng()) where {T}
    nj <= nh || throw(ArgumentError("kkt_matrix needs nj ≤ nh for a full-row-rank J"))
    H = if hessian === :spd
        random_spd(T, nh, density_h; rng)
    elseif hessian === :indefinite
        random_symindef(T, nh, density_h; rng)
    else
        throw(ArgumentError("hessian must be :spd or :indefinite"))
    end
    R = sprand(rng, T, nj, nh, density_j)
    J = R + spdiagm(nj, nh, 0 => T.(_row_abs_sums(R) .+ 1))
    D = sparse(1:nj, 1:nj, fill(T(-δ), nj), nj, nj)
    return [T(hessian_scale) * H J'; J D]
end
kkt_matrix(nh::Integer, nj::Integer, δ::Real; kwargs...) = kkt_matrix(Float64, nh, nj, δ; kwargs...)

"""
    kkt_slack_matrix(T, nh, ns, δ; hessian = :indefinite, rng)

MadNLP-style K2 matrix with inequality slacks, `n = nh + 2ns`:

    [H 0 Jᵀ; 0 Σ −I; J −I −δI]

`H` and `J` (`ns × nh`, `ns ≤ nh`, full row rank) as in [`kkt_matrix`](@ref),
`Σ` diagonal with zeros on the odd slacks (no barrier term) and `1 + rand` on
the even ones. Zero-diagonal rows are of two kinds: duals (with `δ = 0`) and
the odd slacks, whose only off-diagonal entry is `−1` to their dual (a
`[0 −1; −1 0]` 2×2 pivot). Under a fill-reducing ordering many duals get
updates from earlier columns and are no elimination-tree leaves.
"""
function kkt_slack_matrix(::Type{T}, nh::Integer, ns::Integer, δ::Real; hessian::Symbol = :indefinite,
                          rng::AbstractRNG = Random.default_rng()) where {T}
    K = kkt_matrix(T, nh, ns, 0.0; hessian, rng)
    H, J = K[1:nh, 1:nh], K[(nh + 1):(nh + ns), 1:nh]
    σ = [isodd(i) ? zero(real(T)) : 1 + rand(rng, real(T)) for i in 1:ns]
    Z = spzeros(T, nh, ns)
    Is = sparse(one(T) * I, ns, ns)
    return [H Z J'; Z' spdiagm(0 => T.(σ)) -Is; J -Is sparse(1:ns, 1:ns, fill(T(-δ), ns), ns, ns)]
end

"""
    kkt_interleaved_perm(nh, nj) -> Vector{Int}

A KKT-aware ordering of `kkt_matrix(T, nh, nj, δ)` (a `user_perm`):
primal `i` followed by its dual `nh + i` for `i ≤ nj` (the dominant entry
`J[i, i]` couples them), then the remaining primal rows. Each dual row lands in
the same supernode as its partner, so in-front pivoting can pair them in a 2×2
block instead of eliminating a (near-)zero dual pivot on its own.
"""
kkt_interleaved_perm(nh::Integer, nj::Integer) = vcat([[i, nh + i] for i in 1:nj]..., (nj + 1):nh)

"""
    kkt_forest_matrix(T; rng)

Block-diagonal `[K₁ 0; 0 K₂]`, `n = 1950`, of two [`kkt_matrix`](@ref)
systems with weak Hessians next to `J`, so in-front pivoting interchanges rows
(issue #167): `K₁ = kkt_matrix(T, 300, 150, 0; density_h = 0.05, hessian_scale = 1e-4)`,
whose dense Hessian gives a root front wider than 256, and the well-conditioned
`K₂ = kkt_matrix(T, 1000, 500, 1.0)`, whose deeper elimination tree has
regime-A subtrees and narrow fronts in the schedule steps after `K₁`'s wide
root (the plan entries a fused solve runs after its first dependency-counter
segment). With `pivot_threshold = 0.5` the interchanges reach every kind of
front (subtrees, narrow fronts before and after the wide one, the wide front).
"""
kkt_forest_matrix(::Type{T}; rng::AbstractRNG = Random.default_rng()) where {T} =
    blockdiag(kkt_matrix(T, 300, 150, 0; density_h = 0.05, hessian_scale = 1e-4, rng),
              kkt_matrix(T, 1000, 500, 1.0; rng))

"""
    grid_kkt_matrix(T, nx, ny, δ)

Saddle-point matrix of a PDE-constrained problem on an `nx × ny` grid
(issue #141), `n = 2 nx ny`:

    [L + I   L ; L   −δI]      L = laplacian2d(T, nx, ny)

primal rows `1:nx·ny`, dual rows after them. The primal block is SPD and the
dual Schur complement `−δI − L (L + I)⁻¹ L` negative definite, so the inertia is
exactly `(nx·ny, 0, nx·ny)` and the matrix factors without pivoting. Under
nested dissection the separators of the grid hold primal and dual rows
together: for `nx = ny ≥ 40` the root front is wider than 64 columns and its
pivots take both signs (the wide fronts a no-pivot LDLᵀ must not hand to a
Cholesky kernel).
"""
function grid_kkt_matrix(::Type{T}, nx::Integer, ny::Integer, δ::Real) where {T}
    L = laplacian2d(T, nx, ny)
    m = size(L, 1)
    return [L + _speye(T, m) L; L sparse(1:m, 1:m, fill(T(-δ), m), m, m)]
end
grid_kkt_matrix(nx::Integer, ny::Integer, δ::Real) = grid_kkt_matrix(Float64, nx, ny, δ)

# orderings of the MadNLP-style loops on kkt_matrix(T, 200, 100, 0; hessian = :indefinite) (T14, T15)
const MADNLP_ORDERINGS = (("default ordering", Options()),
                          ("default ordering, pivot_pairs = all", Options(pivot_pairs = "all")),
                          ("interleaved", Options(user_perm = kkt_interleaved_perm(200, 100))))

"""
    random_general(T, n, density; rng)

Unsymmetric, row diagonally dominant matrix `B + diag(r + 1)` (`r`: absolute
row sums of the off-diagonal part of `B = sprand(T, n, n, density)`), so
`‖A⁻¹‖∞ ≤ 1`.
"""
function random_general(::Type{T}, n::Integer, density::Real; rng::AbstractRNG = Random.default_rng()) where {T}
    B = _offdiag(sprand(rng, T, n, n, density))
    return B + spdiagm(0 => T.(_row_abs_sums(B) .+ 1))
end
random_general(n::Integer, density::Real; kwargs...) = random_general(Float64, n, density; kwargs...)

"""
    badly_scaled_general(T, n, density; exponent = 1, rng)

`Dr G[p, :] Dc` with `G = random_general(T, n, density)` (row diagonally
dominant), a random row permutation `p` and diagonal `Dr`, `Dc` with entries
`10^k`, `k` uniform in `-exponent:exponent`: unsymmetric and badly scaled, its
diagonal mostly structurally zero, so LU without matching perturbs pivots; the
matching (T21) recovers the dominant diagonal of `G` (the column permutation
`p⁻¹`) and the scalings undo `Dr`, `Dc`.
"""
function badly_scaled_general(::Type{T}, n::Integer, density::Real; exponent::Integer = 1,
                              rng::AbstractRNG = Random.default_rng()) where {T}
    G = random_general(T, n, density; rng)
    p = randperm(rng, n)
    Dr = Diagonal([real(T)(10)^rand(rng, -exponent:exponent) for _ in 1:n])
    Dc = Diagonal([real(T)(10)^rand(rng, -exponent:exponent) for _ in 1:n])
    return sparse(Dr * G[p, :] * Dc)
end

"""
    weak_diagonal_general(T, n, density; every = 5, scale = 0.1, rng)

[`random_general`](@ref) with every `every`-th diagonal entry multiplied by
`scale`: those rows are no longer diagonally dominant, so the in-front row
pivoting of LU (T19) interchanges rows where the fully-summed block allows it.
"""
function weak_diagonal_general(::Type{T}, n::Integer, density::Real; every::Integer = 5, scale::Real = 0.1,
                               rng::AbstractRNG = Random.default_rng()) where {T}
    A = random_general(T, n, density; rng)
    for i in 1:every:n
        A[i, i] *= scale
    end
    return A
end

"""
    singular_block_matrix(T, n, j; stored_zero = false)

Symmetric (Hermitian for complex `T`) `n × n` matrix whose row and column `j`
are zero: an SPD pentadiagonal matrix (diagonal 6, couplings of modulus ≤ 1)
on the other `n - 1` indices, and a structurally zero pivot at `j` (stored as
an explicit zero when `stored_zero = true`). Any elimination order meets a zero
pivot at column `j`, so Cholesky reports `info = j` under `pivot_epsilon = 0`
(the default epsilon statically perturbs a zero pivot, #127) and LDLᵀ must
perturb that pivot; `b = A x` is a consistent right-hand side. Setting `A[j, j]` to a
positive value makes the matrix SPD, a negative value makes Cholesky fail at `j`.
"""
function singular_block_matrix(::Type{T}, n::Integer, j::Integer; stored_zero::Bool = false) where {T}
    1 <= j <= n || throw(ArgumentError("j must be in 1:n"))
    idx = [1:(j - 1); (j + 1):n]
    c1 = -one(T)
    c2 = T <: Complex ? T(-0.5 + 0.5im) : T(-0.5)
    rows, cols, vals = Int[], Int[], T[]
    for p in eachindex(idx)
        push!(rows, idx[p]); push!(cols, idx[p]); push!(vals, T(6))
        for (off, c) in ((1, c1), (2, c2))
            p + off <= length(idx) || continue
            push!(rows, idx[p + off]); push!(cols, idx[p]); push!(vals, c)
            push!(rows, idx[p]); push!(cols, idx[p + off]); push!(vals, conj(c))
        end
    end
    if stored_zero
        push!(rows, j); push!(cols, j); push!(vals, zero(T))
    end
    return sparse(rows, cols, vals, n, n)
end
singular_block_matrix(n::Integer, j::Integer; kwargs...) = singular_block_matrix(Float64, n, j; kwargs...)

# --- examples from ../CUDSS.jl/docs/src ------------------------------------------

"""
    schur_example_lu(T)

The 5×5 "Schur complement -- LU" example of the CUDSS.jl docs, as a NamedTuple:
`A` (general), `b` (with solution `x = ones`), `schur_indices` (`[0,0,1,1,1]`),
`S = A₂₂ − A₂₁ A₁₁⁻¹ A₁₂` (dense) and `x`.
"""
function schur_example_lu(::Type{T}) where {T}
    rows = [1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5]
    cols = [1, 3, 5, 2, 4, 2, 3, 1, 4, 5, 4, 5]
    vals = T[4, 1, 2, 5, 3, 6, 8, 7, 9, 1, 1, 10]
    A = sparse(rows, cols, vals, 5, 5)
    b = T[7, 8, 14, 17, 11]
    S = T[8 -3.6 0; -1.75 9 -2.5; 0 1 10]
    return (A = A, b = b, schur_indices = [0, 0, 1, 1, 1], S = S, x = ones(T, 5))
end

"""
    schur_example_ldlt(T)

The 5×5 "Schur complement -- LDLᵀ and LDLᴴ" example of the CUDSS.jl docs: `A`
(full symmetric matrix; the docs pass `tril(A)` with view `'L'`), `b` (solution
`ones`), `schur_indices = [1,1,0,0,0]`, `S = A₁₁ − A₁₂ A₂₂⁻¹ A₂₁ = [1 2; 2 -4]`, `x`.
"""
function schur_example_ldlt(::Type{T}) where {T}
    rows = [1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5]
    cols = [1, 3, 5, 2, 4, 1, 3, 2, 4, 5, 1, 4, 5]
    vals = T[4, 1, 2, 2, 3, 1, 3, 3, 2, 1, 2, 1, 2]
    A = sparse(rows, cols, vals, 5, 5)
    b = T[7, 5, 4, 6, 5]
    S = T[1 2; 2 -4]
    return (A = A, b = b, schur_indices = [1, 1, 0, 0, 0], S = S, x = ones(T, 5))
end

"""
    schur_example_cholesky(T)

The 5×5 "Schur complement -- LLᵀ and LLᴴ" example of the CUDSS.jl docs: `A`
(full SPD matrix; the docs pass `triu(A)` with view `'U'`), `b` (solution
`ones`), `schur_indices = [1,1,0,0,0]`, `S = A₁₁ − A₁₂ A₂₂⁻¹ A₂₁ = [2 1; 1 2]`, `x`.
"""
function schur_example_cholesky(::Type{T}) where {T}
    rows = [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5]
    cols = [1, 2, 3, 1, 2, 4, 1, 3, 2, 4, 5]
    vals = T[2.5, 1, 1, 1, 2.5, 1, 1, 2, 1, 2, 2]
    A = sparse(rows, cols, vals, 5, 5)
    b = T[4.5, 4.5, 3, 3, 2]
    S = T[2 1; 1 2]
    return (A = A, b = b, schur_indices = [1, 1, 0, 0, 0], S = S, x = ones(T, 5))
end

"""
    ubatch_example(T)

The 3×3 uniform-batch example of the CUDSS.jl docs,
`A(λ) = [1+λ 0 3; 4 5+λ 0; 2 6 2+λ]` for `λ ∈ Λ = (1, 10, -20)`, as a NamedTuple:
`A` (vector of the three matrices), the shared 1-based CSR pattern `rowptr`,
`colval`, the strided values `nzval` (length `3·7`), the strided right-hand
side `b = 1:9`, `Λ`, `n = 3` and `nbatch = 3`.
"""
function ubatch_example(::Type{T}) where {T}
    Λ = (1, 10, -20)
    rowptr = [1, 3, 5, 8]
    colval = [1, 3, 1, 2, 1, 2, 3]
    nzval = T[v for λ in Λ for v in (1 + λ, 3, 4, 5 + λ, 2, 6, 2 + λ)]
    A = [sparse(T[1+λ 0 3; 4 5+λ 0; 2 6 2+λ]) for λ in Λ]
    b = T.(collect(1:9))
    return (A = A, rowptr = rowptr, colval = colval, nzval = nzval, b = b, Λ = Λ, n = 3, nbatch = 3)
end

"""
    batch_members(A, nb; rng) -> Vector{SparseMatrixCSC}

`nb` matrices with the sparsity pattern of `A` (a uniform batch, T17): member
1 is `A`, member `k > 1` is the congruence `Dₖ A Dₖ` with a random positive
diagonal `Dₖ` (entries in `[1/2, 2]`), so every member keeps the structure of
`A` (SPD/HPD, symmetric or Hermitian indefinite with the inertia of `A`,
complex symmetric).
"""
function batch_members(A::SparseMatrixCSC{T}, nb::Integer; rng::AbstractRNG = Random.default_rng()) where {T}
    members = [copy(A)]
    for _ in 2:nb
        D = Diagonal(real(T)(0.5) .+ real(T)(1.5) .* rand(rng, real(T), size(A, 1)))
        push!(members, sparse(D * A * D))
    end
    return members
end

"""
    gaussian_blocks(T, w, m; coupling = :chain)

SPD matrix of `m` diagonal blocks of size `w`, each twice the Gaussian kernel
`exp(-(i-j)²/w)` plus a small multiple of the identity, whose Cholesky factor
is ill-conditioned. `coupling = :chain` couples each block to the next one,
`:arrow` every block to the last one.
"""
function gaussian_blocks(::Type{T}, w::Integer, m::Integer; coupling::Symbol = :chain) where {T}
    B = T[exp(-abs2(i - j) / w) for i in 1:w, j in 1:w] + (T === Float64 ? T(1e-12) : T(1e-4)) * I
    C = spdiagm(0 => fill(T(2), m))
    for k in 1:(m - 1)
        j = coupling === :chain ? k + 1 : m
        C[k, j] = C[j, k] = coupling === :chain ? T(-0.5) : T(-1 / sqrt(m))
    end
    return kron(C, sparse(B))
end

# ---------------------------------------------------------------------------
# dense generators (T03)

"""
    dense_hpd(T, n; rng)

Dense Hermitian (real: symmetric) positive definite `n × n` matrix `G Gᴴ + n I`
with `G` standard normal; exactly Hermitian with a real diagonal.
"""
function dense_hpd(::Type{T}, n::Integer; rng::AbstractRNG = Random.default_rng()) where {T}
    G = randn(rng, T, n, n)
    return Matrix{T}(Hermitian(G * G' + n * I))
end

"""
    dense_sym_sparse(T, n, nneg = 0; rng)

Real symmetric `n × n` matrix with every entry stored, as a `SparseMatrixCSC`:
`B + Bᵀ + 2n D` with `B` standard normal and `D` diagonal, `+1` on the first
`n - nneg` and `-1` on the last `nneg` rows (#200: a matrix whose one front is
`n` wide). Strictly diagonally dominant with high probability (the absolute
row sums of `B + Bᵀ` are about `1.13 n`), so its inertia is
`(n - nneg, 0, nneg)` and an LDLᵀ without pivoting is stable.
"""
function dense_sym_sparse(::Type{T}, n::Integer, nneg::Integer = 0;
                          rng::AbstractRNG = Random.default_rng()) where {T <: Real}
    B = randn(rng, T, n, n)
    d = T(2n) .* vcat(ones(T, n - nneg), -ones(T, nneg))
    return sparse(B + B' + Diagonal(d))
end

"""
    dense_triangular(T, n; uplo = :L, unit = false, rng)

Well-conditioned dense triangular `n × n` matrix (the other triangle is random
garbage that a triangular solve must ignore): off-diagonal entries standard
normal scaled by `1/n`, diagonal in `[1, 2]` (`unit = true`: the stored
diagonal is random too and must be ignored).
"""
function dense_triangular(::Type{T}, n::Integer; uplo::Symbol = :L, unit::Bool = false,
                          rng::AbstractRNG = Random.default_rng()) where {T}
    A = randn(rng, T, n, n) ./ n
    tri = uplo === :L ? tril(A, -1) : triu(A, 1)
    garbage = uplo === :L ? triu(randn(rng, T, n, n), 1) : tril(randn(rng, T, n, n), -1)
    d = unit ? randn(rng, T, n) : one(T) .+ rand(rng, real(T), n)
    return tri + garbage + Diagonal(d)
end
