# CPU reference simplicial LDLᵀ: a serial, up-looking (row by row) factorization in the order of a
# given permutation, the algorithm of CHOLMOD's simplicial LDLᵀ (`cholmod_rowfac`) and of Davis's
# LDL, with CHOLMOD's bound on small pivots (`dbound`): a pivot below the bound in magnitude becomes
# the bound with its own sign, zero becoming +bound, so the inertia still shows a pivot of the wrong
# sign. No pivoting, no supernodes: the order of every floating-point operation is CHOLMOD's, in the
# factorization (the row pattern from the elimination tree, as CHOLMOD's SUBTREE) and in the solve
# (`ldl_lsolve` then `ldl_dltsolve`, with CHOLMOD's chains of up to three columns), so that with
# CHOLMOD's permutation the factor and the solutions are bitwise CHOLMOD's.
#
# Independent of the multifrontal path (`Symbolic`, `Numeric`): a plain serial reference for testing
# the robustness of the other factorizations against CHOLMOD's.
#
# Storage, CHOLMOD's simplicial layout: column j of L holds D(j,j) first, then L(i,j) for i > j in
# the order the rows were computed (increasing).

"""
    SimplicialLDLT{T, Ti}

A simplicial LDLᵀ factorization of `A[perm, perm]` (see [`simplicial_ldlt`](@ref)).
"""
mutable struct SimplicialLDLT{T, Ti <: Integer}
    n::Int
    perm::Vector{Int}
    Up::Vector{Ti}           # the upper triangle of A[perm, perm], rows sorted in each column
    Ui::Vector{Ti}
    Ux::Vector{T}
    map::Vector{Int}         # Ux[q] = nonzeros(A)[map[q]]
    Lp::Vector{Ti}           # L, CHOLMOD's layout
    Li::Vector{Ti}
    Lx::Vector{T}
    Lnz::Vector{Ti}
    bound::T
    nbounded::Int            # pivots the bound replaced in the last factorization
    ok::Bool                 # the last factorization succeeded (no zero pivot without a bound)
    W::Vector{T}
    flag::Vector{Int}
    stack::Vector{Int}
end

"""
    simplicial_ldlt(A, perm; bound = 0) -> SimplicialLDLT

Analysis of the symmetric matrix of which `A` holds one triangle (upper or lower; an entry and its
mirror must not both be stored), to be factorized as `A[perm, perm]` (1-based `perm`). Factorize with
[`simplicial_factorize!`](@ref).
"""
function simplicial_ldlt(A::SparseMatrixCSC{T, Ti}, perm::AbstractVector{<:Integer}; bound = zero(real(T))) where {T, Ti}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("A is $(size(A)), not square"))
    perm = collect(Int, perm)
    iperm = invperm(perm)
    # upper triangle of A[perm, perm], each column's rows sorted (as `sparse` builds CHOLMOD's input)
    cols = [Int[] for _ in 1:n]
    srcs = [Int[] for _ in 1:n]
    for j in 1:n, c in A.colptr[j]:(A.colptr[j + 1] - 1)
        r, s = minmax(iperm[A.rowval[c]], iperm[j])
        push!(cols[s], r)
        push!(srcs[s], c)
    end
    Up = Vector{Ti}(undef, n + 1)
    Up[1] = 1
    Ui = Ti[]
    map = Int[]
    for j in 1:n
        o = sortperm(cols[j])
        append!(Ui, cols[j][o])
        append!(map, srcs[j][o])
        Up[j + 1] = length(Ui) + 1
    end
    # elimination tree and column counts of L (Davis's LDL symbolic, on the upper triangle)
    parent = zeros(Int, n)
    flag = zeros(Int, n)
    lnz = zeros(Int, n)
    for k in 1:n
        flag[k] = k
        for p in Up[k]:(Up[k + 1] - 1)
            i = Int(Ui[p])
            i < k || continue
            while flag[i] != k
                parent[i] == 0 && (parent[i] = k)
                lnz[i] += 1
                flag[i] = k
                i = parent[i]
            end
        end
    end
    Lp = Vector{Ti}(undef, n + 1)
    Lp[1] = 1
    for j in 1:n
        Lp[j + 1] = Lp[j] + 1 + lnz[j]
    end
    nzl = Int(Lp[n + 1]) - 1
    return SimplicialLDLT{T, Ti}(n, perm, Up, Ui, zeros(T, length(Ui)), map, Lp, zeros(Ti, nzl), zeros(T, nzl),
        ones(Ti, n), T(bound), 0, false, zeros(T, n), zeros(Int, n), zeros(Int, n))
end

# CHOLMOD's `cholmod_dbound`
@inline function _simplicial_bound(d::T, b::T) where {T}
    isnan(d) && return d, false
    if d >= 0
        return d < b ? (b, true) : (d, false)
    else
        return d > -b ? (-b, true) : (d, false)
    end
end

"""
    simplicial_factorize!(F, nzval) -> Bool

Numeric factorization with `nzval`, the values of the triangle given to [`simplicial_ldlt`](@ref)
(same pattern). Returns whether it succeeded: without a bound, a zero pivot ends it (as CHOLMOD's).
"""
function simplicial_factorize!(F::SimplicialLDLT{T, Ti}, nzval::AbstractVector) where {T, Ti}
    n = F.n
    Up, Ui, Ux, Lp, Li, Lx, Lnz = F.Up, F.Ui, F.Ux, F.Lp, F.Li, F.Lx, F.Lnz
    W, flag, stack = F.W, F.flag, F.stack
    @inbounds for q in eachindex(Ux)
        Ux[q] = nzval[F.map[q]]
    end
    use_bound = F.bound > 0
    F.nbounded = 0
    fill!(Lnz, one(Ti))
    fill!(flag, 0)
    ok = true
    @inbounds for k in 1:n
        top = n + 1
        flag[k] = k
        # scatter column k of the upper triangle; the pattern of row k of L, climbing the elimination
        # tree from each entry (parent(i): the first off-diagonal row of column i so far)
        for p in Up[k]:(Up[k + 1] - 1)
            i = Int(Ui[p])
            i <= k || break
            W[i] = Ux[p]
            len = 0
            while i < k && i != 0 && flag[i] < k
                len += 1
                stack[len] = i
                flag[i] = k
                i = Lnz[i] > 1 ? Int(Li[Lp[i] + 1]) : 0
            end
            while len > 0
                top -= 1
                stack[top] = stack[len]
                len -= 1
            end
        end
        # row k of L, stored by columns, and D(k,k)
        dk = W[k]
        W[k] = zero(T)
        for s in top:n
            i = stack[s]
            y = W[i]
            W[i] = zero(T)
            p = Int(Lp[i])
            pend = p + Int(Lnz[i])
            di = Lx[p]
            if iszero(di)
                lki = zero(T)
            else
                for q in (p + 1):(pend - 1)
                    W[Li[q]] -= Lx[q] * y
                end
                lki = y / di
                dk -= lki * y
            end
            Li[pend] = k
            Lx[pend] = lki
            Lnz[i] += one(Ti)
        end
        p = Int(Lp[k])
        Li[p] = k
        if use_bound
            dk, hit = _simplicial_bound(dk, F.bound)
            F.nbounded += hit
        elseif iszero(dk)
            ok = false
        end
        Lx[p] = dk
    end
    F.ok = ok
    return ok
end

"""
    simplicial_inertia(F) -> (npos, nzero, nneg)

The signs of D.
"""
function simplicial_inertia(F::SimplicialLDLT)
    pos = zer = neg = 0
    for j in 1:F.n
        d = F.Lx[F.Lp[j]]
        d > 0 ? (pos += 1) : d < 0 ? (neg += 1) : (zer += 1)
    end
    return pos, zer, neg
end

"""
    simplicial_solve!(F, b) -> b

Solve A x = b in place, `b` in the order of A: CHOLMOD's `ldl_lsolve` (unit L) then `ldl_dltsolve`
(D⁻¹ first, then Lᵀ), each taking chains of up to three columns of L together.
"""
function simplicial_solve!(F::SimplicialLDLT{T}, b::AbstractVector{T}) where {T}
    X = b[F.perm]
    _simplicial_lsolve!(F, X)
    _simplicial_dltsolve!(F, X)
    @inbounds b[F.perm] .= X
    return b
end

function _simplicial_lsolve!(F::SimplicialLDLT, X)
    Lp, Li, Lx, Lnz, n = F.Lp, F.Li, F.Lx, F.Lnz, F.n
    j = 1
    @inbounds while j <= n
        p = Int(Lp[j])
        lnz = Int(Lnz[j])
        pend = p + lnz
        if lnz < 4 || lnz != Lnz[j + 1] + 1 || Li[p + 1] != j + 1
            y = X[j]
            for q in (p + 1):(pend - 1)
                X[Li[q]] -= Lx[q] * y
            end
            j += 1
        elseif lnz != Lnz[j + 2] + 2 || Li[p + 2] != j + 2
            q = Int(Lp[j + 1])
            y0 = X[j]
            y1 = X[j + 1] - Lx[p + 1] * y0
            X[j + 1] = y1
            pp, qq = p + 2, q + 1
            while pp < pend
                X[Li[pp]] -= Lx[pp] * y0 + Lx[qq] * y1
                pp += 1
                qq += 1
            end
            j += 2
        else
            q = Int(Lp[j + 1])
            r = Int(Lp[j + 2])
            y0 = X[j]
            y1 = X[j + 1] - Lx[p + 1] * y0
            y2 = X[j + 2] - Lx[p + 2] * y0 - Lx[q + 1] * y1
            X[j + 1] = y1
            X[j + 2] = y2
            pp, qq, rr = p + 3, q + 2, r + 1
            while pp < pend
                X[Li[pp]] -= Lx[pp] * y0 + Lx[qq] * y1 + Lx[rr] * y2
                pp += 1
                qq += 1
                rr += 1
            end
            j += 3
        end
    end
    return X
end

function _simplicial_dltsolve!(F::SimplicialLDLT, X)
    Lp, Li, Lx, Lnz, n = F.Lp, F.Li, F.Lx, F.Lnz, F.n
    j = n
    @inbounds while j >= 1
        p = Int(Lp[j])
        lnz = Int(Lnz[j])
        pend = p + lnz
        if j < 5 || lnz != Lnz[j - 1] - 1 || Li[Lp[j - 1] + 1] != j     # CHOLMOD's `j < 4`, 0-based
            y = X[j] / Lx[p]
            for q in (p + 1):(pend - 1)
                y -= Lx[q] * X[Li[q]]
            end
            X[j] = y
            j -= 1
        elseif lnz != Lnz[j - 2] - 2 || Li[Lp[j - 2] + 2] != j
            q = Int(Lp[j - 1])
            t = Lx[q + 1]
            y0 = X[j] / Lx[p]
            y1 = X[j - 1] / Lx[q]
            pp, qq = p + 1, q + 2
            while pp < pend
                i = Li[pp]
                y0 -= Lx[pp] * X[i]
                y1 -= Lx[qq] * X[i]
                pp += 1
                qq += 1
            end
            y1 -= t * y0
            X[j] = y0
            X[j - 1] = y1
            j -= 2
        else
            q = Int(Lp[j - 1])
            r = Int(Lp[j - 2])
            t0, t1, t2 = Lx[q + 1], Lx[r + 1], Lx[r + 2]
            y0 = X[j] / Lx[p]
            y1 = X[j - 1] / Lx[q]
            y2 = X[j - 2] / Lx[r]
            pp, qq, rr = p + 1, q + 2, r + 3
            while pp < pend
                i = Li[pp]
                y0 -= Lx[pp] * X[i]
                y1 -= Lx[qq] * X[i]
                y2 -= Lx[rr] * X[i]
                pp += 1
                qq += 1
                rr += 1
            end
            y1 -= t0 * y0
            y2 -= t2 * y0 + t1 * y1
            X[j - 2] = y2
            X[j - 1] = y1
            X[j] = y0
            j -= 3
        end
    end
    return X
end
