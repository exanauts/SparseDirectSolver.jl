# The serial simplicial LDLᵀ (src/reference/simplicial.jl) against CHOLMOD's simplicial LDLᵀ with a
# pivot bound (`dbound`), as MadNLP's ShiftedPreset runs it: on the same permuted matrix, the factors
# and the solutions must be bitwise equal. CPU only; needs Julia's CHOLMOD (GPL libraries).

using SparseArrays, LinearAlgebra, Random, Test
import SparseDirectSolver as SDS

const CHOLMOD_AVAILABLE = Base.USE_GPL_LIBS
if CHOLMOD_AVAILABLE
    const CM = SparseArrays.CHOLMOD
end

# a KKT-shaped symmetric matrix [H + diag(d1) Jᵀ; J diag(d2)], lower triangle with every diagonal entry
# stored: an indefinite H, and dual diagonal entries that are zero or tiny, so the bound is hit
function simplicial_kkt(n, m, seed; density = 0.08)
    rng = Random.MersenneTwister(seed)
    H = sprandn(rng, n, n, density)
    H = H + H'
    J = sprandn(rng, m, n, density)
    d2 = [isodd(i) ? 0.0 : -1.0e-14 * rand(rng) for i in 1:m]
    K = tril([H + spdiagm(randn(rng, n)) J'; J spdiagm(d2)])
    I, J2, V = findnz(K)
    for i in 1:(n + m)
        any((I .== i) .& (J2 .== i)) || (push!(I, i); push!(J2, i); push!(V, 0.0))
    end
    return sparse(I, J2, V, n + m, n + m)
end

# CHOLMOD's simplicial LDLᵀ of the upper triangle `U` in its natural order, no postordering, with
# `dbound`; its factor arrays in column form (D first in each column), 1-based
function cholmod_simplicial(U::SparseMatrixCSC{Float64}, dbound)
    A = CM.Sparse(U, 1)
    F = CM.@cholmod_param supernodal = CM.CHOLMOD_SIMPLICIAL begin
        CM.symbolic(A; perm = collect(1:size(U, 1)), postorder = false)
    end
    common = CM.getcommon(Int)[]
    saved = common.dbound
    common.dbound = dbound
    try
        CM.ldlt!(F, A; check = false)
    finally
        common.dbound = saved
    end
    s = unsafe_load(CM.typedpointer(F))
    n = Int(s.n)
    p = unsafe_wrap(Array, Ptr{Int}(s.p), n + 1)
    nz = unsafe_wrap(Array, Ptr{Int}(s.nz), n)
    i = unsafe_wrap(Array, Ptr{Int}(s.i), Int(s.nzmax))
    x = unsafe_wrap(Array, Ptr{Float64}(s.x), Int(s.nzmax))
    cols = [(Int.(i[(p[j] + 1):(p[j] + nz[j])]) .+ 1, x[(p[j] + 1):(p[j] + nz[j])]) for j in 1:n]
    return F, cols
end

simplicial_cols(F) = [(Int.(F.Li[F.Lp[j]:(F.Lp[j] + F.Lnz[j] - 1)]), F.Lx[F.Lp[j]:(F.Lp[j] + F.Lnz[j] - 1)]) for j in 1:F.n]

@testset "simplicial LDLᵀ" begin
    @testset "bound and inertia" begin
        # [I 0; 0 0]: the zero pivots fail without a bound and become +bound with it
        A = sparse([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1.0, 2.0, 3.0, 0.0, 0.0], 5, 5)
        F = SDS.simplicial_ldlt(A, 1:5)
        @test !SDS.simplicial_factorize!(F, nonzeros(A))
        F = SDS.simplicial_ldlt(A, 1:5; bound = 1.0e-8)
        @test SDS.simplicial_factorize!(F, nonzeros(A))
        @test SDS.simplicial_inertia(F) == (5, 0, 0)
        @test F.nbounded == 2
        # a tiny negative pivot keeps its sign
        A = sparse([1, 2], [1, 2], [1.0, -1.0e-20], 2, 2)
        F = SDS.simplicial_ldlt(A, 1:2; bound = 1.0e-8)
        SDS.simplicial_factorize!(F, nonzeros(A))
        @test SDS.simplicial_inertia(F) == (1, 0, 1)
        @test F.Lx[F.Lp[2]] == -1.0e-8
    end

    @testset "solves A" begin
        A = simplicial_kkt(60, 30, 7)
        perm = randperm(Random.MersenneTwister(3), size(A, 1))
        B = sparse(Symmetric(A + spdiagm(fill(10.0, size(A, 1))), :L))
        Al = tril(B)
        F = SDS.simplicial_ldlt(Al, perm)
        @test SDS.simplicial_factorize!(F, nonzeros(Al))
        b = randn(size(A, 1))
        @test B * SDS.simplicial_solve!(F, copy(b)) ≈ b
    end

    if CHOLMOD_AVAILABLE
        @testset "bitwise CHOLMOD, n = $(n + m), seed $s" for (n, m) in ((5, 3), (40, 20), (200, 120), (1000, 600)), s in 1:3
            A = simplicial_kkt(n, m, s)
            N = n + m
            perm = randperm(Random.MersenneTwister(s), N)
            Ap = sparse(Symmetric(A, :L))[perm, perm]
            U = triu(Ap)
            CF, ccols = cholmod_simplicial(U, 1.0e-8)
            F = SDS.simplicial_ldlt(A, perm; bound = 1.0e-8)
            @test SDS.simplicial_factorize!(F, nonzeros(A))
            @test F.nbounded > 0
            @test simplicial_cols(F) == ccols
            for t in 1:5
                b = randn(N)
                @test SDS.simplicial_solve!(F, copy(b)) == (CF \ b[perm])[invperm(perm)]
            end
            # controls: another bound, or another order, gives another factor
            G = SDS.simplicial_ldlt(A, perm; bound = 1.0e-7)
            SDS.simplicial_factorize!(G, nonzeros(A))
            @test simplicial_cols(G) != ccols
            H = SDS.simplicial_ldlt(A, reverse(perm); bound = 1.0e-8)
            SDS.simplicial_factorize!(H, nonzeros(A))
            @test simplicial_cols(H) != ccols
        end
    end
end
