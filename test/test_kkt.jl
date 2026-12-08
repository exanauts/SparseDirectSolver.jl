# KKTSolver (src/kkt.jl): the front end for the KKT systems of an interior-point method, the successor of the MadNLP
# extension's SDSSolver (removed in 0.4.0). One symmetric matrix with a fixed pattern, factorized again with new
# values written into the aliased `nzval`, one right-hand side, the inertia read after every factorization.
#
# Real element types only: KKTSolver refuses complex ones. The pipeline is the fused one (a FusedSolver) where the
# backend has forward progress between workgroups and `pivoting = :none` (CUDA, ROCm, oneAPI), else the stock one (a
# DirectSolver): the CPU backend and Metal run `:cholesky` and `:ldl` + `:none` on the stock pipeline (the extension
# refused them on the CPU, #175), and `:bk` is stock everywhere. So every testset runs on every backend.

# the pipeline `fused = nothing` selects for `pivoting = :none` on `backend`
kkt_default_pipeline(backend) = SDS.forward_progress(backend) ? :fused : :stock

# The lower triangle of A in the layout of an interior-point code, as the arguments of KKTSolver and the value
# vector the solver aliases: a vendor CSC with view 'L' on a GPU backend with vendor sparse types (MadNLP's layout),
# else (the CPU backend, Metal) the raw arrays of the host CSC on `backend`, read as an upper CSR (view 'U').
function kkt_input(backend, A::SparseMatrixCSC{T}) where {T}
    L = SparseMatrixCSC{T, Int32}(tril(A))
    types = vendor_sparse_types(backend)
    if types === nothing
        colptr, rowval, nzval = to_device(backend, L.colptr), to_device(backend, L.rowval), to_device(backend, L.nzval)
        return (colptr, rowval, nzval, 'U'), nzval
    end
    _, SpCSC, DVec = types
    csc = SpCSC{T, Int32}(DVec{Int32}(L.colptr), DVec{Int32}(L.rowval), DVec{T}(L.nzval), size(L))
    return (csc, 'L'), csc.nzVal
end

# overwrite the aliased values with those of A2 (same pattern), as an interior-point method does between iterations
kkt_set_values!(nzval, A2::SparseMatrixCSC{T}) where {T} = copyto!(nzval, SparseMatrixCSC{T, Int32}(tril(A2)).nzval)

# the relative residuals of the in-place solve!(K, xb) and of the two-vector solve!(K, x, b) on random right-hand
# sides against the full matrix A, and whether the two-vector solve left b alone
function kkt_solves(backend, K, A::SparseMatrixCSC{T}) where {T}
    n = size(A, 1)
    b1 = rand(T, n)
    xb = to_device(backend, b1)
    same = solve!(K, xb) === xb
    r1 = relres(A, to_host(xb), b1)
    b2 = rand(T, n)
    b = to_device(backend, b2)
    x = to_device(backend, zeros(T, n))
    same &= solve!(K, x, b) === x
    r2 = relres(A, to_host(x), b2)
    return (; r1, r2, same, b_kept = to_host(b) == b2)
end

@testset "constructors on $(backend_name(backend))" for backend in BACKENDS
    @testset "laplacian2d 20×20: $T" for T in eltypes_among((Float32, Float64))
        A = laplacian2d(T, 20, 20)
        n = size(A, 1)
        L = SparseMatrixCSC{T, Int32}(tril(A))
        # the raw-array method: the lower-CSC arrays read as an upper CSR, on every backend
        Kr = KKTSolver(to_device(backend, L.colptr), to_device(backend, L.rowval), to_device(backend, L.nzval), 'U')
        @test Kr isa KKTSolver{T, Int32}
        @test size(Kr) == (n, n)
        @test size(Kr, 1) == n
        @test getparam(Kr, "info") == 0
        @test SDS.inertia(Kr) == (n, 0, 0)
        rr = kkt_solves(backend, Kr, A)
        @test rr.r1 <= tol(T)
        @test rr.r2 <= tol(T)
        @test rr.same
        @test rr.b_kept
        if vendor_sparse_types(backend) !== nothing
            # MadNLP's layout: the vendor CSC of the lower triangle with view 'L' is the same matrix as its arrays
            # read as an upper CSR
            (csc, uplo), _ = kkt_input(backend, A)
            @test uplo == 'L'
            K = KKTSolver(csc, uplo)
            @test K isa KKTSolver{T, Int32}
            @test getparam(K, "info") == 0
            @test SDS.inertia(K) == (n, 0, 0)
            b = rand(T, n)
            x, xr = to_device(backend, zeros(T, n)), to_device(backend, zeros(T, n))
            solve!(K, x, to_device(backend, b))
            solve!(Kr, xr, to_device(backend, b))
            @test relres(A, to_host(x), b) <= tol(T)
            @test isapprox(to_host(x), to_host(xr); rtol = tol(T))
        end
        if backend isa CPU
            # a SparseMatrixCSC on the CPU backend, each stored triangle
            for (uplo, M) in (('L', tril(A)), ('U', triu(A)), ('F', copy(A)))
                K = KKTSolver(M, uplo)
                @test K isa KKTSolver{T}
                @test SDS.pipeline(K) === :stock
                @test getparam(K, "info") == 0
                @test SDS.inertia(K) == (n, 0, 0)
                rs = kkt_solves(backend, K, A)
                @test rs.r1 <= tol(T)
                @test rs.r2 <= tol(T)
                # the values are read in place: new values in `nonzeros(M)` reach the next factorization
                nonzeros(M) .*= 2
                factorize!(K)
                @test getparam(K, "info") == 0
                rs = kkt_solves(backend, K, 2A)
                @test rs.r1 <= tol(T)
                @test rs.r2 <= tol(T)
            end
            # spare capacity in rowval/nzval beyond nnz (a valid SparseMatrixCSC) cannot be read in place
            M = tril(A)
            push!(M.rowval, 1)
            push!(M.nzval, one(T))
            @test nnz(M) < length(nonzeros(M))
            @test_throws SDS.InvalidValueError KKTSolver(M, 'L')
            @test_throws SDS.InvalidValueError KKTSolver(M, 'L'; factorization = :ldl, deferred_analysis = true)
        end
    end
end

@testset "option validation on $(backend_name(backend))" for backend in BACKENDS
    @testset "$T" for T in eltypes_among((Float32, Float64))
        A = laplacian2d(T, 6, 6)
        args, _ = kkt_input(backend, A)
        @test_throws SDS.InvalidValueError KKTSolver(args...; factorization = :lu)
        @test_throws SDS.InvalidValueError KKTSolver(args...; factorization = :ldl, pivoting = :diag)
        # :bk needs the LDLᵀ factorization and the stock pipeline
        @test_throws SDS.InvalidValueError KKTSolver(args...; pivoting = :bk)
        @test_throws SDS.InvalidValueError KKTSolver(args...; factorization = :ldl, pivoting = :bk, fused = true)
        @test_throws SDS.InvalidValueError KKTSolver(args...; factorization = :ldl, pivot_threshold = 0.1)
        @test_throws SDS.InvalidValueError KKTSolver(args...; pivot_sign = ones(Int, size(A, 1)))
        if !SDS.forward_progress(backend)
            # the fused pipeline needs forward progress between workgroups (not the CPU backend, not Metal)
            @test_throws SDS.NotSupportedError KKTSolver(args...; fused = true)
            @test_throws SDS.NotSupportedError KKTSolver(args...; factorization = :ldl, fused = true)
        end
        # matching (#193): `:ldl` only, a matching_alg string, on the stock pipeline
        @test_throws SDS.InvalidValueError KKTSolver(args...; matching = "algo5")
        @test_throws SDS.InvalidValueError KKTSolver(args...; matching = "algo6", factorization = :cholesky)
        @test_throws SDS.InvalidValueError KKTSolver(args...; factorization = :ldl, matching = "algo9")
        @test_throws SDS.InvalidValueError KKTSolver(args...; factorization = :ldl, matching = "mc64")
        if SDS.forward_progress(backend)
            # the fused LDLᵀ has the matching and the pivot replacement of the stock one (#194): fused = true takes them
            n = size(A, 1)
            for kw in ((; matching = "algo6"), (; pivot_epsilon = 1.0e-10), (; pivot_sign = ones(Int, n)))
                Kf = KKTSolver(args...; factorization = :ldl, fused = true, kw...)
                @test SDS.pipeline(Kf) === :fused
                @test getparam(Kf, "info") == 0
            end
            # the fused Cholesky reads pivot_epsilon
            Kc = KKTSolver(args...; pivot_epsilon = 1.0e-10, fused = true)
            @test SDS.pipeline(Kc) === :fused
            @test getparam(Kc, "pivot_epsilon") == 1.0e-10
        end
        # #167: :diagonal needs :ldl and takes pivot_threshold, on the default pipeline; fused = true needs a backend
        # with forward progress
        @test_throws SDS.InvalidValueError KKTSolver(args...; pivoting = :diagonal)
        @test_throws SDS.InvalidValueError KKTSolver(args...; pivoting = :diagonal, pivot_threshold = 0.1)
        Kd = KKTSolver(args...; factorization = :ldl, pivoting = :diagonal, pivot_threshold = 0.1)
        @test SDS.pipeline(Kd) === kkt_default_pipeline(backend)
        @test getparam(Kd, "pivot_type") == 'D'
        @test getparam(Kd, "pivot_threshold") == 0.1
        @test getparam(Kd, "info") == 0
        SDS.forward_progress(backend) ||
            @test_throws SDS.NotSupportedError KKTSolver(args...; factorization = :ldl, pivoting = :diagonal, fused = true)
        # the options are checked at construction also when the analysis is deferred
        @test_throws SDS.InvalidValueError KKTSolver(args...; matching = "algo5", deferred_analysis = true)
        @test_throws SDS.InvalidValueError KKTSolver(args...; pivoting = :bk, deferred_analysis = true)
        @test_throws SDS.InvalidValueError KKTSolver(args...; pivoting = :diagonal, deferred_analysis = true)
    end
    if backend isa CPU
        # a complex element type and a uniform batch are DirectSolver's
        A = laplacian2d(Float64, 6, 6)
        @test_throws SDS.NotSupportedError KKTSolver(SparseMatrixCSC{ComplexF64}(tril(A)), 'L')
        @test_throws SDS.NotSupportedError KKTSolver(SparseMatrixCSC{ComplexF64}(tril(A)), 'L'; factorization = :ldl)
        L = SparseMatrixCSC{Float64, Int32}(tril(A))
        @test_throws SDS.NotSupportedError KKTSolver(L.colptr, L.rowval, vcat(L.nzval, L.nzval), 'U')
    end
end

@testset "pipeline selection on $(backend_name(backend))" for backend in BACKENDS
    @testset "$T" for T in eltypes_among((Float32, Float64))
        A = laplacian2d(T, 12, 12)
        n = size(A, 1)
        args, _ = kkt_input(backend, A)
        expected = kkt_default_pipeline(backend)
        Kc = KKTSolver(args...)
        Kl = KKTSolver(args...; factorization = :ldl)
        Kb = KKTSolver(args...; factorization = :ldl, pivoting = :bk)
        Kd = KKTSolver(args...; factorization = :ldl, pivoting = :diagonal)
        @test SDS.pipeline(Kc) === expected
        @test SDS.pipeline(Kl) === expected
        @test SDS.pipeline(Kb) === :stock
        @test SDS.pipeline(Kd) === expected                    # diagonal pivoting runs on both pipelines (#167)
        @test Kd.inner isa (expected === :fused ? SDS.FusedSolver : SDS.DirectSolver)
        @test getparam(Kd, "pivot_type") == 'D'
        @test getparam(Kd, "info") == 0
        @test SDS.inertia(Kd) == (n, 0, 0)
        # matching and pivot replacement of an LDLᵀ keep the default pipeline: both pipelines have them (#194)
        for kw in ((; matching = "algo5"), (; matching = "algo6"), (; pivot_epsilon = 1.0e-10),
                   (; pivot_sign = ones(Int, n)), (; matching = "algo6", pivot_epsilon = 1.0e-10))
            Ks = KKTSolver(args...; factorization = :ldl, kw...)
            @test SDS.pipeline(Ks) === expected
            @test Ks.inner isa (expected === :fused ? SDS.FusedSolver : SDS.DirectSolver)
            @test getparam(Ks, "info") == 0
            @test SDS.inertia(Ks) == (n, 0, 0)
        end
        # matching off ("none", "default") keeps the default pipeline, and :cholesky with pivot_epsilon too
        @test SDS.pipeline(KKTSolver(args...; factorization = :ldl, matching = "none")) === expected
        @test SDS.pipeline(KKTSolver(args...; factorization = :ldl, matching = "default")) === expected
        @test SDS.pipeline(KKTSolver(args...; pivot_epsilon = 1.0e-10)) === expected
        @test Kc.inner isa (expected === :fused ? SDS.FusedSolver : SDS.DirectSolver)
        @test Kb.inner isa SDS.DirectSolver
        backend isa CPU && @test expected === :stock
        if SDS.forward_progress(backend)
            # fused = false forces the stock pipeline, fused = true asks for the fused one
            for factorization in (:cholesky, :ldl)
                Ks = KKTSolver(args...; factorization, fused = false)
                @test SDS.pipeline(Ks) === :stock
                @test Ks.inner isa SDS.DirectSolver
                @test getparam(Ks, "info") == 0
                @test SDS.inertia(Ks) == (n, 0, 0)
                rs = kkt_solves(backend, Ks, A)
                @test rs.r1 <= tol(T)
                @test rs.r2 <= tol(T)
                @test SDS.pipeline(KKTSolver(args...; factorization, fused = true)) === :fused
            end
            # #167: :diagonal honours fused = false and fused = true
            for fused in (false, true)
                Ks = KKTSolver(args...; factorization = :ldl, pivoting = :diagonal, fused)
                @test SDS.pipeline(Ks) === (fused ? :fused : :stock)
                @test getparam(Ks, "pivot_type") == 'D'
                @test getparam(Ks, "info") == 0
                rs = kkt_solves(backend, Ks, A)
                @test rs.r1 <= tol(T)
                @test rs.r2 <= tol(T)
            end
        end
        for K in (Kc, Kl, Kb, Kd)
            s = sprint(show, K)
            @test occursin("KKTSolver", s)
            @test occursin("pipeline = :$(SDS.pipeline(K))", s)
        end
    end
end

@testset "factorizations on $(backend_name(backend))" for backend in BACKENDS
    @testset ":cholesky, laplacian2d 30×30: $T" for T in eltypes_among((Float32, Float64))
        A = laplacian2d(T, 30, 30)
        n = size(A, 1)
        args, nzval = kkt_input(backend, A)
        K = KKTSolver(args...)
        @test SDS.pipeline(K) === kkt_default_pipeline(backend)
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (n, 0, 0)
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
        # the next interior-point iteration: new values in place, refactorization
        A2 = 2A
        kkt_set_values!(nzval, A2)
        @test factorize!(K) === K
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (n, 0, 0)
        rs = kkt_solves(backend, K, A2)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
    end

    # the KKT matrix of #141: under nested dissection (algo4) the root front is 80 wide with pivots of both signs
    @testset ":ldl, :none, grid_kkt_matrix 40×40, $reordering: $T" for T in eltypes_among((Float32, Float64)),
                                                                        reordering in ("algo4", "algo3")
        m = 40 * 40
        A = grid_kkt_matrix(T, 40, 40, 1.0)
        args, nzval = kkt_input(backend, A)
        K = KKTSolver(args...; factorization = :ldl, pivoting = :none, reordering)
        @test SDS.pipeline(K) === kkt_default_pipeline(backend)
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (m, 0, m)
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
        A2 = grid_kkt_matrix(T, 40, 40, 0.5)
        kkt_set_values!(nzval, A2)
        factorize!(K)
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (m, 0, m)
        rs = kkt_solves(backend, K, A2)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
    end

    # (A, A2): the matrix and the values of the next interior-point iteration on the same pattern. In both the
    # inertia is the sign count of the diagonal: random_symindef is strictly diagonally dominant, grid_kkt_matrix has
    # inertia (nx·ny, 0, nx·ny) with a positive primal and a negative dual diagonal.
    @testset ":ldl, :bk, $label: $T" for T in eltypes_among((Float32, Float64)),
                                         (label, gen) in (
                                             ("grid_kkt_matrix 40×40",
                                              () -> (grid_kkt_matrix(T, 40, 40, 1.0), grid_kkt_matrix(T, 40, 40, 0.5))),
                                             ("random_symindef 400",
                                              () -> (A = random_symindef(T, 400, 0.01); (A, 2A))))
        A, A2 = gen()
        npos, nneg = count(>(0), diag(A)), count(<(0), diag(A))
        args, nzval = kkt_input(backend, A)
        K = KKTSolver(args...; factorization = :ldl, pivoting = :bk, pivot_threshold = 0.01)
        @test SDS.pipeline(K) === :stock
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (npos, 0, nneg)
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
        kkt_set_values!(nzval, A2)
        factorize!(K)
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (npos, 0, nneg)
        rs = kkt_solves(backend, K, A2)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
    end

    # #167: diagonal pivoting on every pipeline the backend runs. The scaled grid_kkt_matrix 40×40 (an 80-wide root
    # front, no ties between equal diagonals) and kkt_matrix with a weak Hessian interchange in the fronts with
    # pivot_threshold = 0.5; the inertia is (primal, 0, dual) in both. Then the next iteration's values (another
    # scaling, a congruence: the same inertia, another pivot sequence)
    @testset ":ldl, :diagonal, $label, fused = $fused: $T" for T in eltypes_among((Float32, Float64)),
                                                              (label, gen, np) in (
            ("grid_kkt_matrix 40×40, scaled",
             () -> (Dg = Diagonal(T.(1 .+ rand(3200))); sparse(Dg * grid_kkt_matrix(T, 40, 40, 1.0) * Dg)), 1600),
            ("kkt_matrix 1000+500, weak Hessian", () -> kkt_matrix(T, 1000, 500, 1.0; hessian_scale = 1.0e-2), 1000)),
                                                              fused in (SDS.forward_progress(backend) ?
                                                                        (nothing, false, true) : (nothing, false))
        Random.seed!(666)
        A = gen()
        n = size(A, 1)
        args, nzval = kkt_input(backend, A)
        K = KKTSolver(args...; factorization = :ldl, pivoting = :diagonal, pivot_threshold = 0.5, fused)
        @test SDS.pipeline(K) === (fused === nothing ? kkt_default_pipeline(backend) : fused ? :fused : :stock)
        @test getparam(K, "pivot_type") == 'D'
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (np, 0, n - np)
        @test getparam(K, "npivots") == 0
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
        @test rs.same && rs.b_kept
        piv1 = to_host(K.inner isa SDS.FusedSolver ? K.inner.inner.numeric.piv : K.inner.numeric.piv)
        @test count(g -> piv1[g] != g, 1:n) > 0                         # interchanges took place
        Dg = Diagonal(T.(1 .+ 3 .* rand(n)))
        A2 = sparse(Dg * A * Dg)
        kkt_set_values!(nzval, A2)
        factorize!(K)
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (np, 0, n - np)
        piv2 = to_host(K.inner isa SDS.FusedSolver ? K.inner.inner.numeric.piv : K.inner.numeric.piv)
        @test piv2 != piv1
        rs = kkt_solves(backend, K, A2)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
    end

    # matching (#193, #194): the LDLᵀ with the scaled symmetric matching of "algo5"/"algo6", whose cycles give the 2×2
    # pivot pairs of the ordering with every pivoting (`:none` and `:diagonal` (#167) on the default pipeline, `:bk` on
    # the stock one); then the next iteration's values, refactorized
    @testset ":ldl, matching = $matching, :$pivoting, grid_kkt_matrix 30×30: $T" for
            T in eltypes_among((Float32, Float64)), matching in ("algo5", "algo6"), pivoting in (:none, :diagonal, :bk)
        m = 30 * 30
        A = grid_kkt_matrix(T, 30, 30, 1.0)
        args, nzval = kkt_input(backend, A)
        K = KKTSolver(args...; factorization = :ldl, pivoting, matching)
        @test SDS.pipeline(K) === (pivoting === :bk ? :stock : kkt_default_pipeline(backend))
        @test getparam(K, "matching_alg") == matching
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (m, 0, m)
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
        A2 = grid_kkt_matrix(T, 30, 30, 0.5)
        kkt_set_values!(nzval, A2)
        factorize!(K)
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (m, 0, m)
        rs = kkt_solves(backend, K, A2)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
    end

    # matching jobs 1–4 have no scaling and give no 2×2 pairs: with pivoting = :none the analysis skips the
    # value-based pair detection as without matching; "algo5" keeps the pairs of its cycles
    @testset ":ldl, :none, matching = $matching, pivot_pairs: $T" for T in eltypes_among((Float32, Float64)),
                                                                     matching in ("algo1", "algo5")
        m = 30 * 30
        A = grid_kkt_matrix(T, 30, 30, 1.0)
        args, _ = kkt_input(backend, A)
        K = KKTSolver(args...; factorization = :ldl, matching)
        @test SDS.pipeline(K) === kkt_default_pipeline(backend)
        @test getparam(K, "pivot_pairs") == (matching == "algo1" ? "none" : "default")
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (m, 0, m)
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
        # :bk keeps the default pair detection with every job
        @test getparam(KKTSolver(args...; factorization = :ldl, pivoting = :bk, matching), "pivot_pairs") == "default"
    end

    # deferred analysis (#193): built on an all-zero nzval (no KKT values yet, as MadNLP builds its linear solver), the
    # first factorize! analyzes the values written since (matching and pivot pairs included), the next refactorizes
    @testset "deferred_analysis, $label: $T" for T in eltypes_among((Float32, Float64)),
                                                 (label, kw) in (("default pipeline", (;)),
                                                                 ("matching = algo6", (; matching = "algo6")),
                                                                 ("matching = algo6, :diagonal",
                                                                  (; matching = "algo6", pivoting = :diagonal)),
                                                                 ("matching = algo5, :bk", (; matching = "algo5",
                                                                                            pivoting = :bk)))
        m = 30 * 30
        A = grid_kkt_matrix(T, 30, 30, 1.0)
        args, nzval = kkt_input(backend, A)
        fill!(nzval, zero(T))
        K = KKTSolver(args...; factorization = :ldl, deferred_analysis = true, kw...)
        @test SDS.pipeline(K) === (get(kw, :pivoting, :none) === :bk ? :stock : kkt_default_pipeline(backend))
        # before the first factorization: "info" is 0, solve! and inertia raise, show prints
        @test getparam(K, "info") == 0
        @test_throws SDS.FactorizationError SDS.inertia(K)
        @test_throws SDS.FactorizationError solve!(K, to_device(backend, ones(T, 2m)))
        @test occursin("not factorized", sprint(show, K))
        kkt_set_values!(nzval, A)
        @test factorize!(K) === K
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (m, 0, m)
        @test occursin("info = 0", sprint(show, K))
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
        A2 = grid_kkt_matrix(T, 30, 30, 0.5)
        kkt_set_values!(nzval, A2)
        factorize!(K)
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (m, 0, m)
        rs = kkt_solves(backend, K, A2)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
    end

    # analyze!(K): the analysis redone on the current values (as MadNLP's binding does when its refinement rejects a
    # solve). Built on grid_kkt_matrix with δ = 100, whose dual diagonal dominates, the matching of "algo6" is (close
    # to) the identity and gives no pairs; with δ = 0 that analysis meets zero dual pivots, replaced (npivots > 0).
    # After analyze! the matching pairs each dual with a primal, as a solver built on the δ = 0 values does: the same
    # inertia, no replaced pivot, the same accuracy; the next iteration refactorizes with the new analysis
    @testset "analyze!, matching = algo6, :$pivoting, fused = $fused: $T" for T in eltypes_among((Float32, Float64)),
                                                                             (pivoting, fused) in (
                                                                                 (:none, nothing), (:none, false),
                                                                                 (:diagonal, nothing), (:diagonal, false),
                                                                                 (:bk, nothing))
        m = 30 * 30
        A1 = grid_kkt_matrix(T, 30, 30, 100.0)
        A2 = grid_kkt_matrix(T, 30, 30, 0.0)
        kw = (; factorization = :ldl, pivoting, fused, matching = "algo6", pivot_sign = vcat(fill(1, m), fill(-1, m)),
              pivot_epsilon = T == Float64 ? 1.0e-10 : 1.0e-5)
        args, nzval = kkt_input(backend, A1)
        K = KKTSolver(args...; kw...)
        expected = pivoting !== :bk && fused === nothing ? kkt_default_pipeline(backend) : :stock
        @test SDS.pipeline(K) === expected
        kkt_set_values!(nzval, A2)
        factorize!(K)
        @test getparam(K, "info") == 0
        @test getparam(K, "npivots") > 0                                # the stale matching
        @test analyze!(K) === K
        @test getparam(K, "info") == 0
        @test SDS.pipeline(K) === expected
        # the parameters of the constructor are kept
        @test getparam(K, "matching_alg") == "algo6"
        @test getparam(K, "pivot_epsilon") == kw.pivot_epsilon
        # a solver built on the same values
        args2, _ = kkt_input(backend, A2)
        F = KKTSolver(args2...; kw...)
        @test getparam(F, "info") == 0
        @test SDS.inertia(K) == SDS.inertia(F) == (m, 0, m)
        @test getparam(K, "npivots") == getparam(F, "npivots") == 0
        rs, rf = kkt_solves(backend, K, A2), kkt_solves(backend, F, A2)
        @test rs.r1 <= weak_pivot_tol(T)
        @test rs.r2 <= weak_pivot_tol(T)
        @test rs.r1 <= 2 * max(rf.r1, rf.r2, tol(T))
        # the next iteration refactorizes with the new analysis
        A3 = grid_kkt_matrix(T, 30, 30, 1.0e-8)
        kkt_set_values!(nzval, A3)
        @test factorize!(K) === K
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (m, 0, m)
        @test getparam(K, "npivots") == 0
        rs = kkt_solves(backend, K, A3)
        @test rs.r1 <= weak_pivot_tol(T)
        @test rs.r2 <= weak_pivot_tol(T)
    end

    # analyze!(K) before the first factorization (deferred_analysis = true) is the first factorization, and repeated
    # re-analyses keep ir_n_steps (the refinement workspace of each new analysis) and the Cholesky of a default solver
    @testset "analyze!, deferred_analysis, repeated, $label: $T" for T in eltypes_among((Float32, Float64)),
                                                                     (label, kw) in (
                                                                         ("cholesky", (;)),
                                                                         ("ldl, matching = algo5, ir_n_steps = 2",
                                                                          (; factorization = :ldl, matching = "algo5",
                                                                           ir_n_steps = 2)),
                                                                         ("ldl, matching = algo5, ir_n_steps = 2, stock",
                                                                          (; factorization = :ldl, matching = "algo5",
                                                                           ir_n_steps = 2, fused = false)))
        ldl = get(kw, :factorization, :cholesky) === :ldl
        A = ldl ? kkt_slack_matrix(T, 200, 100, 0.0) : laplacian2d(T, 20, 20)
        # the inertia of the factorization of a solver built on the values (replaced pivots count with their sign)
        args0, _ = kkt_input(backend, A)
        inertia = SDS.inertia(KKTSolver(args0...; kw...))
        args, nzval = kkt_input(backend, A)
        fill!(nzval, zero(T))
        K = KKTSolver(args...; deferred_analysis = true, kw...)
        @test SDS.pipeline(K) === (get(kw, :fused, nothing) === false ? :stock : kkt_default_pipeline(backend))
        @test_throws SDS.FactorizationError SDS.inertia(K)
        kkt_set_values!(nzval, A)
        @test analyze!(K) === K                                         # the first factorization
        @test getparam(K, "info") == 0
        @test occursin("info = 0", sprint(show, K))
        for _ in 1:3
            analyze!(K)
            @test getparam(K, "info") == 0
            @test SDS.inertia(K) == inertia
            rs = kkt_solves(backend, K, A)
            @test getparam(K, "ir_n_steps") == get(kw, :ir_n_steps, 0)
            @test rs.r1 <= tol(T)
            @test rs.r2 <= tol(T)
            @test rs.b_kept
        end
        factorize!(K)
        @test getparam(K, "info") == 0
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
    end

    # #200: the fused solve needs a front of width <= 256. A dense matrix has one front n wide: n = 300 has none, so
    # `fused = nothing` falls back to the stock pipeline (at the constructor's analysis, at the first factorize! of a
    # deferred analysis, at analyze!) with every keyword kept, and the tuning defaults of DirectSolver without
    # `tuning`; n = 200 stays on the default pipeline; `fused = true` raises at the analysis
    @testset "dense, n = $n, $label (#200): $T" for T in eltypes_among((Float32, Float64)), n in (200, 300),
                                                    label in ("ldl", "ldl, matching, pivot_sign, ir_n_steps",
                                                              "ldl, diagonal, matching", "ldl, user_perm",
                                                              "cholesky, algo3", "cholesky, tuning")
        ldl = startswith(label, "ldl")
        nneg = ldl ? n ÷ 3 : 0
        kw = Dict("ldl" => (; factorization = :ldl),
                  "ldl, matching, pivot_sign, ir_n_steps" =>
                      (; factorization = :ldl, matching = "algo5", pivot_sign = vcat(fill(1, n - nneg), fill(-1, nneg)),
                       pivot_epsilon = T == Float64 ? 1.0e-10 : 1.0e-5, ir_n_steps = 2),
                  "ldl, diagonal, matching" =>
                      (; factorization = :ldl, pivoting = :diagonal, pivot_threshold = 0.1, matching = "algo6",
                       pivot_sign = vcat(fill(1, n - nneg), fill(-1, nneg)), ir_n_steps = 2),
                  "ldl, user_perm" => (; factorization = :ldl, user_perm = randperm(n)),
                  "cholesky, algo3" => (; reordering = "algo3"),
                  "cholesky, tuning" => (; tuning = SDSTuning(; nd_nseps = 2)))[label]
        A = dense_sym_sparse(T, n, nneg)
        inertia = (n - nneg, 0, nneg)
        default = kkt_default_pipeline(backend)
        expected = n > 256 ? :stock : default
        function check(K, A)
            @test SDS.pipeline(K) === expected
            @test K.inner isa (expected === :fused ? SDS.FusedSolver : SDS.DirectSolver)
            @test getparam(K, "info") == 0
            @test SDS.inertia(K) == inertia
            rs = kkt_solves(backend, K, A)
            @test rs.r1 <= tol(T)
            @test rs.r2 <= tol(T)
            @test rs.b_kept
            # the keywords hold on either pipeline
            haskey(kw, :matching) && @test getparam(K, "matching_alg") == kw.matching
            haskey(kw, :pivoting) && @test getparam(K, "pivot_type") == 'D' && getparam(K, "pivot_threshold") == 0.1
            haskey(kw, :pivot_epsilon) && @test getparam(K, "pivot_epsilon") == kw.pivot_epsilon
            haskey(kw, :ir_n_steps) && @test getparam(K, "ir_n_steps") == kw.ir_n_steps
            haskey(kw, :reordering) && @test getparam(K, "reordering_alg") == kw.reordering
            haskey(kw, :tuning) && @test getparam(K, "nd_nseps") == 2
            if expected === :stock && !haskey(kw, :tuning)
                # the stock pipeline without `tuning` keeps the defaults of DirectSolver, also after the fallback
                o, o0 = K.inner.options, SDS.Options()
                @test o.amalgamation == o0.amalgamation
                @test o.regime_c_width == o0.regime_c_width
                @test o.nd_nseps == o0.nd_nseps
            end
        end
        # the constructor's analysis, then the next iteration's values
        args, nzval = kkt_input(backend, A)
        K = KKTSolver(args...; kw...)
        check(K, A)
        kkt_set_values!(nzval, 2A)
        factorize!(K)
        check(K, 2A)
        # analyze! on a built solver keeps the pipeline
        @test analyze!(K) === K
        check(K, 2A)
        # deferred analysis: the pipeline is decided at the first factorize!
        args, nzval = kkt_input(backend, A)
        fill!(nzval, zero(T))
        Kd = KKTSolver(args...; deferred_analysis = true, kw...)
        @test SDS.pipeline(Kd) === default
        kkt_set_values!(nzval, A)
        @test factorize!(Kd) === Kd
        check(Kd, A)
        kkt_set_values!(nzval, 2A)
        factorize!(Kd)
        check(Kd, 2A)
        # analyze! as the first factorization of a deferred analysis, and again
        args, nzval = kkt_input(backend, A)
        fill!(nzval, zero(T))
        Ka = KKTSolver(args...; deferred_analysis = true, kw...)
        kkt_set_values!(nzval, A)
        @test analyze!(Ka) === Ka
        check(Ka, A)
        analyze!(Ka)
        check(Ka, A)
        if SDS.forward_progress(backend)
            # fused = true: the fused pipeline or NotSupportedError, at the constructor or the first factorize!
            args, nzval = kkt_input(backend, A)
            if n > 256
                @test_throws SDS.NotSupportedError KKTSolver(args...; kw..., fused = true)
                Kf = KKTSolver(args...; kw..., fused = true, deferred_analysis = true)
                @test_throws SDS.NotSupportedError factorize!(Kf)
                @test SDS.pipeline(Kf) === :fused
            else
                @test SDS.pipeline(KKTSolver(args...; kw..., fused = true)) === :fused
            end
        end
    end

    # a failed factorization does not throw: "info" is nonzero; the regularized
    # matrix then factors
    @testset ":cholesky on an indefinite matrix: $T" for T in eltypes_among((Float32, Float64))
        n, j = 40, 17
        A = singular_block_matrix(T, n, j; stored_zero = true)
        A[j, j] = -1
        args, nzval = kkt_input(backend, A)
        K = KKTSolver(args...)
        @test getparam(K, "info") != 0
        factorize!(K)
        @test getparam(K, "info") != 0
        A[j, j] = 1
        kkt_set_values!(nzval, A)
        factorize!(K)
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (n, 0, 0)
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
    end
end

@testset "options on $(backend_name(backend))" for backend in BACKENDS
    # pivot_sign and pivot_epsilon on the no-pivot LDLᵀ: +1 for the primal, -1 for the dual rows, as an interior-point
    # method passes them; no pivot of grid_kkt_matrix is small, so the inertia is unchanged. Both pipelines replace
    # pivots (#194): `fused = nothing` keeps the default pipeline
    @testset "pivot_sign, pivot_epsilon (:ldl), fused = $fused: $T" for T in eltypes_among((Float32, Float64)),
                                                                       fused in (SDS.forward_progress(backend) ?
                                                                                 (false, nothing, true) : (false, nothing))
        m = 30 * 30
        A = grid_kkt_matrix(T, 30, 30, 1.0)
        args, _ = kkt_input(backend, A)
        K = KKTSolver(args...; factorization = :ldl, fused, pivot_sign = vcat(fill(1, m), fill(-1, m)),
                      pivot_epsilon = 1.0e-10)
        @test SDS.pipeline(K) === (fused === nothing ? kkt_default_pipeline(backend) : fused ? :fused : :stock)
        @test getparam(K, "pivot_epsilon") == 1.0e-10
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (m, 0, m)
        @test getparam(K, "npivots") == 0
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
        # a pivot_sign of the wrong length
        @test_throws SDS.InvalidValueError KKTSolver(args...; factorization = :ldl, fused, pivot_sign = fill(1, m))
    end

    # #194: the static LDLᵀ of an interior-point method with matching, pivot_epsilon and pivot_sign on every pipeline
    # the backend runs. grid_kkt_matrix with δ = 0 (no regularization: zero dual diagonal) has the inertia
    # (m, 0, m); the matching pairs each dual with a primal, so no pivot is replaced and the inertia is exact. Then
    # the next iteration's values; the deferred analysis as an interior-point method builds the solver
    @testset ":ldl, matching = algo5, pivot_epsilon, pivot_sign, fused = $fused, deferred = $deferred: $T" for
            T in eltypes_among((Float32, Float64)), deferred in (false, true),
            fused in (SDS.forward_progress(backend) ? (nothing, false, true) : (nothing, false))
        m = 30 * 30
        A = grid_kkt_matrix(T, 30, 30, 0.0)
        args, nzval = kkt_input(backend, A)
        deferred && fill!(nzval, zero(T))
        K = KKTSolver(args...; factorization = :ldl, matching = "algo5", fused, deferred_analysis = deferred,
                      pivot_epsilon = T == Float64 ? 1.0e-10 : 1.0e-5, pivot_sign = vcat(fill(1, m), fill(-1, m)))
        @test SDS.pipeline(K) === (fused === nothing ? kkt_default_pipeline(backend) : fused ? :fused : :stock)
        deferred && (kkt_set_values!(nzval, A); factorize!(K))
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (m, 0, m)
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= weak_pivot_tol(T)
        @test rs.r2 <= weak_pivot_tol(T)
        A2 = grid_kkt_matrix(T, 30, 30, 1.0e-8)
        kkt_set_values!(nzval, A2)
        factorize!(K)
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (m, 0, m)
        rs = kkt_solves(backend, K, A2)
        @test rs.r1 <= weak_pivot_tol(T)
        @test rs.r2 <= weak_pivot_tol(T)
    end

    # #194: ir_n_steps on every pipeline the backend runs. kkt_slack_matrix with δ = 0 under algo5 meets zero pivots,
    # replaced by ±pivot_epsilon (the default), which costs the unrefined solve its accuracy; refinement against the
    # caller's values restores it, on the fused pipeline as on the stock one, and both agree
    @testset ":ldl, matching = algo5, pivot replacement, ir_n_steps: $T" for T in eltypes_among((Float32, Float64))
        Random.seed!(666)
        A = kkt_slack_matrix(T, 200, 100, 0.0)
        n = size(A, 1)
        args, _ = kkt_input(backend, A)
        b = rand(T, n)
        bd = to_device(backend, b)
        xs = Dict{Any, Vector{T}}()
        for fused in (SDS.forward_progress(backend) ? (false, true) : (false,)), k in (nothing, 0, 2)
            K = KKTSolver(args...; factorization = :ldl, matching = "algo5", fused, ir_n_steps = k)
            @test SDS.pipeline(K) === (fused ? :fused : :stock)
            @test getparam(K, "info") == 0
            @test getparam(K, "npivots") > 0
            x = to_device(backend, zeros(T, n))
            solve!(K, x, bd)
            @test getparam(K, "ir_n_steps") == something(k, 0)
            xs[(fused, k)] = to_host(x)
            r = relres(A, xs[(fused, k)], b)
            something(k, 0) == 0 ? (@test r > tol(T)) : (@test r <= tol(T))
            rs = kkt_solves(backend, K, A)                              # in place and with two vectors
            something(k, 0) == 0 || @test rs.r1 <= tol(T) && rs.r2 <= tol(T) && rs.b_kept
        end
        xr = xs[(false, 2)]
        if SDS.forward_progress(backend)
            @test norm(xs[(true, 2)] - xr) / norm(xr) <= tol(T)
        end
        @test_throws SDS.InvalidValueError KKTSolver(args...; factorization = :ldl, ir_n_steps = -1)
    end

    # #167: MadNLP's configuration with diagonal pivoting (its binding's `sds_pivoting = :diagonal`): matching "algo6",
    # pivot_epsilon, pivot_sign (+1 primal, -1 slack and dual rows), two refinement steps, the analysis deferred to the
    # first factorization, on every pipeline the backend runs. kkt_slack_matrix with δ = 0: the inertia of the stock
    # pipeline, the refined solves accurate, then the next iteration's values
    @testset ":ldl, :diagonal, matching = algo6, pivot_sign, ir_n_steps = 2, deferred, fused = $fused: $T" for
            T in eltypes_among((Float32, Float64)),
            fused in (SDS.forward_progress(backend) ? (nothing, false, true) : (nothing, false))
        Random.seed!(666)
        A = kkt_slack_matrix(T, 200, 100, 0.0)
        n = size(A, 1)
        kw = (; factorization = :ldl, pivoting = :diagonal, matching = "algo6",
              pivot_epsilon = T == Float64 ? 1.0e-10 : 1.0e-5, pivot_sign = vcat(fill(1, 200), fill(-1, n - 200)),
              ir_n_steps = 2)
        # the stock pipeline's inertia on the same values
        args0, _ = kkt_input(backend, A)
        inertia = SDS.inertia(KKTSolver(args0...; kw..., fused = false))
        args, nzval = kkt_input(backend, A)
        fill!(nzval, zero(T))
        K = KKTSolver(args...; kw..., fused, deferred_analysis = true)
        @test SDS.pipeline(K) === (fused === nothing ? kkt_default_pipeline(backend) : fused ? :fused : :stock)
        kkt_set_values!(nzval, A)
        factorize!(K)
        @test getparam(K, "info") == 0
        @test getparam(K, "pivot_type") == 'D'
        @test SDS.inertia(K) == inertia
        rs = kkt_solves(backend, K, A)
        @test getparam(K, "ir_n_steps") == 2
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
        Dg = Diagonal(T.(1 .+ rand(n)))
        A2 = sparse(Dg * A * Dg)
        kkt_set_values!(nzval, A2)
        factorize!(K)
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == inertia
        rs = kkt_solves(backend, K, A2)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
    end

    @testset "reordering = \"algo3\": $T" for T in eltypes_among((Float32, Float64))
        A = laplacian2d(T, 20, 20)
        n = size(A, 1)
        args, _ = kkt_input(backend, A)
        K = KKTSolver(args...; reordering = "algo3")
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (n, 0, 0)
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
    end

    # a random user_perm (n = 100: every front stays within the 256 columns of the fused solve)
    @testset "user_perm: $T" for T in eltypes_among((Float32, Float64))
        A = laplacian2d(T, 10, 10)
        n = size(A, 1)
        args, _ = kkt_input(backend, A)
        for (factorization, pivoting) in ((:cholesky, :none), (:ldl, :bk))
            K = KKTSolver(args...; factorization, pivoting, user_perm = randperm(n))
            @test getparam(K, "info") == 0
            @test SDS.inertia(K) == (n, 0, 0)
            rs = kkt_solves(backend, K, A)
            @test rs.r1 <= tol(T)
            @test rs.r2 <= tol(T)
        end
        @test_throws SDS.InvalidValueError KKTSolver(args...; user_perm = randperm(n - 1))
    end

    # both pipelines: `fused = false` where the default is the fused one
    @testset "tuning, fused = $fused: $T" for T in eltypes_among((Float32, Float64)),
                                              fused in (SDS.forward_progress(backend) ? (nothing, false) : (nothing,))
        A = laplacian2d(T, 20, 20)
        n = size(A, 1)
        args, _ = kkt_input(backend, A)
        K = KKTSolver(args...; fused, tuning = SDSTuning(; nd_nseps = 2))
        @test SDS.pipeline(K) === (fused === false ? :stock : kkt_default_pipeline(backend))
        @test getparam(K, "nd_nseps") == 2
        @test getparam(K, "info") == 0
        @test SDS.inertia(K) == (n, 0, 0)
        rs = kkt_solves(backend, K, A)
        @test rs.r1 <= tol(T)
        @test rs.r2 <= tol(T)
    end
end

# #207: a NaN pivot is kept on every path, as CHOLMOD's dbound keeps it, and the inertia counts a pivot as positive if
# it is > 0, zero if 0 and negative otherwise, NaN included. grid_kkt_matrix 10×10 with one primal diagonal entry set
# to NaN: the NaN reaches its pivot unreplaced and propagates through the front's ancestors, `"info"` stays 0, and the
# inertia has no zero eigenvalue and counts every NaN pivot as negative. The stock kernel, the fused pipeline (the
# default on CUDA, ROCm and oneAPI) with `:none` and with `:diagonal`, and the reference.
kkt_numeric(K) = (F = K.inner; (F isa SDS.FusedSolver ? F.inner : F).numeric)

function check_nan_pivots(d, kinds, n, inertia)
    d, kinds = Array(d)[1:n], Array(kinds)[1:n]
    nan = isnan.(d)
    @test any(nan)                                                # the NaN is kept, not replaced
    @test !any(==(SDS.PIVOT_KIND_PERTURBED), kinds[nan])
    npos, nneg = count(>(0), d), count(x -> !(x > 0) && !iszero(x), d)
    @test count(nan) <= nneg                                      # every NaN pivot counted as negative
    @test inertia == (npos, 0, nneg)
    @test npos + nneg == n
end

@testset "NaN pivot on $(backend_name(backend))" for backend in BACKENDS
    @testset "$label: $T" for T in eltypes_among((Float32, Float64)),
                              (label, kw) in (("stock, :none", (; pivoting = :none, fused = false)),
                                              ("default pipeline, :none", (; pivoting = :none)),
                                              ("default pipeline, :diagonal", (; pivoting = :diagonal)))
        Random.seed!(666)
        A = grid_kkt_matrix(T, 10, 10, 1.0)
        A[37, 37] = T(NaN)
        n = size(A, 1)
        args, _ = kkt_input(backend, A)
        K = KKTSolver(args...; factorization = :ldl, pivot_epsilon = 1e-4, kw...)
        @test getparam(K, "info") == 0
        N = kkt_numeric(K)
        check_nan_pivots(N.d, N.pivot_kind, n, SDS.inertia(K))
    end
end

@testset "NaN pivot, reference: $T" for T in eltypes_among((Float32, Float64))
    A = grid_kkt_matrix(T, 10, 10, 1.0)
    A[37, 37] = T(NaN)
    n = size(A, 1)
    S, N, info, _ = reference_ldlt(A; opts = Options(pivot_type = 'N', pivot_epsilon = 1e-4))
    @test info == 0
    d = N.d[1:n]
    npos, nneg = count(>(0), d), count(x -> !(x > 0) && !iszero(x), d)
    check_nan_pivots(N.d, N.pivot_kind, n, (npos, 0, nneg))
    @test SDS.pivot_stats(N).nneg == nneg && SDS.pivot_stats(N).npos == npos
end

# the LDLᴴ branch (complex Hermitian "H") takes the same `real(dk)` rule: a NaN pivot is kept and counts as negative
@testset "NaN pivot, reference LDLᴴ: $T" for T in eltypes_among((ComplexF32, ComplexF64))
    R = real(T)
    B = grid_kkt_matrix(R, 10, 10, 1.0)
    I_, J_, V_ = findnz(B)
    A = sparse(I_, J_, [i > j ? T(v, R(0.01)) : i < j ? T(v, -R(0.01)) : T(v) for (i, j, v) in zip(I_, J_, V_)])
    @test A == A'
    A[37, 37] = T(NaN)
    n = size(A, 1)
    S, N, info, _ = reference_ldlt(A; opts = Options(pivot_type = 'N', pivot_epsilon = 1e-4))
    @test info == 0
    d, kinds = N.d[1:n], N.pivot_kind[1:n]
    nan = isnan.(d)
    @test any(nan)
    @test !any(==(SDS.PIVOT_KIND_PERTURBED), kinds[nan])
    rd = real.(d)
    npos, nneg = count(>(0), rd), count(x -> !(x > 0) && !iszero(x), rd)
    @test count(nan) <= nneg
    @test npos + nneg == n
    @test SDS.pivot_stats(N).nneg == nneg && SDS.pivot_stats(N).npos == npos
end
