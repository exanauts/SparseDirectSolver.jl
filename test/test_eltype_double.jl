# Real element types outside the BLAS floats: a double-word type of two `Float32` (`DoubleFloats.GPUDouble32`),
# the software double precision of devices without `Float64`. Such a type has no constructor from `Float64`, no
# promotion with it and no atomics, so these tests cover the three places the solver depends on them: the
# options (stored as `Float64`) reaching the kernels, the scalings of a matching, and the solve sweeps, which
# must take their atomic-free variants. Every case is compared with the `Float64` solve of the same matrix.

using DoubleFloats: GPUDouble32, Double32

const SDS_D32 = GPUDouble32
d32(x::Real) = GPUDouble32(Double32(x))
d32_matrix(A::SparseMatrixCSC{Float64}) = SparseMatrixCSC(A.m, A.n, copy(A.colptr), copy(A.rowval), d32.(A.nzval))

# the lower triangle as raw arrays on `backend`: the CSC of the lower triangle is the CSR of the upper one
function d32_input(backend, A::SparseMatrixCSC{T}) where {T}
    L = SparseMatrixCSC{T, Int32}(tril(A))
    return to_device(backend, L.colptr), to_device(backend, L.rowval), to_device(backend, L.nzval), 'U'
end

# relative residual of the device solution `x`, evaluated in Float64 on the host
d32_residual(A64, x, b64) = norm(A64 * Float64.(to_host(x)) .- b64) / norm(b64)

RUN_SHARED && @testset "double-word element type" begin
    @testset "Float64 options in the element type" begin
        from = SparseDirectSolver._from_float64
        @test from(Float64, 0.1) === 0.1
        @test from(Float32, 0.1) === 0.1f0
        @test from(Float64, 1) === 1.0
        for x in (0.1, 1.0e-13, -2.5, 1 / 3, 0.0, 1.0e30)
            y = from(SDS_D32, x)
            @test y isa SDS_D32
            @test abs(Float64(y) - x) <= 2.0^-46 * abs(x)          # two Float32 words: 48 bits
        end
        @test from(SDS_D32, d32(0.25)) === d32(0.25)
        @test isinf(from(SDS_D32, Inf)) && isinf(from(SDS_D32, 1.0e300))
        @test isnan(from(SDS_D32, NaN))
        α = (1 + sqrt(17)) / 8
        @test SparseDirectSolver._bk_alpha(Float64) === α
        @test SparseDirectSolver._bk_alpha(Float32) === Float32(α)
        @test abs(Float64(SparseDirectSolver._bk_alpha(SDS_D32)) - α) <= 2.0^-44
        @test SparseDirectSolver.default_pivot_epsilon(SDS_D32) isa Float64
        @test 0 < SparseDirectSolver.default_pivot_epsilon(SDS_D32) < 1.0e-9
    end

    # oneAPI is left out: Intel's graphics compiler (libigc) crashes the process with a segmentation fault while it
    # compiles a kernel on this element type (the generic matrix product, at the analysis; Aurora, Intel Data
    # Center GPU Max 1550, oneAPI.jl 2.11), so there is nothing a test can catch
    for backend in filter(b -> backend_name(b) != "oneAPI", BACKENDS)
        name = backend_name(backend)
        Random.seed!(666)
        A64 = random_spd(Float64, 200, 0.03)
        K64 = kkt_matrix(Float64, 150, 50, 1.0e-2)
        Z64 = kkt_slack_matrix(Float64, 120, 60, 0.0)
        fused_set = SparseDirectSolver.forward_progress(backend) ? (true, false) : (false,)

        @testset "$name: DirectSolver $structure" for (structure, M64) in (("SPD", A64), ("S", K64))
            b64 = M64 * ones(size(M64, 1))
            A = d32_matrix(M64)
            rowptr, colval, nzval, view = d32_input(backend, A)
            s = DirectSolver(rowptr, colval, nzval, structure, view)
            b = to_device(backend, d32.(b64))
            x = similar(b)
            execute!("analysis", s, x, b)
            execute!("factorization", s, x, b)
            @test getparam(s, "info") == 0
            execute!("solve", s, x, b)
            @test eltype(x) === SDS_D32
            @test d32_residual(M64, x, b64) < 1.0e-11          # far below what Float32 reaches (≈ 1e-6)
            execute!("refactorization", s, x, b)
            execute!("solve", s, x, b)
            @test d32_residual(M64, x, b64) < 1.0e-11
        end

        @testset "$name: KKTSolver :cholesky fused = $fused" for fused in fused_set
            b64 = A64 * ones(size(A64, 1))
            K = KKTSolver(d32_input(backend, d32_matrix(A64))...; fused)
            xb = to_device(backend, d32.(b64))
            factorize!(K)
            @test getparam(K, "info") == 0
            solve!(K, xb)
            @test d32_residual(A64, xb, b64) < 1.0e-11
        end

        # the regularized KKT matrix and the one with a zero (2, 2) block; `ir_n_steps = 2` on the latter, whose
        # static pivots are replaced without a matching
        @testset "$name: KKTSolver :ldl fused = $fused matching = $matching" for fused in fused_set,
                                                                              matching in ("none", "algo5", "algo6")
            for (M64, kw, bound) in ((K64, (;), 1.0e-11), (Z64, (; ir_n_steps = 2), 1.0e-9))
                b64 = M64 * ones(size(M64, 1))
                K = KKTSolver(d32_input(backend, d32_matrix(M64))...; factorization = :ldl, matching, fused, kw...)
                xb = to_device(backend, d32.(b64))
                factorize!(K)
                @test getparam(K, "info") == 0
                npos, nzero, nneg = SparseDirectSolver.inertia(K)
                @test npos + nzero + nneg == size(M64, 1)
                solve!(K, xb)
                @test d32_residual(M64, xb, b64) < bound
                # the Float64 solver of the same matrix agrees on the inertia
                K2 = KKTSolver(d32_input(backend, M64)...; factorization = :ldl, matching, fused, kw...)
                factorize!(K2)
                @test SparseDirectSolver.inertia(K2) == (npos, nzero, nneg)
            end
        end

        @testset "$name: KKTSolver :ldl pivoting = $pivoting" for pivoting in (:diagonal, :bk)
            b64 = K64 * ones(size(K64, 1))
            K = KKTSolver(d32_input(backend, d32_matrix(K64))...; factorization = :ldl, pivoting)
            xb = to_device(backend, d32.(b64))
            factorize!(K)
            @test getparam(K, "info") == 0
            solve!(K, xb)
            @test d32_residual(K64, xb, b64) < 1.0e-10
        end
    end
end
