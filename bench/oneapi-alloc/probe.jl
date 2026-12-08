# Host allocation of one fused refactorize!+solve! cycle on oneAPI, attributed by call site
# (temporary probe for the Aurora budget failure at test/test_fused.jl:383/463).
using Test, Random, LinearAlgebra, SparseArrays, KernelAbstractions, Aqua, Krylov, Profile
using SparseDirectSolver
using SparseDirectSolver: update!
const SDS = SparseDirectSolver
const SDS_TEST_PART = Ref{Any}(nothing)
const TD = joinpath(@__DIR__, "..", "..", "test")
include(joinpath(TD, "backends.jl")); include(joinpath(TD, "utils.jl")); include(joinpath(TD, "matrices.jl"))
using oneAPI
println("oneAPI ", pkgversion(oneAPI), "  GPUCompiler ", pkgversion(oneAPI.GPUCompiler), "  device ", oneAPI.device())
const backend = oneAPIBackend()
fused_matrix(A) = api_matrix(backend, tril(A), Int32)
fused_values(A) = host_csr_arrays(tril(A), Int32)[3]
cycle(F, x, b) = (refactorize!(F); solve!(F, x, b))

function sites(F, x, b)
    cycle(F, x, b)
    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate = 1 cycle(F, x, b)
    r = Profile.Allocs.fetch()
    agg = Dict{String, Tuple{Int, Int}}()
    for a in r.allocs
        fr = a.stacktrace
        i = findfirst(f -> !f.from_c && endswith(string(f.file), ".jl") &&
                           !occursin(r"(^|/)(boot|array|essentials|tuple|ntuple|abstractarray|namedtuple|reflection|genericmemory|dict|abstractdict|refpointer|pointer|subarray|range)\.jl$", string(f.file)), fr)
        key = i === nothing ? "?" : string(fr[i].func, " @ ", basename(string(fr[i].file)), ":", fr[i].line,
                                           "  <- ", (i < length(fr) ? string(fr[i + 1].func, " @ ", basename(string(fr[i + 1].file)), ":", fr[i + 1].line) : ""))
        n, s = get(agg, key, (0, 0))
        agg[key] = (n + 1, s + a.size)
    end
    tot = sum(a.size for a in r.allocs; init = 0)
    println("  profiled total ", tot, " B in ", length(r.allocs), " allocations; top sites:")
    for (k, (n, s)) in first(sort!(collect(agg); by = p -> -p[2][2]), 25)
        println("    ", lpad(s, 8), " B ", lpad(n, 5), "x  ", k)
    end
end

function report(label, F, x, b)
    cycle(F, x, b)
    bytes = @allocated cycle(F, x, b)
    println(label, ": @allocated cycle = ", bytes, " B (budget 114688)")
    sites(F, x, b)
end

for T in (Float32, Float64)
    Random.seed!(666)
    A = grid_kkt_matrix(T, 30, 30, 1.0); n = size(A, 1)
    Ad = fused_matrix(A); F = FusedSolver(Ad, "S", 'L'); setparam!(F, "matching_alg", "algo5")
    analyze!(F); factorize!(F)
    bd = to_device(backend, rand(T, n)); xd = similar(bd); solve!(F, xd, bd; asynchronous = false)
    copyto!(Ad.nzVal, fused_values(grid_kkt_matrix(T, 30, 30, 0.5))); refactorize!(F)
    report("[:383] S algo5 grid_kkt 30x30 $T", F, xd, bd)

    Random.seed!(666)
    A = kkt_slack_matrix(T, 200, 100, 0.0); n = size(A, 1)
    Ad = fused_matrix(A); F = FusedSolver(Ad, "S", 'L')
    setparam!(F, "matching_alg", "algo5"); setparam!(F, "deterministic_mode", 1)
    analyze!(F); factorize!(F)
    setparam!(F, "ir_n_steps", 2)
    bd = to_device(backend, rand(T, n)); xd = similar(bd); solve!(F, xd, bd; asynchronous = false)
    report("[:463] S ir_n_steps=2 kkt_slack $T", F, xd, bd)
end
