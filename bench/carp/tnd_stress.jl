# threaded nested dissection stress test on a 3-D Laplacian; WITH_ONEAPI=1 loads oneAPI and touches the GPU first
const WO = get(ENV, "WITH_ONEAPI", "0")
if WO != "0"
    using oneAPI
    x = oneAPI.oneArray(rand(Float64, 1000)); println("oneAPI: ", oneAPI.device(), " sum ", sum(x))
end
# WITH_ONEAPI=2: thousands of unreferenced device arrays around each ordering, for the GC to finalize while it runs
garbage!() = WO == "2" ? (for _ in 1:3000; oneAPI.oneArray(rand(Float64, 256)); end) : nothing
using SparseDirectSolver, SparseArrays, LinearAlgebra
const SDS = SparseDirectSolver
lap3(n) = (I1 = sparse(1.0I, n, n); D = spdiagm(-1 => -ones(n - 1), 0 => 2ones(n), 1 => -ones(n - 1));
           kron(kron(D, I1), I1) + kron(kron(I1, D), I1) + kron(kron(I1, I1), D))
A = lap3(parse(Int, get(ENV, "N", "70")))
println("threads ", Threads.nthreads(), " n ", size(A, 1))
for k in 1:parse(Int, get(ENV, "REPS", "20"))
    garbage!()
    t0 = time(); p, ip = SDS.ThreadedND.nodend(A; ntasks = parse(Int, get(ENV, "NTASKS", "16"))); t = time() - t0
    garbage!()
    @assert isperm(p)
    println("rep $k: ", round(t; digits = 2), " s"); flush(stdout)
end
println("STRESS_OK")
