# Where a refactorization's time goes, spinning fused pipeline, case78484, MadNLP carp/nosync: device time of each
# phase of refact_fused_launches! (a device sync at every phase boundary), median over the refactorizations of one
# solve after a warm-up solve. Phases: subtrees (the regime-A subtree launches: no waits between workgroups),
# pcb+czero, fused (the fused kernel: dependency spins), stats. Rows in phase.csv.
include(joinpath(@__DIR__, "acopf.jl"))
using Statistics
const FF = SparseDirectSolver.Fused
data = load("pglib_opf_case78484_epigrids", Float64)
if get(ENV, "FENCE", "") == "agent"     # AMD: the agent-scope device fence of #209
    @eval SparseDirectSolver.device_fence(::AMDGPU.ROCDeviceArray) =
        AMDGPU.UnsafeAtomics.fence(AMDGPU.UnsafeAtomics.seq_cst, AMDGPU.syncscope_agent)
end
run1() = madnlp(acopf(data, Float64; backend = BACKEND); preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver,
                tol = 1e-8, sds_fused = true, print_level = MadCore.ERROR, max_iter = 3000)
run1()
OUT = joinpath(@__DIR__, "phase.csv")
open(io -> println(io, "gpu,rep,phase,n,median_ms,min_ms,max_ms"), OUT, "w")
for rep in 1:parse(Int, get(ENV, "REPS", "2"))
    empty!(FF.PH_TIMES); FF.PH_TIMING[] = true
    r = run1()
    FF.PH_TIMING[] = false
    println("rep $rep: ", r.status, " ", r.iter, " it")
    for ph in ("subtrees", "pcb+czero", "fused", "stats")
        v = get(FF.PH_TIMES, ph, Float64[])
        isempty(v) && continue
        line = @sprintf("%s,%d,%s,%d,%.3f,%.3f,%.3f", GPU, rep, ph, length(v), median(v), minimum(v), maximum(v))
        open(io -> println(io, line), OUT, "a"); println(line); flush(stdout)
    end
end
println("PHASE_DONE")
