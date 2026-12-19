# Spin-free hybrid factorization versus the spinning fused factorization, case78484, MadNLP carp/nosync,
# alternating in one process: a warm-up of each mode, then REPS timed solves each; then one solve per mode with
# every fused launch timed (a device sync around each). Rows in sf.csv, launch times in sf_launch.txt.
# GPU = intel | amd. FENCE=agent (AMD) swaps in the agent-scope device fence of #209 for a second pass.
include(joinpath(@__DIR__, "acopf.jl"))
const FF = SparseDirectSolver.Fused
const OUT = joinpath(@__DIR__, "sf.csv")
const LOUT = joinpath(@__DIR__, "sf_launch.txt")
isfile(OUT) || open(io -> println(io, "tag,mode,rep,status,iter,total_s,factorization_s,solve_s,obj,res_wgs,timestamp"), OUT, "w")
data = load("pglib_opf_case78484_epigrids", Float64)
FF.SF_MINPROG[] = 0.1
if GPU == "intel"            # no occupancy query on oneAPI: K workgroups per Xe core (K from RESK)
    ncores = try
        p = oneAPI.oneL0.properties(oneAPI.device())
        Int(p.numSlices) * Int(p.numSubslicesPerSlice)
    catch err
        println("no Xe-core count from Level Zero (", err, "); assuming 56 (Max 1100)")
        56
    end
    FF.SF_RES_WGS[] = parse(Int, get(ENV, "RESK", "1")) * ncores
    println("Xe cores ", ncores, ", resident workgroups ", FF.SF_RES_WGS[])
else
    FF.SF_RES_WGS[] = -1     # the HIP occupancy query
end
function sfrun(tag, mode, rep)
    FF.SPIN_FREE[] = mode == "hybrid"
    t = @elapsed (r = madnlp(acopf(data, Float64; backend = BACKEND); preset = MadNLPCore.CondensedPreset,
                             linear_solver = MadCore.SDSSolver, tol = 1e-8, sds_fused = true,
                             print_level = MadCore.ERROR, max_iter = 3000))
    c = r.counters
    line = @sprintf("%s,%s,%d,%s,%d,%.3f,%.3f,%.3f,%.10e,%d,%d", tag, mode, rep, r.status, r.iter, t,
                    c.factorization_time, c.solve_time, r.objective, FF.SF_RES_WGS[], round(Int, time()))
    rep > 0 && (open(io -> println(io, line), OUT, "a"); println(line); flush(stdout))
end
function pass(tag)
    for mode in ("spin", "hybrid"); sfrun(tag, mode, 0); end
    for rep in 1:parse(Int, get(ENV, "REPS", "2")), mode in ("spin", "hybrid"); sfrun(tag, mode, rep); end
    FF.SF_TIMING[] = true
    for mode in ("spin", "hybrid")
        sfrun(tag, mode, 0)
        t = FF.SF_TIMES
        open(io -> println(io, tag, " ", mode, ": ", length(t), " launches, sum ", round(sum(t); digits = 3), " ms: ",
                           join([@sprintf("%.3f", x) for x in t], " ")), LOUT, "a")
        println(tag, " ", mode, " launches: ", round(sum(t); digits = 3), " ms"); flush(stdout)
    end
    FF.SF_TIMING[] = false
end
pass(get(ENV, "TAG", GPU))
if get(ENV, "FENCE", "") == "agent"
    @eval SparseDirectSolver.device_fence(::AMDGPU.ROCDeviceArray) =
        AMDGPU.UnsafeAtomics.fence(AMDGPU.UnsafeAtomics.seq_cst, AMDGPU.syncscope_agent)
    pass(get(ENV, "TAG", GPU) * "_agentfence")
end
println("SF_DONE")
