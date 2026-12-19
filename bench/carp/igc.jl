# Intel compiler settings for the fused pipeline, case78484, MadNLP carp/nosync, spinning: SG (sub-group width the
# KernelAbstractions kernels are compiled for; oneAPI.jl 2.11 picks 32) and ZEFLAGS (extra Level Zero / IGC build
# flags, e.g. -ze-opt-large-register-file). Logs the spill size, private memory and sub-group size of every compiled
# kernel (kernels.txt), then a warm-up solve and REPS solves with per-phase refactorization times. Rows in igc.csv.
include(joinpath(@__DIR__, "acopf.jl"))
using Statistics, GPUCompiler
const FF = SparseDirectSolver.Fused
const CFG = get(ENV, "CFG", "base")
oneAPI.device()                                   # initialize (sets the build flags), then add ours
if haskey(ENV, "ZEFLAGS")
    oneAPI.oneL0.module_build_flags[] = strip(oneAPI.oneL0.module_build_flags[] * " " * ENV["ZEFLAGS"])
end
if haskey(ENV, "SG")
    @eval oneAPI.oneAPIKernels KI.sub_group_size(::oneAPI.oneAPIBackend)::Int = $(parse(Int, ENV["SG"]))
end
println("config ", CFG, ": build flags '", oneAPI.oneL0.module_build_flags[], "', sub-group ",
        oneAPI.oneAPIKernels.KI.sub_group_size(oneAPIBackend()))
const KLOG = joinpath(@__DIR__, "kernels.txt")
@eval oneAPI function link_kernel(image::Vector{UInt8}, entry::String,
                                  exception_sites::Vector{GPUCompiler.ExceptionSite},
                                  ctx::ZeContext, dev::ZeDevice; log::Bool = true)
    mod = ZeModule(ctx, dev, image; log)
    kernel = kernels(mod)[entry]
    kernel.exception_sites = exception_sites
    oneL0.indirect_access!(
        kernel, oneL0.ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE |
            oneL0.ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
            oneL0.ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED
    )
    p = oneL0.properties(kernel)
    open($KLOG, "a") do io
        println(io, $CFG, " ", entry[1:min(end, 90)], " spill=", p.spillMemSize, " private=", p.privateMemSize,
                " local=", p.localMemSize, " sg=", p.requiredSubgroupSize, "/", p.maxSubgroupSize,
                " maxgroup=", p.maxGroupSize)
    end
    return kernel
end
data = load("pglib_opf_case78484_epigrids", Float64)
run1() = madnlp(acopf(data, Float64; backend = BACKEND); preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver,
                tol = 1e-8, sds_fused = true, print_level = MadCore.ERROR, max_iter = 3000)
run1()
OUT = joinpath(@__DIR__, "igc.csv")
isfile(OUT) || open(io -> println(io, "cfg,rep,status,iter,total_s,factorization_s,solve_s,subtrees_ms,fused_ms,stats_ms"), OUT, "w")
for rep in 1:parse(Int, get(ENV, "REPS", "2"))
    empty!(FF.PH_TIMES); FF.PH_TIMING[] = rep == 1
    t = @elapsed (r = run1())
    FF.PH_TIMING[] = false
    c = r.counters
    med(k) = (v = get(FF.PH_TIMES, k, Float64[]); isempty(v) ? NaN : median(v))
    line = @sprintf("%s,%d,%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f", CFG, rep, r.status, r.iter, t, c.factorization_time,
                    c.solve_time, med("subtrees"), med("fused"), med("stats"))
    open(io -> println(io, line), OUT, "a"); println(line); flush(stdout)
end
println("IGC_DONE")
