# Fused-solve constants sweep in ONE process: case78484, fused, at the MI210's best SDSTuning (workgroup 128,
# budgets [8192, 16384]). Each configuration redefines one of BWR / INVWG / CHWG / NSTRIP in
# SparseDirectSolver.Fused (Julia 1.12+ const redefinition: the code using it is invalidated and recompiles,
# GPU kernels included), from SDS's values 8 / 128 / 1024 / 4. A sentinel kernel defined in the same module reads
# the constants back on the device before each configuration, so a stale kernel cannot pass unnoticed.
# Two runs per configuration (the first recompiles); one CSV row per run appended and flushed to tune3.csv.
include(get(ENV, "ACOPF", joinpath(@__DIR__, "acopf.jl")))
using SparseDirectSolver: SDSTuning
import KernelAbstractions as KA
const F = SparseDirectSolver.Fused
const OUT = joinpath(get(ENV, "TUNE_OUT", @__DIR__), "tune3.csv")
open(io -> println(io, "label,BWR,INVWG,CHWG,NSTRIP,device_check,run,status,iter,total_s,factorization_s,solve_s,eval_s,timestamp"), OUT, "w")
Core.eval(F, quote
    KA.@kernel function _probe_consts!(y)
        i = KA.@index(Global)
        i == 1 && (y[1] = BWR; y[2] = INVWG; y[3] = CHWG; y[4] = NSTRIP)
    end
    _read_consts(backend) = (y = KA.zeros(backend, Int, 4); _probe_consts!(backend, 1)(y; ndrange = 1); KA.synchronize(backend); Array(y))
end)
const DEFAULTS = (BWR = 8, INVWG = 128, CHWG = 1024, NSTRIP = 4)
setconsts!(nt) = for (k, v) in pairs(nt); Core.eval(F, :(const $k = $v)); end
tun = SDSTuning(; wides = :merged, subtree_budgets = [8192, 16384], workgroup = 128, spin_cap = 16, solve_workgroup = 64)
data = load("pglib_opf_case78484_epigrids", Float64)
opts = (preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8, sds_fused = true,
        print_level = MadCore.ERROR, max_iter = 3000, sds_tuning = tun)
function onerun()
    m = acopf(data, Float64; backend = BACKEND)
    t = @elapsed (r = madnlp(m; opts...))
    c = r.counters
    return @sprintf("%s,%d,%.3f,%.3f,%.3f,%.3f", r.status, r.iter, t, c.factorization_time, c.solve_time, c.eval_function_time)
end
configs = [("baseline", NamedTuple()),
           ("BWR=4", (BWR = 4,)), ("BWR=16", (BWR = 16,)),
           ("INVWG=64", (INVWG = 64,)), ("INVWG=256", (INVWG = 256,)),
           ("CHWG=256", (CHWG = 256,)), ("CHWG=512", (CHWG = 512,)),
           ("NSTRIP=2", (NSTRIP = 2,)), ("NSTRIP=8", (NSTRIP = 8,))]
for (label, c) in configs
    want = merge(DEFAULTS, c)
    setconsts!(want)
    got = Base.invokelatest(F._read_consts, BACKEND)
    ok = got == collect(values(want))
    println("=== $label: device reads $(got), want $(collect(values(want))) -> ", ok ? "ok" : "MISMATCH"); flush(stdout)
    for k in 1:2
        row = try
            Base.invokelatest(onerun)
        catch e
            "ERROR:" * replace(sprint(showerror, e)[1:min(end, 120)], r"[,\n]" => ";") * ",,,,,"
        end
        line = "$label,$(want.BWR),$(want.INVWG),$(want.CHWG),$(want.NSTRIP),$(ok ? "ok" : "MISMATCH"),$k,$row,$(round(Int, time()))"
        open(io -> println(io, line), OUT, "a"); println(line); flush(stdout)
    end
end
setconsts!(DEFAULTS)
