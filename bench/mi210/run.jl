# case78484 (and case10000) polar ACOPF on the MI210, SDS fused vs stock; same script and settings as the
# MI300X runs (MadNLP #781, CondensedPreset + SDSSolver, Float64, 110 iterations expected on case78484).
include(joinpath(@__DIR__, "acopf.jl"))
AMDGPU.versioninfo()
println(AMDGPU.device())
flush(stdout)
for case in ("pglib_opf_case10000_goc", "pglib_opf_case78484_epigrids"), fused in (true, false)
    println("\n=== $case, sds_fused = $fused"); flush(stdout)
    solve(case; fused = fused, reps = 2)
    flush(stdout)
end
