# case78484 polar ACOPF on the exanauts `headroom` runner (Intel, oneAPI), SDS fused vs stock; same script and
# settings as the MI300X and MI210 runs (MadNLP #781, CondensedPreset + SDSSolver, Float64).
ENV["GPU"] = "intel"
include(joinpath(@__DIR__, "acopf.jl"))
oneAPI.versioninfo()
println(oneAPI.device())
flush(stdout)
for fused in (true, false)
    println("\n=== pglib_opf_case78484_epigrids, sds_fused = $fused"); flush(stdout)
    solve("pglib_opf_case78484_epigrids"; fused = fused, reps = 2)
    flush(stdout)
end
