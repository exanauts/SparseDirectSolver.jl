# hop-latency variants on the current backend: chain of N workgroups, each waits on its predecessor's flag.
import KernelAbstractions as KA
using Atomix
KA.@kernel function chain_rmw!(flag)
    g = KA.@index(Group, Linear); l = KA.@index(Local, Linear)
    if l == 1
        if g > 1
            while (Atomix.@atomic flag[g - 1] += Int32(0)) == Int32(0); end
        end
        Atomix.@atomic flag[g] = Int32(1)
    end
end
KA.@kernel function chain_load!(flag)
    g = KA.@index(Group, Linear); l = KA.@index(Local, Linear)
    if l == 1
        if g > 1
            while (Atomix.@atomic flag[g - 1]) == Int32(0); end
        end
        Atomix.@atomic flag[g] = Int32(1)
    end
end
KA.@kernel function chain_loadmono!(flag)
    g = KA.@index(Group, Linear); l = KA.@index(Local, Linear)
    if l == 1
        if g > 1
            while (Atomix.@atomic :monotonic flag[g - 1]) == Int32(0); end
        end
        Atomix.@atomic :monotonic flag[g] = Int32(1)
    end
end
function hop(kf, n; wg = 64, reps = 15)
    flag = KA.zeros(BACKEND, Int32, n); k = kf(BACKEND, wg)
    k(flag; ndrange = wg * n); KA.synchronize(BACKEND)
    ts = Float64[]
    for _ in 1:reps
        fill!(flag, 0); KA.synchronize(BACKEND)
        push!(ts, @elapsed (k(flag; ndrange = wg * n); KA.synchronize(BACKEND)))
    end
    @assert all(==(1), Array(flag))
    sort(ts)[cld(reps, 2)]
end
function hopreport()
    for (name, kf) in (("rmw", chain_rmw!), ("load_seqcst", chain_load!), ("load_monotonic", chain_loadmono!))
        t1 = hop(kf, 1); t = hop(kf, 1024)
        println(rpad(name, 16), " hop_us = ", round((t - t1) / 1023 * 1e6; digits = 3))
    end
end
