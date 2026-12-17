# host-sync cost: (a) a 1-element device-to-host copy on an idle queue, (b) sum() of a small vector
# (launch + reduction + copy back), (c) an empty kernel launch + synchronize. Medians of 2000, in µs.
import KernelAbstractions as KA
KA.@kernel function _noop!(x)
end
function syncbench(backend, DV)
    x = DV(ones(Float64, 1)); v = DV(ones(Float64, 1000)); KA.synchronize(backend)
    med(f) = (f(); ts = [(t0 = time_ns(); f(); time_ns() - t0) for _ in 1:2000]; sort(ts)[1000] / 1e3)
    k = _noop!(backend, 1)
    a = med(() -> Array(x))
    b = med(() -> sum(v))
    c = med(() -> (k(x; ndrange = 1); KA.synchronize(backend)))
    println("copy1_us=", round(a; digits = 1), " sum1000_us=", round(b; digits = 1), " launch_sync_us=", round(c; digits = 1))
end
