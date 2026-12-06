# Capability audit of the dense layer (PLAN §2.6, milestone M0): which generic
# LinearAlgebra entry points and vendor bindings work on a backend for an
# element type, probed once with tiny try/catch calls whose results are also
# checked against the host LinearAlgebra reference, then cached per
# `(backend, T)`. `select_impl` reads the table for `impl = :auto`.

"""
    DenseCapabilities

Result of [`capabilities`](@ref): one `Bool` per probe.

* `generic_mul`, `generic_trsm` (triangular `ldiv!`/`rdiv!`), `generic_cholesky`
  (`cholesky!`), `generic_lu` (`lu!`): LinearAlgebra entry points.
* `vendor_gemm`, `vendor_syrk`, `vendor_herk`, `vendor_trsm`, `vendor_potrf`,
  `vendor_getrf`, `vendor_gemm_strided_batched`, `vendor_trsm_batched`,
  `vendor_potrf_batched`: the `vendor_*` bindings of the backend.
* `atomic_add`: `Atomix.@atomic x[i] += v` works on `T` in a KA kernel.
"""
struct DenseCapabilities
    generic_mul::Bool
    generic_trsm::Bool
    generic_cholesky::Bool
    generic_lu::Bool
    vendor_gemm::Bool
    vendor_syrk::Bool
    vendor_herk::Bool
    vendor_trsm::Bool
    vendor_potrf::Bool
    vendor_getrf::Bool
    vendor_gemm_strided_batched::Bool
    vendor_trsm_batched::Bool
    vendor_potrf_batched::Bool
    atomic_add::Bool
end

function Base.show(io::IO, caps::DenseCapabilities)
    on = [String(f) for f in fieldnames(DenseCapabilities) if getfield(caps, f)]
    print(io, "DenseCapabilities(", join(on, ", "), ")")
end

const _CAPABILITIES = Dict{Tuple{Any, DataType}, DenseCapabilities}()
const _CAPABILITIES_LOCK = ReentrantLock()

"""
    capabilities(backend, T) -> DenseCapabilities

Dense-layer capabilities of `backend` (a KernelAbstractions backend) for
element type `T`, probed on first use with small try/catch calls and cached
per `(backend, T)`. A probe counts as available only if it neither throws nor
returns a wrong result.
"""
function capabilities(backend, ::Type{T}) where {T}
    # The probe runs once per backend and element type, behind an inference barrier: inferred from a caller, it
    # would tie the caller's compiled code to every backend's kernels, among them those of KernelAbstractions'
    # CPU backend, whose threading (an opaque closure in ThreadTeams) Julia cannot verify when loading a package
    # image. A caller tied to that code is dropped from the image and compiled again on first use.
    key = (backend, T)
    lock(_CAPABILITIES_LOCK) do
        get!(() -> Base.inferencebarrier(_probe_capabilities)(backend, T), _CAPABILITIES, key)
    end
end

"""
    print_capabilities([io = stdout], backend; eltypes = (Float32, Float64, ComplexF32, ComplexF64))

Print the [`capabilities`](@ref) table of `backend`: one row per probe, one
column per element type.
"""
function print_capabilities(io::IO, backend; eltypes = (Float32, Float64, ComplexF32, ComplexF64))
    caps = [capabilities(backend, T) for T in eltypes]
    names = fieldnames(DenseCapabilities)
    w = maximum(length ∘ String, names)
    cw = max(maximum(length ∘ string, eltypes), 3)
    println(io, "Dense capabilities of ", backend)
    println(io, rpad("capability", w), " | ", join((rpad(string(T), cw) for T in eltypes), " | "))
    println(io, repeat('-', w), "-|-", join((repeat('-', cw) for _ in eltypes), "-|-"))
    for f in names
        println(io, rpad(String(f), w), " | ", join((rpad(getfield(c, f) ? "yes" : "no", cw) for c in caps), " | "))
    end
    return nothing
end
print_capabilities(backend; kwargs...) = print_capabilities(stdout, backend; kwargs...)

"""
    max_local_bytes(backend) -> Int

Largest static `@localmem` size (bytes) one workgroup of a KernelAbstractions
kernel may declare on `backend` (issue #60). The regime-A subtree kernels pick
their local-memory class from `SUBTREE_LOCAL_SIZES` up to this cap: the
analysis clamps the default `subtree_budgets` to it and rejects an explicit
budget above it with an [`InvalidValueError`](@ref).

`49152` (48 KiB) for a backend without a method, the static shared-memory
limit of CUDA; the CPU backend has no limit (`typemax(Int)`). The backend
extensions add their own methods (CUDA: 48 KiB; AMDGPU: the device's LDS size
per workgroup, 64 KiB on CDNA).
"""
max_local_bytes(backend) = 49152
max_local_bytes(::KernelAbstractions.CPU) = typemax(Int)

"""
    max_threads_per_multiprocessor(backend) -> Int

Resident work items per compute unit of the device `backend` runs on, `0` when
the backend does not report it. The CUDA extension reads the device attribute
(2048 on sm_70/80/90, 1536 on sm_86/89/120); the fused pipeline's
per-architecture tuning (`Fused.default_tuning`) keys on it.
"""
max_threads_per_multiprocessor(backend) = 0

"""
    forward_progress(backend) -> Bool

Whether the device `backend` runs on keeps every launched workgroup that is
resident making progress while other workgroups spin on dependency counters
(PLAN §2.7): the fused solve of `solve_alg = "algo1"` and the fused pipeline
(`src/fused.jl`) need it. `false` by default (the KernelAbstractions CPU backend
runs the workgroups one after another; Metal guarantees no inter-workgroup
progress); the CUDA, AMDGPU and oneAPI extensions return `true` (oneAPI: the
fused kernels pass the test suite on the Intel Data Center GPU Max, T36).
"""
forward_progress(backend) = false

"""
    device_fence(A)

The device-wide memory fence of the dependency-counter kernels of the fused
pipeline (`src/fused.jl`), called inside a kernel with one of its device array
arguments `A`, whose type selects the backend's fence. The default is
`Threads.atomic_fence()` (a sequentially consistent fence without a scope, which
NVPTX lowers to the system-scope `fence.sc.sys`); the CUDA extension uses the
gpu-scope `threadfence()` (`fence.sc.gpu`), which is what the counters need since
no host or peer device reads them while a kernel runs (#154).
"""
@inline device_fence(::Any) = Threads.atomic_fence()

"""
    capture_graph(backend, f) -> callable or nothing

Records the device work `f()` launches on `backend` without running it and returns a
callable that replays it (a CUDA graph in the CUDA extension), or `nothing` when the
backend has no graphs (the default) or the capture fails. `f` must not synchronize with
the host; it may contain vendor dense calls (the CUDA extension binds the cuSOLVER and
cuBLAS handles to the capture stream before capturing, #174). The replay runs on the
task's stream. The fused pipeline replays its refactorization and solve sweeps through it
for `n <= SDSTuning.graph_max_n` (T34).
"""
capture_graph(backend, f) = nothing

# Backend extensions may adjust scheduling options for hard kernel ABI limits.
_backend_schedule_options(backend, structure::Structure, opts::Options) = opts
_backend_schedule_options(backend, structure::Structure, opts::Options, nbatch::Integer) =
    _backend_schedule_options(backend, structure, opts)
_allow_batched_dense(backend) = true
_serial_cholesky_stats(backend, nbatch::Integer) = false
_host_reduce_cholesky_info(backend, nbatch::Integer) = false
_dense_solve_front(backend, schedule, s::Integer) = takes_c_path(schedule, s)
_solve_workgroup(backend) = 64
_offset_potrf_status(backend) = nothing
_offset_potrf_plan(backend, factor, p0, f, w, status) = nothing
_offset_potrf_info!(backend, plan, info, idx, A, dmin) = false
_offset_potrf_enabled(backend) = false

# ---------------------------------------------------------------------------
# probes

const _PROBE_N = 4

function _probe(f)
    try
        return f() === true
    catch
        return false
    end
end

function _to_dev(backend, x::Array{T}) where {T}
    y = KernelAbstractions.allocate(backend, T, size(x))
    copyto!(y, x)
    return y
end

_probe_close(x, ref) = (h = Array(x); size(h) == size(ref) && isapprox(h, ref; rtol = sqrt(eps(real(eltype(ref))))))

# deterministic, well-conditioned probe data
function _probe_general(::Type{T}, m, n, shift = 0) where {T}
    A = [T(1 // (i + j + shift)) for i in 1:m, j in 1:n]
    T <: Complex && (A .+= im .* T[T(1 // (2i + j + shift)) for i in 1:m, j in 1:n])
    for i in 1:min(m, n)
        A[i, i] += T(m + n)
    end
    return A
end
_probe_hpd(::Type{T}, n) where {T} = (G = _probe_general(T, n, n); Matrix{T}(Hermitian(G * G' + n * I)))

@kernel function _atomic_probe_kernel!(x, v)
    i = @index(Global)
    Atomix.@atomic x[1] += v
end

function _probe_atomic(backend, ::Type{T}) where {T}
    x = _to_dev(backend, zeros(T, 1))
    _atomic_probe_kernel!(backend, 64)(x, one(T); ndrange = 256)
    KernelAbstractions.synchronize(backend)
    return Array(x)[1] == T(256)
end

function _probe_capabilities(backend, ::Type{T}) where {T}
    n = _PROBE_N
    A = _probe_general(T, n, n)
    B = _probe_general(T, n, n, 1)
    S = _probe_hpd(T, n)
    L = Matrix(cholesky(Hermitian(S, :L)).L)
    F = lu(A)
    dev(x) = _to_dev(backend, x)
    lower(x) = tril(Array(x))
    batch(X, Y) = cat(X, Y; dims = 3)

    generic_mul = _probe() do
        C = dev(zeros(T, n, n))
        mul!(C, dev(A), dev(B))
        D = dev(zeros(T, n, n))
        mul!(D, transpose(dev(A)), adjoint(dev(B)), T(2), T(0))
        _probe_close(C, A * B) && _probe_close(D, 2 * transpose(A) * B')
    end
    generic_trsm = _probe() do
        X = dev(copy(B))
        ldiv!(LowerTriangular(dev(A)), X)
        Y = dev(copy(B))
        rdiv!(Y, transpose(UpperTriangular(dev(A))))
        _probe_close(X, LowerTriangular(A) \ B) && _probe_close(Y, B / transpose(UpperTriangular(A)))
    end
    generic_cholesky = _probe() do
        X = dev(copy(S))
        cholesky!(Hermitian(X, :L), NoPivot(); check = false).info == 0 && isapprox(lower(X), L; rtol = sqrt(eps(real(T))))
    end
    generic_lu = _probe() do
        X = dev(copy(A))
        G = lu!(X, RowMaximum(); check = false)
        G.info == 0 && _probe_close(X, F.factors) && Array(G.ipiv) == F.ipiv
    end
    vendor_gemm = _probe() do
        C = dev(zeros(T, n, n))
        vendor_gemm!('N', 'C', one(T), dev(A), dev(B), zero(T), C)
        _probe_close(C, A * B')
    end
    vendor_syrk = _probe() do
        C = dev(zeros(T, n, n))
        vendor_syrk!('L', one(T), dev(A), zero(T), C)
        isapprox(lower(C), tril(A * transpose(A)); rtol = sqrt(eps(real(T))))
    end
    vendor_herk = T <: Complex && _probe() do
        C = dev(zeros(T, n, n))
        vendor_herk!('L', one(real(T)), dev(A), zero(real(T)), C)
        isapprox(lower(C), tril(A * A'); rtol = sqrt(eps(real(T))))
    end
    vendor_trsm = _probe() do
        X = dev(copy(B))
        vendor_trsm!('L', 'L', 'N', 'N', one(T), dev(A), X)
        _probe_close(X, LowerTriangular(A) \ B)
    end
    vendor_potrf = _probe() do
        X = dev(copy(S))
        ok = vendor_potrf!('L', X) == 0 && isapprox(lower(X), L; rtol = sqrt(eps(real(T))))
        # the asynchronous variant of the numeric phase (device info, no host read)
        Y = dev(copy(S))
        info = KernelAbstractions.zeros(backend, Int32, 2)
        vendor_potrf_info!('L', Y, info, 2)
        ok && Array(info) == Int32[0, 0] && isapprox(lower(Y), L; rtol = sqrt(eps(real(T))))
    end
    vendor_getrf = _probe() do
        X = dev(copy(A))
        ipiv = KernelAbstractions.zeros(backend, Int32, n)
        vendor_getrf!(X, ipiv) == 0 && _probe_close(X, F.factors) && Array(ipiv) == F.ipiv
    end
    vendor_gemm_strided_batched = _probe() do
        C = dev(zeros(T, n, n, 2))
        vendor_gemm_strided_batched!('N', 'N', one(T), dev(batch(A, B)), dev(batch(B, A)), zero(T), C)
        _probe_close(C, batch(A * B, B * A))
    end
    vendor_trsm_batched = _probe() do
        X = dev(batch(B, A))
        vendor_trsm_batched!('L', 'L', 'N', 'N', one(T), dev(batch(A, B)), X)
        _probe_close(X, batch(LowerTriangular(A) \ B, LowerTriangular(B) \ A))
    end
    vendor_potrf_batched = _probe() do
        X = dev(batch(S, S))
        info = KernelAbstractions.zeros(backend, Int32, 2)
        vendor_potrf_batched!('L', X, info)
        H = Array(X)
        all(iszero, Array(info)) && isapprox(tril(H[:, :, 2]), L; rtol = sqrt(eps(real(T))))
    end
    atomic_add = _probe(() -> _probe_atomic(backend, T))

    return DenseCapabilities(generic_mul, generic_trsm, generic_cholesky, generic_lu,
                             vendor_gemm, vendor_syrk, vendor_herk, vendor_trsm, vendor_potrf, vendor_getrf,
                             vendor_gemm_strided_batched, vendor_trsm_batched, vendor_potrf_batched, atomic_add)
end
