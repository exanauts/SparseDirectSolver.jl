# Level driver of the numeric phase (PLAN §2.4, §3.9): a fixed sequence of
# launches over the steps of the schedule, no allocation, no host
# synchronization except the final read of the reduced `info`. Regime A runs
# first, one fused subtree kernel launch per budget class
# (`src/numeric/subtree.jl`); then regime-B groups run the fused per-front kernel
# (`src/numeric/front.jl`, one launch per group) and regime-C groups the
# assembly kernels, then `potrf`/`trsm`/`syrk` (`herk`) per front through the
# dense interface, the `syrk` result packed into the front's block.

"Workgroup size of the per-phase reduction of the front statistics."
const STATS_WORKGROUP = 256

# the statistics of every front of every active member, one work item per (member, front)
@kernel function _cholesky_stats_fill_kernel!(stats_all, info_all, front_ncols, ns, schur, bm, ::Val{NF}) where {NF}
    i = @index(Global, Linear)
    @inbounds if i <= ns * bm.nact
        g = (i - 1) ÷ ns + 1
        s = i - (g - 1) * ns
        stats = _mview(stats_all, _bm_gmember(bm, g), bm.nbatch)
        fi = Int64(_iview(info_all, _bm_gmember(bm, g), bm.nbatch)[s])
        base = (s - 1) * NF
        stats[base + 1] = s == schur ? Int64(0) : fi == 0 ? Int64(front_ncols[s]) : fi - 1
        for k in 2:(NF - 1)
            stats[base + k] = 0
        end
        stats[base + NF] = fi
    end
end

# the smallest failed factor column of every active member into `info[ns + 1]`, one workgroup per member
@kernel function _cholesky_stats_kernel!(info_all, super_ptr, ns, bm, ::Val{WG}, ::Val{LOG2WG}) where {WG, LOG2WG}
    li = @index(Local, Linear)
    G = @index(Group, Linear)
    best = @localmem Int64 (WG,)
    @inbounds begin
        info = _iview(info_all, _bm_gmember(bm, G), bm.nbatch)
        m = typemax(Int64)
        for s in li:WG:ns
            fi = Int64(info[s])
            fi > 0 && (m = min(m, Int64(super_ptr[s]) + fi - 1))
        end
        best[li] = m
    end
    @synchronize
    for lev in 1:LOG2WG
        @inbounds begin
            h = WG >> lev
            if li <= h
                best[li] = min(best[li], best[li + h])
            end
        end
        @synchronize
    end
    if li == 1
        @inbounds _iview(info_all, _bm_gmember(bm, G), bm.nbatch)[ns + 1] =
            best[1] == typemax(Int64) ? Int32(0) : Int32(best[1])
    end
end

@kernel function _cholesky_stats_serial_kernel!(stats_all, info_all, super_ptr, front_ncols, ns, schur, bm,
                                                 ::Val{NF}) where {NF}
    j = @index(Global)
    @inbounds if j <= bm.nact
        k = _bm_member(bm, j)
        stats = _mview(stats_all, k, bm.nbatch)
        info = _iview(info_all, k, bm.nbatch)
        best = typemax(Int64)
        for s in 1:ns
            fi = Int64(info[s])
            base = (s - 1) * NF
            stats[base + 1] = s == schur ? Int64(0) : fi == 0 ? Int64(front_ncols[s]) : fi - 1
            for q in 2:(NF - 1)
                stats[base + q] = 0
            end
            stats[base + NF] = fi
            fi > 0 && (best = min(best, Int64(super_ptr[s]) + fi - 1))
        end
        info[ns + 1] = best == typemax(Int64) ? Int32(0) : Int32(best)
    end
end

"""
    cholesky_stats!(numeric, symbolic) -> numeric

Fill the per-front statistics of a Cholesky factorization from the per-front
`potrf` status `numeric.info[1:ns]` (`npos` = `w`, or the failed local column
minus one; `info` = the failed local column; the unfactored Schur root counts
nothing) and reduce the smallest failed
factor column into `numeric.info[ns + 1]` (0 = none), for every active batch
member: one work item per front fills the statistics, then one workgroup per member
reduces the status, no atomics. Asynchronous.
"""
function cholesky_stats!(N::Numeric, S::Symbolic)
    bm = batch_map(N)
    backend = KernelAbstractions.get_backend(N.factor)
    if _serial_cholesky_stats(backend, N.nbatch)
        _cholesky_stats_serial_kernel!(backend, 1)(N.stats, N.info, S.super_ptr, S.front_ncols,
                                                     nsupernodes(S), S.schedule.schur, bm,
                                                     Val(FRONT_STATS_FIELDS); ndrange = bm.nact)
        return N
    end
    WG = STATS_WORKGROUP
    ns = nsupernodes(S)
    ns * bm.nact > 0 &&
        _cholesky_stats_fill_kernel!(backend, WG)(N.stats, N.info, S.front_ncols, ns, S.schedule.schur, bm,
                                                   Val(FRONT_STATS_FIELDS); ndrange = ns * bm.nact)
    kernel! = _cholesky_stats_kernel!(backend, WG)
    kernel!(N.info, S.super_ptr, ns, bm, Val(WG), Val(_ilog2(WG)); ndrange = WG * bm.nact)
    return N
end

function _check_numeric(N::Numeric{T}, S::Symbolic, nzval::AbstractVector) where {T}
    lu = S.structure == STRUCTURE_GENERAL
    _is_ldlt_structure(S.structure) || lu ? _check_ldlt_eltype(T) : _check_reference_cholesky(S, T)
    (lu ? 2 : 1) * sizeof(T) <= S.elsize ||
        throw(InvalidValueError("the analysis was built for $(S.elsize)-byte elements, the numeric storage has " *
                                "$(sizeof(T))-byte $T"))
    nb = N.nbatch
    length(nzval) == nb * S.nnz ||
        throw(InvalidValueError("nzval has $(length(nzval)) entries, the analysis expects $(S.nnz)" *
                                (nb > 1 ? " per member for $nb batch members" : "")))
    length(N.factor) == nb * S.layout.factor_len && length(N.stack) == nb * S.layout.stack_len &&
        length(N.info) == nb * (nsupernodes(S) + 1) ||
        throw(InvalidValueError("the numeric storage was not allocated for this analysis"))
    length(N.work) == nb * S.layout.work_len && length(N.piv) == nb * S.n && length(N.psign) == S.n ||
        throw(InvalidValueError("the numeric storage was not allocated for this analysis"))
    lu && (length(N.ufactor) != length(N.factor) || length(N.ustack) != length(N.stack)) &&
        throw(InvalidValueError("the numeric storage was not allocated for structure \"G\""))
    backend = KernelAbstractions.get_backend(N.factor)
    for x in (nzval, S.amap, N.info)
        typeof(KernelAbstractions.get_backend(x)) == typeof(backend) ||
            throw(InvalidValueError("nzval, the device maps (adapt the Symbolic) and the numeric storage must " *
                                    "live on the same backend"))
    end
    return nothing
end

# the dense implementations of the regime-C front kernels, resolved once per phase (backend and `T` are
# fixed), so the per-front calls do no capability lookup (its lock and closure allocate);
# `factorization_alg = "algo1"` (no vendor calls) turns `:auto` into the KA kernels
# uniform batch: the strided-batched ops (`b*`), `:ka` or `:vendor` from the capabilities, or `:none` (no
# batched path: `impl = :generic`, then every member takes the single-matrix path)
# `mps`: the backend's offset-aware vendor potrf (`_offset_potrf_plan`, Metal) may take the wide fronts; only
# for `impl = :auto` with vendor calls allowed, so `impl = :ka` and `"algo1"` stay on the KA kernels
function _front_impls(N::Numeric{T}, S::Symbolic, impl::Symbol) where {T}
    backend = KernelAbstractions.get_backend(N.factor)
    mps = impl === :auto && S.schedule.vendor_c && _offset_potrf_enabled(backend)
    impl === :auto && !S.schedule.vendor_c && (impl = :ka)
    batched = N.nbatch > 1 && impl !== :generic && _allow_batched_dense(backend)
    bimpl(op) = batched ? (impl === :ka ? :ka : select_impl(op, N.factor, :auto)) : :none
    return (potrf = select_impl(:potrf, N.factor, impl), trsm = select_impl(:trsm, N.factor, impl),
            herk = select_impl(T <: Real ? :syrk : :herk, N.factor, impl), bpotrf = bimpl(:potrf_batched),
            btrsm = bimpl(:trsm_strided_batched), bgemm = bimpl(:gemm_strided_batched), mps)
end

# regime-C dense kernels of front `s` (assembled panel + contribution block) of every active batch member,
# `p` from `_front_impls`
function _factor_front_c!(N::Numeric{T}, S::Symbolic, s::Int, p::NamedTuple, epsc::Real = 0.0) where {T}
    L, sc = S.layout, S.schedule
    if N.nbatch == 1
        if _offset_potrf_enabled(KernelAbstractions.get_backend(N.factor))
            _factor_panel_c!(N.factor, N.stack, N.work, N.info, s, L.panel_ptr[s], sc.rows[s], sc.width[s],
                             L.cb_ptr[s], p, epsc, N.plan.vendor_ptrs[s])
        else
            _factor_panel_c!(N.factor, N.stack, N.work, N.info, s, L.panel_ptr[s], sc.rows[s], sc.width[s],
                             L.cb_ptr[s], p, epsc)
        end
        return nothing
    end
    plan = N.plan
    nb = N.nbatch
    runs = plan.runs
    for r in 1:(length(runs) - 1)
        j0, j1 = runs[r], runs[r + 1] - 1
        if p.bpotrf === :none
            for j in j0:j1
                k = Int(plan.members_host[j])
                _factor_panel_c!(N.factor, _mview(N.stack, k, nb), N.work, N.info, (s - 1) * nb + k,
                                 panel_offset(L.panel_ptr, s, k, nb), sc.rows[s], sc.width[s], L.cb_ptr[s], p, epsc)
            end
        else
            if epsc > 0
                backend = KernelAbstractions.get_backend(N.factor)
                for j in j0:j1
                    k = Int(plan.members_host[j])
                    _chol_diag_clamp_kernel!(backend, 64)(N.factor, panel_offset(L.panel_ptr, s, k, nb),
                                                          sc.rows[s], sc.width[s], real(T)(epsc);
                                                          ndrange = sc.width[s])
                end
            end
            _factor_panels_c_batched!(N, S, s, j0, j1 - j0 + 1, p, epsc)
        end
    end
    return nothing
end

# regime C of front `s` for the `count` consecutive members `members_host[j0:(j0 + count - 1)]`: their panels
# are one `f×w×count` strided batch (interleaved layout), factored by strided-batched `potrf`, `trsm` and `gemm`
# (`F21 F21ᴴ` into `count` blocks of the workspace), then packed into the members' contribution blocks
function _factor_panels_c_batched!(N::Numeric{T}, S::Symbolic, s::Int, j0::Int, count::Int,
                                   p::NamedTuple, epsc::Real = 0.0) where {T}
    L, sc = S.layout, S.schedule
    nb = N.nbatch
    f, w = sc.rows[s], sc.width[s]
    m = f - w
    k0 = Int(N.plan.members_host[j0])
    off = panel_offset(L.panel_ptr, s, k0, nb) - 1
    P3 = reshape(view(N.factor, (off + 1):(off + f * w * count)), f, w, count)
    F11 = view(P3, 1:w, 1:w, :)
    ioff = (s - 1) * nb + k0 - 1                              # info of front s, member k0 (interleaved)
    ptrs = N.plan.vendor_ptrs[s]                              # (F11, F21) member pointers, or nothing
    dmin = sqrt(real(T)(epsc))                                # epsilon floor (#127); 0 keeps today's check
    if p.bpotrf === :vendor && ptrs !== nothing
        vendor_potrf_batched_ptrs!('L', w, view(ptrs[1], k0:(k0 + count - 1)), f,
                                   view(N.info, (ioff + 1):(ioff + count)), count)
        ka_chol_check_info!(N.info, ioff, F11, dmin)
    else
        _potrf_batched_impl!(p.bpotrf, F11, N.info, ioff)
        epsc > 0 && ka_chol_check_info!(N.info, ioff, F11, dmin)
    end
    m > 0 || return nothing
    F21 = view(P3, (w + 1):f, 1:w, :)
    if p.btrsm === :vendor && ptrs !== nothing
        vendor_trsm_batched_ptrs!('R', 'L', 'C', 'N', one(T), m, w, view(ptrs[1], k0:(k0 + count - 1)), f,
                                  view(ptrs[2], k0:(k0 + count - 1)), f, count)
    else
        trsm_strided_batched!('R', 'L', 'C', 'N', one(T), F11, F21; impl = p.btrsm)
    end
    c0 = L.cb_ptr[s]
    c0 > 0 || return nothing                                  # no parent: nothing to update
    C = reshape(view(N.work, 1:(m * m * count)), m, m, count)
    gemm_strided_batched!(C, F21, F21, -one(T), zero(T); transB = 'C', impl = p.bgemm)
    pack_add!(N.stack, c0, N.work, m, N.members, j0 - 1, count, nb)
    return nothing
end

# `potrf`/`trsm`/`syrk` (`herk`) on the `f×w` panel at `factor[p0]`; the `syrk` result goes to the
# `m×m` workspace `work[1:m^2]` and is added to the packed contribution block at `stack[c0]`
# (`c0 = 0`: none); status into `info[s]` (also used by bench/front_bins.jl)
# pivots in [0, epsc] of the still-unfactored panel diagonal are raised to epsc before
# potrf (the cuDSS pivot_epsilon static perturbation on the vendor/host Cholesky path);
# nonpositive diagonals are left for potrf to reject, as in the kernel paths
@kernel function _chol_diag_clamp_kernel!(factor, p0::Int, f::Int, w::Int, epsc)
    j = @index(Global)
    @inbounds if j <= w
        idx = p0 + (j - 1) * f + j - 1
        d = real(factor[idx])
        # [0, epsc]: the kernel routes perturb an exact zero too (cuDSS semantics)
        (d >= zero(d)) & (d <= epsc) && (factor[idx] = epsc)
    end
end

function _factor_panel_c!(factor::AbstractVector{T}, stack::AbstractVector{T}, work::AbstractVector{T},
                          info::AbstractVector{Int32}, s::Int, p0::Int, f::Int, w::Int, c0::Int,
                          p::NamedTuple, epsc::Real = 0.0, vendor_plan = nothing) where {T}
    m = f - w
    P = reshape(view(factor, p0:(p0 + f * w - 1)), f, w)
    F11 = view(P, 1:w, 1:w)
    if epsc > 0
        # same-queue ordering covers every potrf impl (the CPU backend already ran
        # LAPACK straight after the assembly kernels before this PR): no host sync
        _chol_diag_clamp_kernel!(KernelAbstractions.get_backend(factor), 64)(factor, p0, f, w, real(T)(epsc);
                                                                             ndrange = w)
    end
    # the clamp handles input-diagonal tininess; a pivot that becomes tiny DURING the
    # elimination is caught after the fact by the sqrt(epsilon) factor-diagonal floor
    # inside _potrf_info_impl!, reported through info (the potrf route DETECTS where the
    # kernel routes perturb -- either way MadNLP gets its regularization signal, #127)
    dmin = sqrt(real(T)(epsc))
    # the offset-aware vendor potrf validates the pivots and folds its own status into `info[s]`
    mps = vendor_plan !== nothing && p.mps &&
          _offset_potrf_info!(KernelAbstractions.get_backend(factor), vendor_plan, info, s, F11, dmin)
    mps || _potrf_info_impl!(p.potrf, 'L', F11, info, s, dmin)
    m > 0 || return nothing
    F21 = view(P, (w + 1):f, 1:w)
    _trsm_impl!(p.trsm, 'R', 'L', 'C', 'N', one(T), F11, F21)
    c0 > 0 || return nothing                                  # no parent: nothing to update
    C = reshape(view(work, 1:(m * m)), m, m)
    _herk_impl!(p.herk, 'L', C, F21, -one(real(T)), zero(real(T)))
    pack_add!(stack, c0, work, m)
    return nothing
end

_check_ldlt_eltype(::Type{T}) where {T} = T <: LinearAlgebra.BlasFloat ||
    throw(NotSupportedError("LDLᵀ/LDLᴴ supports BLAS element types only, got $T"))

"""
    factorize!(numeric, symbolic, nzval; impl = :auto, opts = Options()) -> info::Int

Structures `"S"`/`"H"`: [`factorize_ldlt!`](@ref) with the pivoting options
`opts` (`impl` selects its regime-C GEMMs); structure `"G"`:
[`factorize_lu!`](@ref) (`impl` is not used). Both return `info` (nonzero only
for a zero pivot with `pivot_epsilon = 0`). Structures `"SPD"`/`"HPD"`:
multifrontal Cholesky `P A Pᵀ = L Lᴴ` on the device: `nzval` are the stored
values of A (same pattern, view and index base as the analysis) on the backend
of `numeric`, and `symbolic` has its maps on that backend
(`adapt(backend, symbolic, INT)`). For every launch group of the schedule,
in order: a regime-A group (budget class) is one [`factorize_subtrees!`](@ref)
launch (one workgroup per subtree: its fronts assembled, factored and
extend-added in local memory, panels and the root's contribution block written
to global memory); a regime-B group (width class `W ≤ 64`) is one
[`factorize_fronts_b!`](@ref) launch (fused assembly, `F11` Cholesky in local
memory, `trsm`, `syrk`/`herk` into the front's contribution block); a regime-C
group is one launch each of [`zero_fronts!`](@ref), [`scatter_A!`](@ref) and
[`extend_add!`](@ref) over its fronts, then per front [`potrf_info!`](@ref),
[`trsm!`](@ref) and [`herk!`](@ref)/[`syrk!`](@ref) (into the workspace, then
[`pack_add!`](@ref) into its packed contribution block) through the dense
interface (`impl` is passed on: `:auto`,
`:generic`, `:vendor`, `:ka`, resolved once per call; `:auto` means `:ka` when
the analysis used `factorization_alg = "algo1"`, no vendor calls). Then
[`cholesky_stats!`](@ref) and one read of the reduced status.

Returns `info = 0` on success, else the original column of the smallest
non-positive pivot of the factor (as [`ref_factorize!`](@ref)); fronts above a
failed one hold garbage. Uniform batch (`numeric.nbatch > 1`, PLAN §3.5): the
active members of `numeric` ([`set_members!`](@ref)) are factorized by the same
launches with the batch index as one more grid dimension (`nzval` holds the
values of every member, member after member), a regime-C front by
strided-batched `potrf`/`trsm`/`gemm` over each run of consecutive members
(vendor `potrf`/`trsm` on the member pointers built at allocation; per member
with `impl = :generic`); the return value is the first nonzero member `info`
(see [`member_info!`](@ref) for all of them). `opts.user_host_interrupt` is polled before every
launch group (a host read): when set, [`InterruptedError`](@ref) is raised and
the factor is incomplete. Structure `"SPD"` (real) or `"HPD"`. Nothing is
allocated on the device; the panels are bitwise reproducible for a fixed
`impl` and backend (regimes A and B are deterministic by construction).
"""
function factorize!(N::Numeric, S::Symbolic, nzval::AbstractVector; impl::Symbol = :auto, opts::Options = Options())
    _is_ldlt_structure(S.structure) && return factorize_ldlt!(N, S, nzval; impl, opts)
    S.structure == STRUCTURE_GENERAL && return factorize_lu!(N, S, nzval; opts)
    return factorize_cholesky!(N, S, nzval; impl, opts)
end

"""
    factorize_cholesky!(numeric, symbolic, nzval; impl = :auto, opts = Options()) -> info::Int

The Cholesky path of [`factorize!`](@ref) (structures `"SPD"` and `"HPD"`),
callable without compiling the LDLᵀ/LDLᴴ path ([`factorize_ldlt!`](@ref)).
"""
function factorize_cholesky!(N::Numeric{T}, S::Symbolic, nzval::AbstractVector; impl::Symbol = :auto,
                             opts::Options = Options()) where {T}
    _check_numeric(N, S, nzval)
    p = _front_impls(N, S, impl)
    plan = N.plan
    nodes = S.schedule.group_nodes
    flag = opts.user_host_interrupt
    # cuDSS pivot_epsilon semantics on the Cholesky path (issue #127): pivots in
    # (0, epsc] are statically perturbed to epsc so a near-singular SPD system
    # factors with bounded growth; nonpositive/NaN pivots still fail the front
    epsc = resolved_pivot_epsilon(opts, real(T))
    sub = function (a, c, lb)
        c > 0 && _launch_subtrees!(N, S, nzval, a, c, epsc, lb, Val(SUBTREE_WORKGROUP))   # as factorize_subtrees!
        return nothing
    end
    group = function (k, a, b)
        W = plan.group_width[k]
        if W > 0
            factorize_fronts_b!(N, S, nzval, a, b - a + 1, plan.group_maxchild[k], W, epsc)
        else
            zero_fronts!(N, S, a, b - a + 1)
            scatter_A!(N, S, nzval, a, b - a + 1)
            extend_add!(N, S, a, b - a + 1, plan.group_maxchild[k])
            for q in a:b
                _factor_front_c!(N, S, nodes[q], p, epsc)
            end
        end
        return nothing
    end
    _factorize_groups!(N, flag, sub, group)
    assemble_schur!(N, S, nzval)
    cholesky_stats!(N, S)
    return _numeric_info!(N, S, true)
end

# the launch loop of the numeric phase, shared by the three structures: the regime-A subtree groups (one launch per
# budget class, `launch_sub(first, count, Val(local_bytes))`), then the launch groups in plan order
# (`launch_group(k, first, last)`); `flag` is polled before every launch group
@inline function _factorize_groups!(N::Numeric, flag, launch_sub::F1, launch_group::F2) where {F1, F2}
    plan = N.plan
    for k in eachindex(plan.sub_first)
        _poll_interrupt(flag)
        a, b = plan.sub_first[k], plan.sub_last[k]
        _with_local_bytes(plan.sub_local[k]) do lb
            launch_sub(a, b - a + 1, lb)
        end
    end
    for k in eachindex(plan.group_first)
        _poll_interrupt(flag)
        launch_group(k, plan.group_first[k], plan.group_last[k])
    end
    return nothing
end

# the reduced `info` of the active members into `plan.info_host` (`read`: copied from the device, the phase's only
# host synchronization; else 0, a factorization that cannot fail) and the first nonzero one as an original column
function _numeric_info!(N::Numeric, S::Symbolic, read::Bool)
    plan = N.plan
    nb = N.nbatch
    if read
        ns = nsupernodes(S)
        if !_is_ldlt_structure(S.structure) && S.structure != STRUCTURE_GENERAL &&
           _host_reduce_cholesky_info(KernelAbstractions.get_backend(N.factor), nb)
            copyto!(plan.info_host, N.info)
            for k in 1:nb
                best = typemax(Int32)
                for s in 1:ns
                    fi = plan.info_host[(s - 1) * nb + k]
                    fi > 0 && (best = min(best, Int32(S.partition.super_ptr[s]) + fi - 1))
                end
                plan.info_host[ns * nb + k] = best == typemax(Int32) ? Int32(0) : best
            end
            copyto!(plan.info_host, 1, plan.info_host, ns * nb + 1, nb)
        else
            copyto!(plan.info_host, 1, N.info, ns * nb + 1, nb)
        end
    else
        for j in 1:plan.nact[]
            plan.info_host[plan.members_host[j]] = 0
        end
    end
    nb == 1 && return _original_column(S, plan.info_host[1])
    for j in 1:plan.nact[]
        k = Int(plan.members_host[j])
        r = _original_column(S, plan.info_host[k])
        r == 0 || return r
    end
    return 0
end

_original_column(S::Symbolic, k::Integer) = k == 0 ? 0 : S.partition.perm[k]

"""
    member_info!(info, numeric, symbolic) -> info

Write the `info` of the last [`factorize!`](@ref) of every active batch member
`k` into `info[k]` (the original column of the member's first failed pivot:
non-positive for Cholesky, zero with `pivot_epsilon = 0` for LDLᵀ/LDLᴴ and LU;
0 = success; inactive members keep their entries). Host data only: the
statuses were read by `factorize!`.
"""
function member_info!(info::AbstractVector{<:Integer}, N::Numeric, S::Symbolic)
    plan = N.plan
    for j in 1:plan.nact[]
        k = Int(plan.members_host[j])
        info[k] = _original_column(S, plan.info_host[k])
    end
    return info
end

factorize!(N::Numeric, S::Symbolic, A::CSR; impl::Symbol = :auto, opts::Options = Options()) =
    factorize!(N, S, vec(A.nzval); impl, opts)
