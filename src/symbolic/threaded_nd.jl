# Threaded nested dissection on the host: METIS_NodeND (the translation in metis_port.jl) with the two halves
# of a block of at least ND_SPAWN_MIN vertices ordered concurrently, at most `ntasks` blocks at a time. Each task draws from its own random
# stream, so the ordering is of METIS quality but not bitwise that of libmetis.
module ThreadedND

using Random
import ..MetisPort
const MP = MetisPort

# blocks at least this large have their halves ordered on separate tasks
const ND_SPAWN_MIN = Ref(2_000)

_copy_ctrl(c::MP.CtrlT) = MP.CtrlT(c.ctype, c.rtype, c.iptype, c.nseps, c.niter, c.ufactor, c.compress, c.ccorder,
                                   c.pfactor, c.no2hop, c.seed, c.CoarsenTo, c.maxvwgt, c.ubfactors, copy(c.pijbm))

function _spawn(ctrl::MP.CtrlT, g::MP.GraphT, order::Vector{Int}, lv::Int, ntasks::Int)
    c = _copy_ctrl(ctrl)
    return Threads.@spawn begin
        Random.seed!(Random.TaskLocalRNG(), UInt32(hash((g.nvtxs, lv)) % UInt32))
        dissect!(c, g, order, lv, ntasks)
    end
end

# MlevelNestedDissection! with the halves of a large enough block on their own tasks, the spawned half taking
# half of the `ntasks` budget; a block with a budget of 1 is ordered on its task alone. The halves write
# disjoint ranges of `order`, and `graph`'s arrays go back to the buffer pool
function dissect!(ctrl::MP.CtrlT, graph::MP.GraphT, order::Vector{Int}, lastvtx::Int, ntasks::Int)
    if ntasks <= 1 || graph.nvtxs < ND_SPAWN_MIN[]
        MP.MlevelNestedDissection!(ctrl, graph, order, lastvtx; release = true)
        return nothing
    end
    MP.MlevelNodeBisectionMultiple!(ctrl, graph)
    label, bndind = graph.label, graph.bndind
    for i in 0:(graph.nbnd - 1)
        lastvtx -= 1
        order[label[bndind[i + 1] + 1] + 1] = lastvtx
    end
    lgraph, rgraph = MP.SplitGraphOrder(ctrl, graph)
    MP.release_graph!(graph)
    ltask = nothing
    lt = ntasks ÷ 2
    if lgraph.nvtxs > MP.MMDSWITCH && lgraph.nedges > 0
        ltask = _spawn(ctrl, lgraph, order, lastvtx - rgraph.nvtxs, lt)
    else
        MP.MMDOrder!(ctrl, lgraph, order, lastvtx - rgraph.nvtxs)
        MP.release_graph!(lgraph)
    end
    if rgraph.nvtxs > MP.MMDSWITCH && rgraph.nedges > 0
        dissect!(ctrl, rgraph, order, lastvtx, ntasks - lt)
    else
        MP.MMDOrder!(ctrl, rgraph, order, lastvtx)
        MP.release_graph!(rgraph)
    end
    ltask === nothing || wait(ltask)
    return nothing
end

# 0-based CSR adjacency of the pattern of the symmetric `A` without its diagonal
function adjacency(A)
    n = size(A, 1)
    rws = MP.SparseArrays.rowvals(A)
    cp = MP.SparseArrays.getcolptr(A)
    xadj = Vector{Int}(undef, n + 1)
    xadj[1] = 0
    Threads.@threads for j in 1:n
        d = 0
        for p in cp[j]:(cp[j + 1] - 1)
            d += rws[p] != j
        end
        xadj[j + 1] = d
    end
    cumsum!(xadj, xadj)
    adjncy = Vector{Int}(undef, xadj[n + 1])
    Threads.@threads for j in 1:n
        q = xadj[j]
        for p in cp[j]:(cp[j + 1] - 1)
            i = rws[p]
            if i != j
                q += 1
                adjncy[q] = i - 1
            end
        end
    end
    return xadj, adjncy
end

# CompressGraph merges a vertex only into one with an equal open or closed neighborhood, so the compressed
# graph keeps at least distinct(open) + distinct(closed) - n vertices; false when that bound already rules
# compression out, which spares the serial pass
function may_compress(xadj::Vector{Int}, adjncy::Vector{Int})
    n = length(xadj) - 1
    hopen = Vector{UInt64}(undef, n)
    hclosed = Vector{UInt64}(undef, n)
    Threads.@threads for i in 1:n
        h = hash(xadj[i + 1] - xadj[i])
        for p in (xadj[i] + 1):xadj[i + 1]
            h += hash(adjncy[p])
        end
        hopen[i] = h
        hclosed[i] = h + hash(i - 1)
    end
    kept = _count_distinct(hopen) + _count_distinct(hclosed) - n
    return kept < MP.COMPRESSION_FRACTION * n
end

function _count_distinct(h::Vector{UInt64})
    sort!(h)
    c = isempty(h) ? 0 : 1
    for i in 2:length(h)
        c += h[i] != h[i - 1]
    end
    return c
end

"""
    nodend(A; ntasks = Threads.nthreads(), vwgt = nothing, nseps = -1, ufactor = -1, seed = -1) -> (perm, iperm)

Nested dissection of the symmetric pattern of `A` (diagonal ignored), 1-based, as `METIS_NodeND` with the
OMETIS defaults and the given vertex weights, number of separators per split and imbalance; the halves of
large blocks are ordered on separate tasks, at most `ntasks` blocks at a time.
"""
function nodend(A; ntasks::Integer = Threads.nthreads(), vwgt::Union{Nothing, AbstractVector{<:Integer}} = nothing,
                nseps::Integer = -1, ufactor::Integer = -1, seed::Integer = -1)
    MP.init_libmetis!()
    n = size(A, 1)
    n == 0 && return Int[], Int[]
    xadj, adjncy = adjacency(A)
    uf = ufactor >= 1 ? Int(ufactor) : 200
    ctrl = MP.CtrlT(MP.METIS_CTYPE_SHEM, MP.METIS_RTYPE_SEP1SIDED, MP.METIS_IPTYPE_EDGE,
                    nseps >= 1 ? Int(nseps) : 1, 10, uf, true, false, 0.0, false, Int(seed), 100, 0,
                    Float32(Float64(Float32(1.0 + 0.001 * uf)) + 0.0000499), Float32[])
    MP.RNG_TASK[] = true
    MP.InitRandom(ctrl.seed)
    vw = vwgt === nothing ? nothing : Vector{Int}(vwgt)
    nnvtxs = 0
    graph = nothing
    cptr, cind = Int[], Int[]
    ctrl.compress = may_compress(xadj, adjncy)
    if ctrl.compress
        cptr = Vector{Int}(undef, n + 1)
        cind = Vector{Int}(undef, n)
        graph = MP.CompressGraph(n, xadj, adjncy, vw, cptr, cind)
        if graph === nothing
            ctrl.compress = false
        else
            nnvtxs = graph.nvtxs
            n / nnvtxs > 1.5 && ctrl.nseps == 1 && (ctrl.nseps = 2)
        end
    end
    graph === nothing && (graph = MP.SetupGraph(n, xadj, adjncy, vw))
    iperm = Vector{Int}(undef, n)
    perm = Vector{Int}(undef, n)
    dissect!(ctrl, graph, iperm, graph.nvtxs, max(1, Int(ntasks)))
    if ctrl.compress
        for i in 0:(nnvtxs - 1)
            perm[iperm[i + 1] + 1] = i
        end
        l = 0
        for ii in 0:(nnvtxs - 1)
            i = perm[ii + 1]
            for j in cptr[i + 1]:(cptr[i + 2] - 1)
                iperm[cind[j + 1] + 1] = l
                l += 1
            end
        end
    end
    for i in 0:(n - 1)
        perm[iperm[i + 1] + 1] = i
    end
    return perm .+ 1, iperm .+ 1
end

end # module
