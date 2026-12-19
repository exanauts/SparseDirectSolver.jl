# SoftFloat64 on MadNLP master (MadCore 0.12) for GPU backends whose vendor sparse libraries do not
# take the element type (cuSPARSE, oneMKL): master's atomic-free MtlSparseMatrixCSC, generalized to
# any device vector type, routed in by element type. SparseDirectSolver is master's SDSSolver.
module MadCoreKA

using GPUArrays, SparseArrays, LinearAlgebra
import KernelAbstractions as KA
import KernelAbstractions: @kernel, @index, @Const
import MadCore
import SparseDirectSolver

_todev(ref::AbstractVector, x::AbstractVector) = (d = similar(ref, eltype(x), length(x)); copyto!(d, x); d)

struct KASparseMatrixCSC{Tv, Ti, V <: AbstractVector{Tv}, I <: AbstractVector{Ti}} <: GPUArrays.AbstractGPUSparseMatrixCSC{Tv, Ti}
    colPtr::I
    rowVal::I
    nzVal::V
    dims::NTuple{2, Int}
    rowPtr::I
    colIdx::I
    perm::I      # the k-th entry in compressed rows is nzVal[perm[k]]
end
function KASparseMatrixCSC(colptr::AbstractVector, rowval::AbstractVector, nzval::AbstractVector{Tv}, dims) where {Tv}
    Ti = eltype(colptr)
    cp, rv = Array(colptr), Array(rowval)
    m, n = dims
    rows = copy(transpose(SparseMatrixCSC(m, n, cp, rv, collect(Ti, 1:length(rv)))))
    d(x) = _todev(nzval isa AbstractVector ? colptr : colptr, Ti.(x))
    return KASparseMatrixCSC(d(cp), d(rv), nzval, (Int(m), Int(n)), d(rows.colptr), d(rows.rowval), d(rows.nzval))
end
Base.size(A::KASparseMatrixCSC) = A.dims
SparseArrays.nnz(A::KASparseMatrixCSC) = length(A.nzVal)
SparseArrays.nonzeros(A::KASparseMatrixCSC) = A.nzVal
Base.copy(A::KASparseMatrixCSC) = KASparseMatrixCSC(copy(A.colPtr), copy(A.rowVal), copy(A.nzVal), A.dims,
                                                    copy(A.rowPtr), copy(A.colIdx), copy(A.perm))
SparseArrays.SparseMatrixCSC(A::KASparseMatrixCSC) = SparseMatrixCSC(A.dims..., Array(A.colPtr), Array(A.rowVal), Array(A.nzVal))

@kernel function _rows_mul_kernel!(y, @Const(rowptr), @Const(colidx), @Const(perm), @Const(nzval), @Const(x), alpha, beta, beta0::Bool)
    i = @index(Global)
    s = zero(eltype(y))
    @inbounds for k in rowptr[i]:(rowptr[i + 1] - 1)
        s += nzval[perm[k]] * x[colidx[k]]
    end
    @inbounds y[i] = beta0 ? alpha * s : alpha * s + beta * y[i]
end
@kernel function _columns_mul_kernel!(y, @Const(colptr), @Const(rowval), @Const(nzval), @Const(x), alpha, beta, beta0::Bool)
    j = @index(Global)
    s = zero(eltype(y))
    @inbounds for k in colptr[j]:(colptr[j + 1] - 1)
        s += nzval[k] * x[rowval[k]]
    end
    @inbounds y[j] = beta0 ? alpha * s : alpha * s + beta * y[j]
end
function LinearAlgebra.mul!(y::AbstractVector{T}, A::KASparseMatrixCSC{T}, x::AbstractVector, alpha::Number, beta::Number) where {T}
    size(A, 1) == 0 && return y
    _rows_mul_kernel!(KA.get_backend(y))(y, A.rowPtr, A.colIdx, A.perm, A.nzVal, x, T(alpha), T(beta), iszero(beta); ndrange = size(A, 1))
    return y
end
function LinearAlgebra.mul!(y::AbstractVector{T}, At::Union{Adjoint{<:Any, <:KASparseMatrixCSC{T}}, Transpose{<:Any, <:KASparseMatrixCSC{T}}},
                            x::AbstractVector, alpha::Number, beta::Number) where {T}
    A = parent(At)
    size(A, 2) == 0 && return y
    _columns_mul_kernel!(KA.get_backend(y))(y, A.colPtr, A.rowVal, A.nzVal, x, T(alpha), T(beta), iszero(beta); ndrange = size(A, 2))
    return y
end

"""
    install!(DV, T)

Build MadCore's device sparse matrices with element type `T` on vector type `DV` as `KASparseMatrixCSC`,
sort tuple vectors on the host, and let master's `SDSSolver` accept `T`.
"""
function install!(DV, T)
    SDSExt = Base.get_extension(MadCore, :MadCoreSDSExt)
    @eval begin
        MadCore._get_sparse_csc(dims, colptr::$DV, rowval::$DV, nzval::$DV{$T}) = KASparseMatrixCSC(colptr, rowval, nzval, dims)
        MadCore.is_supported(::Type{$(SDSExt.SDSState)}, ::Type{$T}) = true
    end
    return nothing
end
function install_tuple_sorts!(DV)
    @eval begin
        MadCore._sort_tuples!(v::$DV; kw...) = (length(v) > 0 && copyto!(v, sort!(Array(v); kw...)); v)
        MadCore._sortperm_tuples(v::$DV; kw...) = _todev(v, sortperm(Array(v); kw...))
        MadCore._permute_tuples!(v::$DV, p::$DV) = (length(v) > 0 && copyto!(v, v[p]); v)
    end
end

end
