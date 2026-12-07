########################################
# Gate-specific kernels, qudit-major   #
########################################
#
# The generic kernels take the gate matrix `F` as run-time data: a full
# `2K × 2K` product and the general phase formula per generator. Each named
# gate changes at most two of its `2K` target columns per block, and its phase
# and `xdotz_cache` deltas have short closed forms. On a qudit-major tableau
# `apply!` therefore runs the named gates through the kernels below (unpacked
# storage here, packed storage in src/apply_bits.jl) and never builds a
# `PreparedClifford`.
#
# The closed forms follow from `_clifford_data` and the phase evaluators of
# src/apply_clifford.jl (`φ = a·v + inv2 [x'·z' − x·z − D·v]` at odd `d`,
# `Δ = a·v + 2 Σ_{i<j} Q_ij v_i v_j` mod 4 at `d = 2`). With `(x, z)` the
# exponents of a generator on the target, or `(x1, x2, z1, z2)` on the two
# targets, `am` the reduced coefficient, and every expression mod `d` (mod 4
# for a qubit phase):
#
#   gate               exponents                      phase delta          cache delta
#                                                     odd d     d = 2      odd d    d = 2
#   Fourier            x' = −z, z' = x                −x z      2 x z      −2 x z   0
#   Phase              z' = z + x                     C(x, 2)   x          x²       x
#   Multiplier         x' = am x, z' = am⁻¹ z         0         0          0        0
#   PauliGate(x0, z0)  unchanged                      z0 x − x0 z          0        0
#                                                     (2 (z0 x + x0 z) at d = 2)
#   SUM(c, t)          x_t' = x_t + am x_c,           0         0          0        0
#                      z_c' = z_c − am z_t
#   CPhase             z1' = z1 + am x2,              am x1 x2  2 am x1 x2 2 am x1 x2  0
#                      z2' = z2 + am x1
#   SWAP               the two qudits exchanged       0         0          0        0
#
# The cache delta is the change of `x·z` on the targets; a `StabilizerTableau`
# has no cache to update, and the destabilizer block of a `DestabilizerTableau`
# takes the exponent update alone.
#
# The column updates are the primitives of src/modular.jl, which pick their
# tier per call, and for a multiply on `Int` columns the lane loops below. Phase and cache deltas are formed, reduced, in column 1 of
# `coeff_workspace` (element type `E`) and added into the `Int` vectors by
# `_qm_add_deltas!`, as in the generic qudit-major kernel: an `Int` store in a
# loop over `E` columns forces `Int`-width vectors on the whole loop.
#
# Results are identical to the generic path, which stays the reference:
# `_apply_prepared!(tab, _prepare(g, …))`. test/named_gate_kernels.jl compares
# the two after every call.
#
# Generator-major tableaux keep the generic kernels. A per-generator loop for
# `SUM`, the gate with the least arithmetic, ran 1.3–2.0 times faster than the
# generic kernel on unpacked storage and 0.3–0.9 times as fast on packed
# storage (n = 64 and 1024, i7-13700).

@noinline _throw_clifford_target(t::Int, n::Int) = throw(ArgumentError(
    "Clifford target $t is outside the register 1:$n."))

# Bounds only: a named gate's constructor already makes its targets positive
# and distinct. The message is that of `_validate_targets`.
@inline function _check_named_targets(g::_NamedClifford, n::Int)
    for t in _clifford_targets(g)
        (1 <= t <= n) || _throw_clifford_target(t, n)
    end
    return nothing
end

# Whether the gate-specific kernels serve `tab`'s storage at its dimension.
# Packed and narrow storage always: their primitives are exact for every `d`
# the element type admits. `Int` storage needs the products `a * src` and the
# sums `dst + a * src` of the `Int` primitives to fit, which the fast tier of
# a two-qudit gate guarantees (`4 (d-1)^2 <= typemax(Int)`); past it the
# generic kernel runs its overflow-safe tier.
@inline _named_kernel_tier(tab::AbstractTableau) =
    tab isa _BitTableau || _entry_eltype(tab) !== Int || clifford_fast_dots(4, tab.d)

function apply!(tab::AbstractTableau, g::_NamedClifford)
    _check_named_targets(g, tab.n)
    L = _layout_marker(tab)
    if L isa QuditMajor && _named_kernel_tier(tab)
        # Resolved before anything is written, so an invalid parameter throws
        # with the tableau unchanged.
        r = _named_residues(g, tab.d, tab.inversemod)
        _before_gate!(tab, L, _clifford_targets(g))
        return _named_apply!(tab, L, g, r)
    end
    prep = _prepare(g, tab.d, tab.inversemod, tab.storephase)
    return _apply_prepared!(tab, prep)
end

########################################
# Column loops                         #
########################################

@inline _named_xcol(b::_QMBlock, q::Int, m::Int) = view(b.x, 1:m, q)
@inline _named_zcol(b::_QMBlock, q::Int, m::Int) = view(b.z, 1:m, q)

# `p mod d` in an unsigned lane type `W` of `B` bits, for `p < 2^B` and
# `2 <= d <= 2^(B-1)`, from the high half of one widened product. With
# `M = floor(2^B / d)` (`_mulhi_constant`), `q = floor(p M / 2^B)` is
# `floor(p / d)` or one less, because `p M / 2^B > p/d − p/2^B > p/d − 1`. So
# `r = p − q d` lies in `[0, 2d)`, and `min(r, r − d)` in unsigned arithmetic
# is `r mod d`, since `2d <= 2^B`. The product `p M < 2^(2B)` is formed in
# `widen(W)`, never in `Int`, so the loops are the same on a 32-bit host.
@inline _mulhi_constant(::Type{W}, d::Int) where {W<:Unsigned} =
    ((one(widen(W)) << (8 * sizeof(W))) ÷ (d % widen(W))) % W

@inline function _mulhi_reduce(p::W, M::W, dW::W) where {W<:Unsigned}
    q = ((widen(p) * widen(M)) >> (8 * sizeof(W))) % W
    r = p - q * dW
    return min(r, r - dW)
end

# The lane of an `Int` column: every value the loops below form is at most
# `(d-1) + (d-1)^2 = d (d-1)`, which is below 2^32 for `d <= 2^16` and fits
# `Int` on the fast tier (`_named_kernel_tier`). The 32-bit lane vectorizes
# its widened product; the word-sized one is one multiply-high per entry.
const _NAMED_LANE32_MAX = 1 << 16
@inline _named_lane32(d::Int) = d <= _NAMED_LANE32_MAX

# The primitives of `src/modular.jl` behind one name each. Narrow storage
# forwards to them, and so does `Int` storage for the multipliers they serve
# without a multiply (0, 1 and d − 1). For any other multiplier the `Int`
# primitives reduce in 64-bit lanes or, past their Barrett table, with one
# `mod` per entry; the lanes above take 0.6 and 0.4 of those times (d = 31
# and d = 1000003, 4096 entries). Inputs are reduced, `0 <= a < d`, and `dst`
# and `src` do not alias, as the primitives require.
@inline _named_wide(::Type{Int}, a::Int, d::Int) = !(a <= 1 || a == d - 1)
@inline _named_wide(::Type{<:_NarrowEltype}, ::Int, ::Int) = false

@inline function _addmul_lane!(::Type{W}, dst::AbstractVector{Int},
                               src::AbstractVector{Int}, a::Int, d::Int) where {W<:Unsigned}
    M = _mulhi_constant(W, d)
    aW = a % W
    dW = d % W
    @inbounds @simd ivdep for j in eachindex(dst)
        dst[j] = _mulhi_reduce((dst[j] % W) + aW * (src[j] % W), M, dW) % Int
    end
    return dst
end

@inline function _mulcopy_lane!(::Type{W}, dst::AbstractVector{Int},
                                src::AbstractVector{Int}, a::Int, d::Int) where {W<:Unsigned}
    M = _mulhi_constant(W, d)
    aW = a % W
    dW = d % W
    @inbounds @simd ivdep for j in eachindex(dst)
        dst[j] = _mulhi_reduce(aW * (src[j] % W), M, dW) % Int
    end
    return dst
end

@inline function _scale_lane!(::Type{W}, dst::AbstractVector{Int}, a::Int,
                              d::Int) where {W<:Unsigned}
    M = _mulhi_constant(W, d)
    aW = a % W
    dW = d % W
    @inbounds @simd for j in eachindex(dst)
        dst[j] = _mulhi_reduce(aW * (dst[j] % W), M, dW) % Int
    end
    return dst
end

@inline function _named_addmul!(dst::AbstractVector{E}, src::AbstractVector{E}, a::Int,
                                d::Int) where {E<:_StorageEltype}
    _named_wide(E, a, d) || return addmul_mod!(dst, src, a, d)
    return _named_lane32(d) ? _addmul_lane!(UInt32, dst, src, a, d) :
                              _addmul_lane!(UInt, dst, src, a, d)
end

@inline _named_submul!(dst::AbstractVector{E}, src::AbstractVector{E}, a::Int,
                       d::Int) where {E<:_StorageEltype} =
    a == 0 ? dst : _named_addmul!(dst, src, d - a, d)

@inline function _named_mulcopy!(dst::AbstractVector{E}, src::AbstractVector{E}, a::Int,
                                 d::Int) where {E<:_StorageEltype}
    _named_wide(E, a, d) || return mulcopy_mod!(dst, src, a, d)
    return _named_lane32(d) ? _mulcopy_lane!(UInt32, dst, src, a, d) :
                              _mulcopy_lane!(UInt, dst, src, a, d)
end

@inline function _named_scale!(dst::AbstractVector{E}, a::Int,
                               d::Int) where {E<:_StorageEltype}
    _named_wide(E, a, d) || return scale_mod!(dst, a, d)
    return _named_lane32(d) ? _scale_lane!(UInt32, dst, a, d) :
                              _scale_lane!(UInt, dst, a, d)
end

# `dst = 2 dst mod d` for reduced entries at odd `d`: an add and a conditional
# subtract, in the element type when `2 (d-1)` fits it.
@inline function _named_double!(dst::AbstractVector{E}, d::Int) where {E<:_StorageEltype}
    (E === Int || 2 * (d - 1) <= typemax(E)) || return scale_mod!(dst, 2, d)
    dE = d % E
    @inbounds @simd for j in eachindex(dst)
        r = dst[j] + dst[j]
        dst[j] = ifelse(r >= dE, r - dE, r)
    end
    return dst
end

# `dst = u .* v mod d`, entry by entry, at odd `d`. `u` and `v` are reduced and
# may be the same vector; `dst` aliases neither. `u v <= (d-1)^2 < 2^B` for
# the lane `W` of `B` bits.
@inline function _mulcols_lane!(::Type{W}, dst::AbstractVector{E}, u::AbstractVector{E},
                                v::AbstractVector{E}, d::Int) where {W<:Unsigned,E}
    M = _mulhi_constant(W, d)
    dW = d % W
    @inbounds @simd ivdep for j in eachindex(dst)
        dst[j] = _mulhi_reduce((u[j] % W) * (v[j] % W), M, dW) % E
    end
    return dst
end

# `dst = C(x, 2) mod d` at odd `d`, with `C(x, 2) = x (x-1) / 2` an exact
# integer below `2^B`. At `x = 0` the wrapped factor `x - 1` is multiplied by
# zero.
@inline function _choose2_lane!(::Type{W}, dst::AbstractVector{E}, x::AbstractVector{E},
                                d::Int) where {W<:Unsigned,E}
    M = _mulhi_constant(W, d)
    dW = d % W
    @inbounds @simd ivdep for j in eachindex(dst)
        xv = x[j] % W
        dst[j] = _mulhi_reduce((xv * (xv - one(W))) >> 1, M, dW) % E
    end
    return dst
end

# The lane: `widen(E)` for narrow storage, and for `Int` the 32-bit lane up to
# `_NAMED_LANE32_MAX`. `d = 2` takes `&` for the product.
@inline function _mulcols_mod!(dst::AbstractVector{E}, u::AbstractVector{E},
                               v::AbstractVector{E}, d::Int) where {E<:_StorageEltype}
    if d == 2
        @inbounds @simd ivdep for j in eachindex(dst)
            dst[j] = u[j] & v[j]
        end
        return dst
    end
    E === Int || return _mulcols_lane!(widen(E), dst, u, v, d)
    return _named_lane32(d) ? _mulcols_lane!(UInt32, dst, u, v, d) :
                              _mulcols_lane!(UInt, dst, u, v, d)
end

@inline function _choose2_mod!(dst::AbstractVector{E}, x::AbstractVector{E},
                               d::Int) where {E<:_StorageEltype}
    E === Int || return _choose2_lane!(widen(E), dst, x, d)
    return _named_lane32(d) ? _choose2_lane!(UInt32, dst, x, d) :
                              _choose2_lane!(UInt, dst, x, d)
end

# Exchange two columns that do not alias.
@inline function _swap_cols!(a::AbstractVector{E}, b::AbstractVector{E}) where {E}
    @inbounds @simd ivdep for j in eachindex(a)
        t = a[j]
        a[j] = b[j]
        b[j] = t
    end
    return nothing
end

# The Fourier gate on the X and Z columns of one qudit: `x' = −z`, `z' = x`.
@inline function _fourier_cols!(x::AbstractVector{E}, z::AbstractVector{E},
                                d::Int) where {E}
    dE = d % E
    @inbounds @simd ivdep for j in eachindex(x)
        xv = x[j]
        zv = z[j]
        x[j] = ifelse(zv == zero(E), zero(E), dE - zv)
        z[j] = xv
    end
    return nothing
end

# `v[j] = (v[j] + 2 w[j]) mod 4` for bits `w`: a qubit phase delta that is 0 or 2.
@inline function _qm_add_twice_mod4!(v::Vector{Int}, w::AbstractVector, m::Int)
    @inbounds @simd for j in 1:m
        v[j] = (v[j] + 2 * Int(w[j])) & 3
    end
    return nothing
end

########################################
# Exponent updates of one block        #
########################################
#
# `_named_block!(b, m, d, g, r)` applies the gate to the first `m` generators
# of the qudit-major block `b`, with `r = _named_residues(g, …)`. The columns
# of one call belong to different qudits or to different arrays (`b.x` and
# `b.z`), so `dst` and `src` never alias.

@inline function _named_block!(b::_QMBlock, m::Int, d::Int, g::Fourier, ::Tuple{})
    _fourier_cols!(_named_xcol(b, g.qudit, m), _named_zcol(b, g.qudit, m), d)
    return nothing
end

@inline function _named_block!(b::_QMBlock, m::Int, d::Int, g::Phase, ::Tuple{})
    _named_addmul!(_named_zcol(b, g.qudit, m), _named_xcol(b, g.qudit, m), 1, d)
    return nothing
end

@inline function _named_block!(b::_QMBlock, m::Int, d::Int, g::Multiplier,
                               r::NTuple{2,Int})
    _named_scale!(_named_xcol(b, g.qudit, m), r[1], d)
    _named_scale!(_named_zcol(b, g.qudit, m), r[2], d)
    return nothing
end

@inline _named_block!(::_QMBlock, ::Int, ::Int, ::PauliGate, ::NTuple{2,Int}) = nothing

@inline function _named_block!(b::_QMBlock, m::Int, d::Int, g::SUM, r::Tuple{Int})
    c, t = g.control, g.target
    _named_addmul!(_named_xcol(b, t, m), _named_xcol(b, c, m), r[1], d)
    _named_submul!(_named_zcol(b, c, m), _named_zcol(b, t, m), r[1], d)
    return nothing
end

@inline function _named_block!(b::_QMBlock, m::Int, d::Int, g::CPhase, r::Tuple{Int})
    q1, q2 = g.qudit1, g.qudit2
    _named_addmul!(_named_zcol(b, q1, m), _named_xcol(b, q2, m), r[1], d)
    _named_addmul!(_named_zcol(b, q2, m), _named_xcol(b, q1, m), r[1], d)
    return nothing
end

@inline function _named_block!(b::_QMBlock, m::Int, d::Int, g::SWAP, ::Tuple{})
    q1, q2 = g.qudit1, g.qudit2
    _swap_cols!(_named_xcol(b, q1, m), _named_xcol(b, q2, m))
    _swap_cols!(_named_zcol(b, q1, m), _named_zcol(b, q2, m))
    return nothing
end

########################################
# Phase and cache deltas               #
########################################
#
# `_named_deltas!(tab, b, m, d, phase, cache, g, r)` adds the gate's phase
# deltas into `phase` and its `x·z` deltas into `cache` (either may be
# `nothing`), reading the stabilizer block `b` BEFORE its exponents are
# updated. Every value a primitive receives is reduced, and the workspace
# column aliases no block column.

@inline _named_deltas!(::AbstractTableau, ::_QMBlock, ::Int, ::Int, phase, cache,
                       ::Union{Multiplier,SUM,SWAP}, ::Tuple) = nothing

# `t = x z`; phase −t and cache −2t at odd `d`, phase 2t at `d = 2`.
@inline function _named_deltas!(tab::AbstractTableau, b::_QMBlock, m::Int, d::Int,
                                phase, cache, g::Fourier, ::Tuple{})
    (phase === nothing && (cache === nothing || d == 2)) && return nothing
    w = view(tab.coeff_workspace, 1:m, 1)
    _mulcols_mod!(w, _named_xcol(b, g.qudit, m), _named_zcol(b, g.qudit, m), d)
    if d == 2
        _qm_add_twice_mod4!(phase, w, m)
        return nothing
    end
    # `w` becomes −t; the cache then takes it twice.
    _named_scale!(w, d - 1, d)
    phase === nothing || _qm_add_deltas!(phase, w, m, d)
    if cache !== nothing
        _named_double!(w, d)
        _qm_add_deltas!(cache, w, m, d)
    end
    return nothing
end

# Cache `x²`, phase `C(x, 2) = (x² − x) / 2`; both are `x` at `d = 2`.
@inline function _named_deltas!(tab::AbstractTableau, b::_QMBlock, m::Int, d::Int,
                                phase, cache, g::Phase, ::Tuple{})
    (phase === nothing && cache === nothing) && return nothing
    x = _named_xcol(b, g.qudit, m)
    if d == 2
        phase === nothing || _qm_add_deltas!(phase, x, m, 4)
        cache === nothing || _qm_add_deltas!(cache, x, m, 2)
        return nothing
    end
    w = view(tab.coeff_workspace, 1:m, 1)
    if phase === nothing
        _mulcols_mod!(w, x, x, d)
        _qm_add_deltas!(cache, w, m, d)
        return nothing
    end
    # One reduction serves both: `x² = 2 C(x, 2) + x`.
    _choose2_mod!(w, x, d)
    _qm_add_deltas!(phase, w, m, d)
    if cache !== nothing
        _named_double!(w, d)
        _named_addmul!(w, x, 1, d)
        _qm_add_deltas!(cache, w, m, d)
    end
    return nothing
end

# `z0 x − x0 z` at odd `d`; twice the bit `z0 x + x0 z` at `d = 2`, where
# `submul_mod!` is an XOR.
@inline function _named_deltas!(tab::AbstractTableau, b::_QMBlock, m::Int, d::Int,
                                phase, cache, g::PauliGate, r::NTuple{2,Int})
    x0, z0 = r
    (phase === nothing || (x0 == 0 && z0 == 0)) && return nothing
    w = view(tab.coeff_workspace, 1:m, 1)
    _named_mulcopy!(w, _named_xcol(b, g.qudit, m), z0, d)
    _named_submul!(w, _named_zcol(b, g.qudit, m), x0, d)
    if d == 2
        _qm_add_twice_mod4!(phase, w, m)
    else
        _qm_add_deltas!(phase, w, m, d)
    end
    return nothing
end

# `t = am x1 x2`; phase t and cache 2t at odd `d`, phase 2t at `d = 2`.
@inline function _named_deltas!(tab::AbstractTableau, b::_QMBlock, m::Int, d::Int,
                                phase, cache, g::CPhase, r::Tuple{Int})
    am = r[1]
    (am == 0 || (phase === nothing && (cache === nothing || d == 2))) && return nothing
    w = view(tab.coeff_workspace, 1:m, 1)
    _mulcols_mod!(w, _named_xcol(b, g.qudit1, m), _named_xcol(b, g.qudit2, m), d)
    if d == 2
        _qm_add_twice_mod4!(phase, w, m)
        return nothing
    end
    _named_scale!(w, am, d)
    phase === nothing || _qm_add_deltas!(phase, w, m, d)
    if cache !== nothing
        _named_double!(w, d)
        _qm_add_deltas!(cache, w, m, d)
    end
    return nothing
end

########################################
# The whole gate                       #
########################################

@inline _named_duals!(::AbstractTableau, ::QuditMajor, ::Int, ::Int, g, r) = nothing

@inline function _named_duals!(tab::DestabilizerTableau, L::QuditMajor, m::Int, d::Int,
                               g, r)
    _named_block!(_destab(tab, L), m, d, g, r)
    return nothing
end

# One named gate on an unpacked qudit-major tableau, for targets and residues
# already checked: the deltas from the old stabilizer exponents, then the
# stabilizer block, then the destabilizer block. Not inlined into `apply!`, for
# the reason given at `_apply_columns!`. With no active generator there is
# nothing to update, and the `@turbo` loops of the `Int` primitives are not
# entered with an empty range.
@noinline function _named_apply!(tab::AbstractTableau, L::QuditMajor, g::_NamedClifford,
                                 r::Tuple)
    m = tab.m
    if m != 0
        d = tab.d
        stab = _stab(tab, L)
        cache = _qm_cache(tab)
        if tab.storephase
            _named_deltas!(tab, stab, m, d, _phase(tab), cache, g, r)
        else
            _named_deltas!(tab, stab, m, d, nothing, cache, g, r)
        end
        _named_block!(stab, m, d, g, r)
        _named_duals!(tab, L, m, d, g, r)
    end
    tab.iscanonical = false
    return tab
end
