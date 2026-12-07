########################################
# Packed qubit gate kernels            #
########################################
#
# A gate on packed storage runs bit-sliced: bit `k` of every word is one
# generator, so one pass of `_bit_gate_core` over `2K` words applies the gate
# to 64 generators at once. The gate's data become words that are all ones or
# zero (`_BitPrep`), so every product of the `d = 2` arithmetic is an `&` and
# every sum mod 2 a `⊻`:
#
# - the new coordinates are `o_i = ⊻_k F[k][i] & v_k`, the formula of `_matvec`;
# - the phase delta is `_phase_qubit_closed`, `a·v + 2 Σ_{i<j} Q_ij v_i v_j`
#   mod 4, kept as two planes `(l, h)` (`delta = l + 2h`). Adding `a_i v_i`
#   adds its low bit to `l` and its high bit, plus the carry out of `l`, to
#   `h`; the cross terms land in `h` only;
# - the `xdotz_cache` delta of a `DestabilizerTableau` is the change of the
#   parity of `x·z` over the targets.
#
# The phase and the cache are bit planes indexed by generator in both layouts,
# so each takes one word update per 64 generators: `p0' = p0 ⊻ l` and
# `p1' = p1 ⊻ h ⊻ (p0 & l)` for the phase, `c' = c ⊻ delta` for the cache.
#
# Qudit-major, word `w` of the `2K` target columns holds the coordinates of
# generators `64(w-1)+1 … 64w`, so one SIMD loop over the words streams the
# gate. Generator-major, each batch of 64 generators gathers its target bits
# into one word per coordinate, runs the same core, and flips the bits that
# changed.
#
# Every output word is an `&` with an input word, so generators whose target
# bits are all zero (capacity generators, the bits past `n`) stay zero, and so
# do their phase and cache bits.

# The gate data of a `PreparedClifford`, as words that are all ones (an odd
# entry) or zero. `F[i][k]` is entry `k` of row `i`, so output `i` is
# `⊻_k F[i][k] & v_k`; `a0`/`a1` are bits 0 and 1 of the phase coefficients
# mod 4, and `Q` the cross terms of `_qubit_cross_bits`.
struct _BitPrep{K,S}
    targets::NTuple{K,Int}
    F::NTuple{S,NTuple{S,UInt64}}
    a0::NTuple{S,UInt64}
    a1::NTuple{S,UInt64}
    Q::NTuple{S,NTuple{S,UInt64}}
end

@inline _bit_word(x::Int) = isodd(x) ? typemax(UInt64) : UInt64(0)

# Built from the gate matrix on every tier: `Q` is derived here rather than read
# from `prep.Q`, which only the Barrett tier fills.
@inline function _bit_prep(prep::PreparedClifford{K,S}) where {K,S}
    F = prep.F
    a = prep.a
    Q = _qubit_cross_bits(F, K)
    Fw = ntuple(Val(S)) do i
        @inline
        ntuple(k -> (@inline; @inbounds _bit_word(F[k][i])), Val(S))
    end
    a0 = ntuple(i -> (@inline; @inbounds _bit_word(mod(a[i], 4))), Val(S))
    a1 = ntuple(i -> (@inline; @inbounds _bit_word(mod(a[i], 4) >> 1)), Val(S))
    Qw = ntuple(Val(S)) do i
        @inline
        ntuple(j -> (@inline; @inbounds _bit_word(Q[i][j])), Val(S))
    end
    return _BitPrep{K,S}(prep.targets, Fw, a0, a1, Qw)
end

# The gate on 64 generators: the new target words, and the phase delta planes
# `(l, h)`, `delta = l + 2h` mod 4 per bit.
@inline function _bit_gate_core(v::NTuple{S,UInt64}, bp::_BitPrep{K,S}) where {K,S}
    l = UInt64(0)
    h = UInt64(0)
    @inbounds for i in 1:S
        b0 = v[i] & bp.a0[i]
        b1 = v[i] & bp.a1[i]
        c = l & b0
        l ⊻= b0
        h ⊻= b1 ⊻ c
        for j in (i + 1):S
            h ⊻= bp.Q[i][j] & v[i] & v[j]
        end
    end
    o = ntuple(Val(S)) do i
        @inline
        s = UInt64(0)
        @inbounds for k in 1:S
            s ⊻= bp.F[i][k] & v[k]
        end
        s
    end
    return o, l, h
end

# The parity of `x·z` over the targets, one bit per generator.
@inline function _bit_xz_parity(v::NTuple{S,UInt64}, ::Val{K}) where {S,K}
    s = UInt64(0)
    @inbounds for q in 1:K
        s ⊻= v[q] & v[K + q]
    end
    return s
end

# Word `w` of the phase planes `P` (`nothing`: no phase) and the cache plane
# `C` (`nothing`: no cache), after a core pass on the words `v` → `o`.
@inline function _bit_planes_update!(P::Union{Nothing,Matrix{UInt64}},
                                     C::Union{Nothing,Matrix{UInt64}}, w::Int,
                                     v::NTuple{S,UInt64}, o::NTuple{S,UInt64},
                                     l::UInt64, h::UInt64, ::Val{K}) where {S,K}
    P === nothing || _bit_phase_add!(P, w, l, h)
    @inbounds if C !== nothing
        C[w, 1] ⊻= _bit_xz_parity(v, Val(K)) ⊻ _bit_xz_parity(o, Val(K))
    end
    return nothing
end

# The gate on the `m` active generators of a qudit-major packed block: one SIMD
# loop over the words of the `2K` target columns.
@inline function _bit_gate!(b::_QMBits, P::Union{Nothing,Matrix{UInt64}},
                            C::Union{Nothing,Matrix{UInt64}}, m::Int,
                            bp::_BitPrep{K,S}) where {K,S}
    t = bp.targets
    x, z = b.x, b.z
    cols = ntuple(Val(S)) do i
        @inline
        @inbounds i <= K ? view(x, :, t[i]) : view(z, :, t[i - K])
    end
    @inbounds @simd ivdep for w in 1:_nwords(m)
        v = ntuple(i -> (@inline; @inbounds cols[i][w]), Val(S))
        o, l, h = _bit_gate_core(v, bp)
        ntuple(Val(S)) do i
            @inline
            @inbounds cols[i][w] = o[i]
            nothing
        end
        _bit_planes_update!(P, C, w, v, o, l, h, Val(K))
    end
    return nothing
end

# `v` with bit `k` of each word set from the target bit of generator `j`.
@inline function _bit_gather(v::NTuple{S,UInt64}, mats::NTuple{S}, rows::NTuple{S,Int},
                             offs::NTuple{S,Int}, j::Int, k::Int) where {S}
    return ntuple(Val(S)) do i
        @inline
        @inbounds v[i] | (((mats[i][rows[i], j] >> offs[i]) & UInt64(1)) << k)
    end
end

# The gate on the `m` active generators of a generator-major packed block, 64
# generators per batch. Batch `w` covers generators `64(w-1)+1 … min(64w, m)`:
# their target bits are gathered into word bits `0 … cnt-1`, and only those
# columns are written back, so generators past `m` are never touched. A target
# coordinate that no generator of the batch changes is not written back: when
# any coordinate is unchanged (a Pauli, phase or controlled gate leaves some
# exponents alone), each changed one takes its own pass over the batch;
# otherwise one pass writes them all. Skipping per coordinate inside the fused
# pass made the Fourier gate about 10% slower (n = 1024, Apple silicon); this
# form leaves it and random two-qubit gates unchanged and makes X 1.6–1.8,
# S 1.2 and CNOT/CZ 1.25–1.35 times faster.
@inline function _bit_gate!(b::_GMBits, P::Union{Nothing,Matrix{UInt64}},
                            C::Union{Nothing,Matrix{UInt64}}, m::Int,
                            bp::_BitPrep{K,S}) where {K,S}
    t = bp.targets
    x, z = b.x, b.z
    mats = ntuple(i -> (@inline; i <= K ? x : z), Val(S))
    rows = ntuple(i -> (@inline; @inbounds _word_index(t[i <= K ? i : i - K])), Val(S))
    offs = ntuple(i -> (@inline; @inbounds _bit_offset(t[i <= K ? i : i - K])), Val(S))
    @inbounds for w in 1:_nwords(m)
        j0 = (w - 1) << _WORD_SHIFT
        cnt = min(_WORD_BITS, m - j0)
        v = ntuple(_ -> UInt64(0), Val(S))
        for k in 0:(cnt - 1)
            v = _bit_gather(v, mats, rows, offs, j0 + k + 1, k)
        end
        o, l, h = _bit_gate_core(v, bp)
        flips = map(⊻, o, v)
        if any(iszero, flips)
            ntuple(Val(S)) do i
                @inline
                f = flips[i]
                if f != 0
                    A, r, of = mats[i], rows[i], offs[i]
                    @inbounds for k in 0:(cnt - 1)
                        A[r, j0 + k + 1] ⊻= ((f >> k) & UInt64(1)) << of
                    end
                end
                nothing
            end
        else
            for k in 0:(cnt - 1)
                j = j0 + k + 1
                ntuple(Val(S)) do i
                    @inline
                    @inbounds mats[i][rows[i], j] ⊻= ((flips[i] >> k) & UInt64(1)) << offs[i]
                    nothing
                end
            end
        end
        _bit_planes_update!(P, C, w, v, o, l, h, Val(K))
    end
    return nothing
end

@inline _bit_cache(::_BitStab) = nothing
@inline _bit_cache(tab::_BitDestab) = tab.xdotz_cache.planes

# The stabilizer block with its phase and cache, then the destabilizer block of
# a `DestabilizerTableau`. Not inlined into `_apply_columns!`: compiled into
# the same body as `_bit_prep`, the gate loops run measurably slower.
@noinline function _bit_apply!(tab::_BitTableau, L::TableauLayout, bp::_BitPrep)
    _bit_gate!(_stab(tab, L), _bit_phase_planes(tab), _bit_cache(tab), tab.m, bp)
    _after_clifford!(tab, L, bp)
    tab.iscanonical = false
    return tab
end

# The destabilizer pass: the same gate on the destabilizer block, with neither
# phase nor cache.
@inline function _after_clifford!(tab::_BitDestab, L::TableauLayout, bp::_BitPrep)
    _bit_gate!(_destab(tab, L), nothing, nothing, tab.m, bp)
    return nothing
end

@noinline _apply_columns!(tab::_BitTableau, prep::PreparedClifford{K,S},
                          L::QuditMajor) where {K,S} = _bit_apply!(tab, L, _bit_prep(prep))

@noinline _apply_columns!(tab::_BitTableau, prep::PreparedClifford{K,S},
                          L::GeneratorMajor) where {K,S} = _bit_apply!(tab, L, _bit_prep(prep))

########################################
# Gate-specific word loops             #
########################################
#
# The named gates on a qudit-major packed tableau, one loop over the words of
# the target columns each, from the closed forms tabulated in
# src/apply_named.jl at `d = 2`: `SUM` is two XORs per word and has no phase
# or cache delta, `CPhase` adds `2 x1 x2` to the phase, the Fourier gate swaps
# its columns and adds `2 x z`, the phase gate adds `x` to the phase and to the
# cache, a Pauli gate adds `2 (z0 x + x0 z)` and writes no exponent, and the
# multiplier is the identity. `_bit_named!(b, P, C, nw, g, r)` runs the gate on
# the first `nw` words of block `b`, with `P` the phase planes and `C` the
# cache plane (`nothing`: none) and `r = _named_residues(g, …)`. Every output
# word is zero where its input words are, so the bits past `m` stay zero.
# test/named_gate_kernels.jl compares each loop with `_bit_gate!`.

@inline function _bit_named!(b::_QMBits, P::Union{Nothing,Matrix{UInt64}},
                             C::Union{Nothing,Matrix{UInt64}}, nw::Int, g::Fourier,
                             ::Tuple{})
    x = view(b.x, :, g.qudit)
    z = view(b.z, :, g.qudit)
    @inbounds @simd ivdep for w in 1:nw
        xv = x[w]
        zv = z[w]
        x[w] = zv
        z[w] = xv
        P === nothing || (P[w, 2] ⊻= xv & zv)
    end
    return nothing
end

@inline function _bit_named!(b::_QMBits, P::Union{Nothing,Matrix{UInt64}},
                             C::Union{Nothing,Matrix{UInt64}}, nw::Int, g::Phase,
                             ::Tuple{})
    x = view(b.x, :, g.qudit)
    z = view(b.z, :, g.qudit)
    @inbounds @simd ivdep for w in 1:nw
        xv = x[w]
        z[w] ⊻= xv
        P === nothing || _bit_phase_add!(P, w, xv, UInt64(0))
        C === nothing || (C[w, 1] ⊻= xv)
    end
    return nothing
end

@inline _bit_named!(::_QMBits, ::Union{Nothing,Matrix{UInt64}},
                    ::Union{Nothing,Matrix{UInt64}}, ::Int, ::Multiplier,
                    ::NTuple{2,Int}) = nothing

@inline function _bit_named!(b::_QMBits, P::Union{Nothing,Matrix{UInt64}},
                             C::Union{Nothing,Matrix{UInt64}}, nw::Int, g::PauliGate,
                             r::NTuple{2,Int})
    (P === nothing || (r[1] == 0 && r[2] == 0)) && return nothing
    x = view(b.x, :, g.qudit)
    z = view(b.z, :, g.qudit)
    x0 = _bit_word(r[1])
    z0 = _bit_word(r[2])
    @inbounds @simd ivdep for w in 1:nw
        P[w, 2] ⊻= (z0 & x[w]) ⊻ (x0 & z[w])
    end
    return nothing
end

@inline function _bit_named!(b::_QMBits, P::Union{Nothing,Matrix{UInt64}},
                             C::Union{Nothing,Matrix{UInt64}}, nw::Int, g::SUM,
                             r::Tuple{Int})
    r[1] == 0 && return nothing
    xc = view(b.x, :, g.control)
    zc = view(b.z, :, g.control)
    xt = view(b.x, :, g.target)
    zt = view(b.z, :, g.target)
    @inbounds @simd ivdep for w in 1:nw
        xt[w] ⊻= xc[w]
        zc[w] ⊻= zt[w]
    end
    return nothing
end

@inline function _bit_named!(b::_QMBits, P::Union{Nothing,Matrix{UInt64}},
                             C::Union{Nothing,Matrix{UInt64}}, nw::Int, g::CPhase,
                             r::Tuple{Int})
    r[1] == 0 && return nothing
    x1 = view(b.x, :, g.qudit1)
    z1 = view(b.z, :, g.qudit1)
    x2 = view(b.x, :, g.qudit2)
    z2 = view(b.z, :, g.qudit2)
    @inbounds @simd ivdep for w in 1:nw
        u = x1[w]
        v = x2[w]
        z1[w] ⊻= v
        z2[w] ⊻= u
        P === nothing || (P[w, 2] ⊻= u & v)
    end
    return nothing
end

@inline function _bit_named!(b::_QMBits, P::Union{Nothing,Matrix{UInt64}},
                             C::Union{Nothing,Matrix{UInt64}}, nw::Int, g::SWAP,
                             ::Tuple{})
    x1 = view(b.x, :, g.qudit1)
    z1 = view(b.z, :, g.qudit1)
    x2 = view(b.x, :, g.qudit2)
    z2 = view(b.z, :, g.qudit2)
    @inbounds @simd ivdep for w in 1:nw
        t = x1[w]
        x1[w] = x2[w]
        x2[w] = t
        t = z1[w]
        z1[w] = z2[w]
        z2[w] = t
    end
    return nothing
end

@inline _bit_named_duals!(::_BitStab, ::QuditMajor, ::Int, g, r) = nothing

@inline function _bit_named_duals!(tab::_BitDestab, L::QuditMajor, nw::Int, g, r)
    _bit_named!(_destab(tab, L), nothing, nothing, nw, g, r)
    return nothing
end

# One named gate on a packed qudit-major tableau, for targets and residues
# already checked (`apply!` in src/apply_named.jl). Not inlined, as
# `_bit_apply!` is not.
@noinline function _named_apply!(tab::_BitTableau, L::QuditMajor, g::_NamedClifford,
                                 r::Tuple)
    nw = _nwords(tab.m)
    _bit_named!(_stab(tab, L), _bit_phase_planes(tab), _bit_cache(tab), nw, g, r)
    _bit_named_duals!(tab, L, nw, g, r)
    tab.iscanonical = false
    return tab
end

function _gate_support!(tab, b::_QMBits, targets)
    lo, hi = extrema(targets)
    @inbounds for w in 1:_nwords(tab.m)
        hits = zero(UInt64)
        for q in targets
            hits |= b.x[w, q] | b.z[w, q]
        end
        w == _nwords(tab.m) && (hits &= _tail_mask(tab.m))
        _include_word_support!(tab, w, hits, lo, hi)
    end
    return
end

# Runtime support. Each bit of an output word belongs to one generator.
# Before input coordinate i is added, out[k+q] is the running Z prefix.
# Its overlap with the X part of image i supplies the ordered-product phase.
@inline function _dense_input_word(b, get, q, w, m)
    lo = (w - 1) * _WORD_BITS
    v = zero(UInt64)
    @inbounds for j in 1:min(m - lo, _WORD_BITS)
        v |= UInt64(get(b, q, lo + j)) << (j - 1)
    end
    return v
end
@inline _dense_input_word(b::_QMBits, ::typeof(_xget), q, w, m) = @inbounds b.x[w, q]
@inline _dense_input_word(b::_QMBits, ::typeof(_zget), q, w, m) = @inbounds b.z[w, q]

@inline function _dense_store_pair!(b, q, w, m, x, z)
    lo = (w - 1) * _WORD_BITS
    @inbounds for j in 1:min(m - lo, _WORD_BITS)
        _xset!(b, Int((x >> (j - 1)) & 1), q, lo + j)
        _zset!(b, Int((z >> (j - 1)) & 1), q, lo + j)
    end
end
@inline function _dense_store_pair!(b::_QMBits, q, w, m, x, z)
    @inbounds b.x[w, q] = x
    @inbounds b.z[w, q] = z
end

@inline function _dense_phase_word!(p::Vector{Int}, w, m, l, h)
    lo = (w - 1) * _WORD_BITS
    @inbounds for j in 1:min(m - lo, _WORD_BITS)
        delta = ((l >> (j - 1)) & 1) + 2 * ((h >> (j - 1)) & 1)
        p[lo + j] = (p[lo + j] + Int(delta)) & 3
    end
end
@inline _dense_phase_word!(p::Matrix{UInt64}, w, m, l, h) = _bit_phase_add!(p, w, l, h)

@inline function _dense_cache_word!(c::Vector{Int}, w, m, delta)
    _unpack_word!(c, 0, w, m, delta, true)
end
@inline _dense_cache_word!(c::Matrix{UInt64}, w, m, delta) = @inbounds c[w, 1] ⊻= delta

function _dense_qubit_block!(b, phase, cache, out, m, prep)
    k = prep.k
    @inbounds for w in 1:_nwords(m)
        for i in 1:2k
            out[i] = 0
        end
        occupied = low = high = zero(UInt64)
        for i in 1:2k
            v = i <= k ? _dense_input_word(b, _xget, prep.targets[i], w, m) :
                         _dense_input_word(b, _zget, prep.targets[i-k], w, m)
            iszero(v) && continue
            occupied |= v
            cross = zero(UInt64)
            @simd for q in 1:k
                xmask = _bit_word(prep.F[q, i])
                if phase !== nothing
                    cross ⊻= out[k+q] & xmask
                end
                out[q] ⊻= v & xmask
                out[k+q] ⊻= v & _bit_word(prep.F[k+q, i])
            end
            if phase !== nothing
                bit = v & _bit_word(prep.a[i])
                high ⊻= (v & (cross ⊻ _bit_word(prep.a[i] >> 1))) ⊻ (low & bit)
                low ⊻= bit
            end
        end
        iszero(occupied) && continue
        delta = zero(UInt64)
        for i in 1:k
            q = prep.targets[i]
            if cache !== nothing
                old = _dense_input_word(b, _xget, q, w, m) & _dense_input_word(b, _zget, q, w, m)
                delta ⊻= old ⊻ (out[i] & out[k+i])
            end
            _dense_store_pair!(b, q, w, m, out[i], out[k+i])
        end
        phase === nothing || _dense_phase_word!(phase, w, m, low, high)
        cache === nothing || _dense_cache_word!(cache, w, m, delta)
    end
    return nothing
end

function _dense_qubit!(tab, prep, L)
    # The qubit rank workspace has at least 2n words, enough for one
    # word per output coordinate even when the support is the whole register.
    ws = tab.bit_workspace
    if tab isa _BitTableau
        _dense_qubit_block!(_stab(tab, L), _bit_phase_planes(tab), _bit_cache(tab), ws, tab.m, prep)
    else
        phase = prep.storephase ? _phase(tab) : nothing
        _dense_qubit_block!(_stab(tab, L), phase, _qm_cache(tab), ws, tab.m, prep)
    end
    if tab isa DestabilizerTableau
        _dense_qubit_block!(_destab(tab, L), nothing, nothing, ws, tab.m, prep)
    end
    tab.iscanonical = false
    return tab
end
