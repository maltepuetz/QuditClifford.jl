########################################
# Qudit-major gate kernel              #
########################################
#
# In the qudit-major layout the X (Z) exponent of qudit `t` over all
# generators is one contiguous column, so a gate on `K` qudits reads and writes
# `2K` columns, and one SIMD loop over the generators does the whole gate. The
# loop runs in a lane type `T ∈ (Int16, Int32, Int64)` chosen by
# `_clifford_lane`: entries are widened to `T`, every product and sum is formed
# in `T`, every unreduced value stays at most `X = 2S·d·(d-1) <= typemax(T)`,
# and `_barrett_reduce` forms only its product `x * M` elsewhere: in `T` itself
# under the lane's signed constant, in `widen(unsigned(T))` under its unsigned
# one. Results are stored back as `E`.
# At `d = 2` the values are bits and sums of at most `3S + 2 <= X`, so the loop
# runs in `Int16` whenever it holds `X`, and reduces with `&` and `⊻`. The
# formulas are those of `_matvec`, `_phase_odd_barrett`, `_phase_qubit_closed` and
# `_col_xdotz_prepared` on the Barrett tier, so the results are identical to
# the per-generator path.
#
# The closures carry their own `@inbounds`: the loop's does not reach into them.
#
# The `Int` phase and `xdotz_cache` are not touched inside that loop: an `Int`
# load and store there forces `Int`-width vectors on the whole loop body. Pass 1
# stores each generator's phase delta and cache delta, reduced, as `E` into
# columns 1 and 2 of `coeff_workspace`; pass 2 adds them into the `Int` vectors
# with one conditional subtract each.

@inline _lane_tuple(::Type{T}, t::NTuple{S,Int}) where {T,S} = ntuple(i -> t[i] % T, Val(S))

# One gate on the `m` active generators of the qudit-major block `b`. `phase`
# is the phase vector, or `nothing` for no phase work; `cache` is the
# `xdotz_cache`, or `nothing` when there is none. `ws` is the tableau's
# `coeff_workspace`. At odd `d`, `(T, M, s)` come from `_clifford_lane` with
# `M` converted to the type of its constant (`T`, or `unsigned(T)` for the
# unsigned one); `M === nothing` selects the `d = 2` pass
# (with `prep.bm != 0`, which builds `prep.Q`), so only that instance compiles
# it.
@inline function _qm_tuple_kernel!(b::_QMBlock, phase::Union{Nothing,Vector{Int}},
                                   cache::Union{Nothing,Vector{Int}},
                                   ws::Matrix{E}, m::Int,
                                   prep::PreparedClifford{K,S}, ::Type{T},
                                   M::Union{Nothing,Signed,Unsigned},
                                   s::Int) where {E,K,S,T<:Signed}
    t = prep.targets
    xc = ntuple(i -> view(b.x, :, t[i]), Val(K))
    zc = ntuple(i -> view(b.z, :, t[i]), Val(K))
    wp = view(ws, :, 1)
    wc = view(ws, :, 2)
    if M === nothing
        _qm_pass_qubit!(xc, zc, wp, wc, m, prep, T, phase !== nothing, cache !== nothing)
    else
        _qm_pass_odd!(xc, zc, wp, wc, m, prep, T, M, s, phase !== nothing, cache !== nothing)
    end
    phase === nothing || _qm_add_deltas!(phase, wp, m, prep.p)
    cache === nothing || _qm_add_deltas!(cache, wc, m, prep.d)
    return nothing
end

# `v[j] = (v[j] + w[j]) mod p` for the first `m` entries. The deltas `w` are
# reduced (`< p`) and so are the stored values, so each sum is below twice the
# modulus and one subtract reduces it.
@inline function _qm_add_deltas!(v::Vector{Int}, w::AbstractVector, m::Int, p::Int)
    @inbounds @simd for j in 1:m
        x = v[j] + Int(w[j])
        v[j] = x >= p ? x - p : x
    end
    return nothing
end

# Sums over a gate's coordinates are written over tuples, not as loops: an
# inner loop that is still a loop when the vectorizer runs (two accumulators
# over `1:K` were enough) leaves the generator loop scalar.
# The arguments are nonempty tuples of one lane type, of equal length.
@inline _lane_sum(t::Tuple) = +(t...)
@inline _lane_dot(u::Tuple, v::Tuple) =
    _lane_sum(ntuple(i -> @inbounds(u[i] * v[i]), Val(length(u))))
@inline _lane_and(u::Tuple, v::Tuple) =
    ntuple(i -> @inbounds(u[i] & v[i]), Val(length(u)))
@inline _lane_xor(t::Tuple) = ⊻(t...)

@inline _xpart(v::NTuple{S}, ::Val{K}) where {S,K} = ntuple(q -> @inbounds(v[q]), Val(K))
@inline _zpart(v::NTuple{S}, ::Val{K}) where {S,K} = ntuple(q -> @inbounds(v[K + q]), Val(K))

# Row `i` of the gate matrix: `F[k][i]` for every column `k`, in `T`.
@inline _lane_rows(::Type{T}, F::NTuple{S,NTuple{S,Int}}) where {T,S} =
    ntuple(i -> ntuple(k -> @inbounds(F[k][i]) % T, Val(S)), Val(S))

@inline function _qm_gather(xc::NTuple{K}, zc::NTuple{K}, j::Int, ::Type{T},
                            ::Val{S}) where {K,S,T}
    return ntuple(Val(S)) do i
        @inline
        @inbounds i <= K ? xc[i][j] % T : zc[i - K][j] % T
    end
end

@inline function _qm_scatter!(xc::NTuple{K}, zc::NTuple{K}, j::Int, vout::NTuple{S},
                              ::Type{E}) where {K,S,E}
    ntuple(Val(K)) do q
        @inline
        @inbounds xc[q][j] = vout[q] % E
        @inbounds zc[q][j] = vout[K + q] % E
        nothing
    end
    return nothing
end

# Pass 1 at odd `d`. `dophase` and `docache` are constants after inlining, so
# each combination compiles to its own loop.
@inline function _qm_pass_odd!(xc::NTuple{K}, zc::NTuple{K}, wp::AbstractVector{E},
                               wc::AbstractVector{E}, m::Int,
                               prep::PreparedClifford{K,S}, ::Type{T},
                               M::Union{Signed,Unsigned}, s::Int,
                               dophase::Bool, docache::Bool) where {E,K,S,T<:Signed}
    di = prep.d
    d = di % T
    Fr = _lane_rows(T, prep.F)
    a = _lane_tuple(T, prep.a)
    D = _lane_tuple(T, prep.D)
    inv2 = prep.inv2 % T
    # Multiples of `d` no smaller than `x·z + D·v <= (K+S)(d-1)^2` and
    # `x·z <= K(d-1)^2`; both are at most `X`, so they fit in `T`. They are
    # formed in `Int64`, which holds `X` for every lane.
    C = (Int64(K + S) * (di - 1) * di) % T
    Cc = (Int64(K) * (di - 1) * di) % T
    @inbounds @simd ivdep for j in 1:m
        v = _qm_gather(xc, zc, j, T, Val(S))
        # Each row sum is at most S(d-1)^2 <= X.
        vout = ntuple(i -> _barrett_reduce(_lane_dot(Fr[i], v), d, M, s), Val(S))
        xz = _lane_dot(_xpart(v, Val(K)), _zpart(v, Val(K)))
        xzout = _lane_dot(_xpart(vout, Val(K)), _zpart(vout, Val(K)))
        if dophase
            av = _lane_dot(a, v)
            Dv = _lane_dot(D, v)
            # x_out·z_out + C - x·z - D·v <= K(d-1)^2 + (K+S)(d-1)d <= X, and
            # a·v + inv2·t <= S(d-1)^2 + (d-1)^2 <= X.
            tt = _barrett_reduce(xzout + C - xz - Dv, d, M, s)
            wp[j] = _barrett_reduce(av + inv2 * tt, d, M, s) % E
        end
        if docache
            # x_out·z_out + Cc - x·z <= K(d-1)^2 + K(d-1)d <= X.
            wc[j] = _barrett_reduce(xzout + Cc - xz, d, M, s) % E
        end
        _qm_scatter!(xc, zc, j, vout, E)
    end
    return nothing
end

# Pass 1 at `d = 2`: entries are bits, so products are `&` and sums mod 2 are
# `⊻`. The phase delta is `_phase_qubit_closed`: `a·v <= 3S` and the cross
# term is a bit, so the sum before `& 3` is at most `3S + 2`. The cache delta
# is the change of the parity `x·z mod 2`.
@inline function _qm_pass_qubit!(xc::NTuple{K}, zc::NTuple{K}, wp::AbstractVector{E},
                                 wc::AbstractVector{E}, m::Int,
                                 prep::PreparedClifford{K,S}, ::Type{T},
                                 dophase::Bool, docache::Bool) where {E,K,S,T<:Signed}
    Fr = _lane_rows(T, prep.F)
    a = _lane_tuple(T, prep.a)
    Q = ntuple(i -> _lane_tuple(T, prep.Q[i]), Val(S))
    @inbounds @simd ivdep for j in 1:m
        v = _qm_gather(xc, zc, j, T, Val(S))
        vout = ntuple(i -> _lane_xor(_lane_and(Fr[i], v)), Val(S))
        if dophase
            # Q[i][k] is zero for k <= i, so row i of Q against v sums the
            # pairs i < k.
            cross = _lane_xor(ntuple(i -> v[i] & _lane_xor(_lane_and(Q[i], v)), Val(S)))
            wp[j] = ((_lane_dot(a, v) + T(2) * cross) & T(3)) % E
        end
        if docache
            xz = _lane_xor(_lane_and(_xpart(v, Val(K)), _zpart(v, Val(K))))
            xzout = _lane_xor(_lane_and(_xpart(vout, Val(K)), _zpart(vout, Val(K))))
            wc[j] = (xz ⊻ xzout) % E
        end
        _qm_scatter!(xc, zc, j, vout, E)
    end
    return nothing
end

# The whole gate on a qudit-major tableau in lane `T`: the stabilizer block with
# its phase and cache, then the destabilizer block of a `DestabilizerTableau`.
@inline function _qm_apply!(tab::AbstractTableau, prep::PreparedClifford,
                            L::QuditMajor, ::Type{T}, M::Union{Nothing,Signed,Unsigned},
                            s::Int) where {T<:Signed}
    stab = _stab(tab, L)
    cache = _qm_cache(tab)
    if prep.storephase
        _qm_tuple_kernel!(stab, _phase(tab), cache, tab.coeff_workspace, tab.m, prep, T, M, s)
    else
        _qm_tuple_kernel!(stab, nothing, cache, tab.coeff_workspace, tab.m, prep, T, M, s)
    end
    _after_clifford!(tab, L, prep, T, M, s)
    return nothing
end

# The same under an unsigned constant, as a function of its own. The kernel's
# product is a widening multiply only while the compiler sees `M` zero-extended
# from its unsigned type. Compiled into `_apply_columns!` next to the
# constant's derivation, the test `M <= typemax(U)` there proves the extension
# redundant, it is dropped, and the product becomes a full multiply of the
# doubled width, which is not vectorized (4690 ns against 2800 ns per
# two-qudit gate at d = 127, Stab, `UInt8`, n = 2048, M3 Pro, Julia 1.13).
# The barrier also keeps these instances out of the body the signed ones are
# compiled in, where on Julia 1.10 they slowed the two-qudit gate at d = 3
# from 1630 ns to 2210 ns.
@noinline _qm_apply_unsigned!(tab::AbstractTableau, prep::PreparedClifford, L::QuditMajor,
                              ::Type{T}, M::Unsigned, s::Int) where {T<:Signed} =
    _qm_apply!(tab, prep, L, T, M, s)

@inline _qm_cache(::AbstractTableau) = nothing
@inline _qm_cache(tab::DestabilizerTableau) = tab.xdotz_cache

# A product state's input columns can have just one
# occupied generator. Index those generators in the available phase scratch.
# Abandon the scan as soon as a full SIMD column update costs less.
function _dense_sparse_column!(X, Z, prep, i, src, rows)
    count = 0
    limit = length(src) ÷ 8
    @inbounds for j in eachindex(src)
        if !iszero(src[j])
            count == limit && return false
            count += 1
            rows[count] = j
        end
    end
    count == 0 && return true
    @inbounds for r in 1:prep.k
        q = prep.targets[r]
        fx, fz = prep.F[r, i], prep.F[prep.k+r, i]
        for h in 1:count
            j = rows[h]
            v = Int(src[j])
            # Narrow outputs stay reduced. For Int, the fast dot bound also
            # covers an output containing unreduced products from earlier columns.
            X[j, q] = mod(Int(X[j, q]) + fx * v, prep.d)
            Z[j, q] = mod(Int(Z[j, q]) + fz * v, prep.d)
        end
    end
    return true
end

# Keep the original target columns in the rank workspace until their last use.
# Column i holds the old X and Z on target i, in two runs of m entries.
function _dense_odd_block!(b::_QMBlock, phase, cache, ws, dotdelta, linear, m, prep)
    k, d = prep.k, prep.d
    X, Z = b.x, b.z
    # Short gates at d = 3 already reduce each column with cheap additions.
    sparse = 2k > _DENSE_MATVEC_ROWWISE_MAX_S ||
             (d > 3 && _dense_sparse_sample(b, prep.targets, m))
    @inbounds for i in 1:k
        q = prep.targets[i]
        @simd for j in 1:m
            ws[j, i] = X[j, q]
            ws[m+j, i] = Z[j, q]
            X[j, q] = 0
            Z[j, q] = 0
        end
    end
    @inbounds for i in 1:2k
        src = i <= k ? view(ws, 1:m, i) : view(ws, m+1:2m, i-k)
        if sparse && _dense_sparse_column!(X, Z, prep, i, src, dotdelta)
            continue
        end
        for r in 1:k
            q = prep.targets[r]
            if eltype(X) === Int
                # The fast tier bounds all 2k products together. Keep the sum
                # in the output column and pay for one reduction per entry.
                fx, fz = prep.F[r, i], prep.F[k+r, i]
                @simd for j in 1:m
                    X[j, q] += fx * src[j]
                    Z[j, q] += fz * src[j]
                end
            else
                addmul_mod!(view(X, 1:m, q), src, prep.F[r, i], d)
                addmul_mod!(view(Z, 1:m, q), src, prep.F[k+r, i], d)
            end
        end
    end
    if eltype(X) === Int
        @inbounds for q in prep.targets
            @simd for j in 1:m
                X[j, q] = mod(X[j, q], d)
                Z[j, q] = mod(Z[j, q], d)
            end
        end
    end
    phase === nothing && cache === nothing && return nothing
    # φ = (a - D/2)·v + (x′·z′ - x·z)/2. Both the linear dot and
    # either sign of the difference fit by clifford_fast_dots(2k, d).
    fill!(view(dotdelta, 1:m), 0)
    phase === nothing || fill!(view(linear, 1:m), 0)
    @inbounds for i in 1:k
        q = prep.targets[i]
        if phase !== nothing
            ax = sub_mod(prep.a[i], mod(prep.inv2 * prep.D[i], d), d)
            az = sub_mod(prep.a[k+i], mod(prep.inv2 * prep.D[k+i], d), d)
        end
        @simd for j in 1:m
            x, z = Int(ws[j, i]), Int(ws[m+j, i])
            dotdelta[j] += Int(X[j, q]) * Int(Z[j, q]) - x * z
            if phase !== nothing
                linear[j] += ax * x + az * z
            end
        end
    end
    @inbounds for j in 1:m
        delta = mod(dotdelta[j], d)
        if phase !== nothing
            phi = mod(mod(linear[j], d) + prep.inv2 * delta, d)
            phase[j] = add_mod(phase[j], phi, d)
        end
        if cache !== nothing
            cache[j] = add_mod(cache[j], delta, d)
        end
    end
    return nothing
end

function _dense_odd!(tab, prep, L::QuditMajor)
    ws, dotdelta, linear = tab.rank_workspace, tab.c_workspace, tab.zacc_workspace
    phase = prep.storephase ? _phase(tab) : nothing
    _dense_odd_block!(_stab(tab, L), phase, _qm_cache(tab), ws, dotdelta, linear, tab.m, prep)
    if tab isa DestabilizerTableau
        _dense_odd_block!(_destab(tab, L), nothing, nothing, ws, dotdelta, linear, tab.m, prep)
    end
    tab.iscanonical = false
    return tab
end
