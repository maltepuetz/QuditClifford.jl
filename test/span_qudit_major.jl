using QuditClifford
using Test
using Random
include(joinpath(@__DIR__, "env_switch.jl"))

# The qudit-major span kernels (src/span_qudit_major.jl: the dense
# coefficients, the in-span test, the phase exponent and the append hook of a
# DestabilizerTableau) and the packed qudit-major append hook
# (src/span_decomposition_bits.jl) against generator-major: after every
# `expect_int!`, `measure!`, gate, `reset!`, `dephase!`, `traceout!` and
# `canonicalize_clip!`, both tableau types, every element type, with and
# without phases. Then each internal path forced through the kernels' cutoff
# arguments against the generic steps: the dense coefficients of a
# DestabilizerTableau, the in-span test, the phase pass, and the in-span phase
# taken from the operand (commuting generators, odd d). Then the unreduced
# sums at their largest entries and run lengths, the phase on generators that
# do not commute (`check = false`), and the kernels' allocations, appends
# included.

const SQ = QuditClifford
const SQ_QM = SQ.QuditMajor()

# (d, eltype) pairs: every storage type, a modulus that takes the shortest
# reduction run (65521 with UInt16), and one past the kernels' bounds (65537
# with Int), which takes the generic steps. The two large ones overflow `Int`
# products on 32-bit hosts in the generic steps too, so they run on 64-bit.
const SQ_CASES = [(2, UInt8), (2, Bits), (2, Int), (3, UInt8), (3, UInt16), (3, Int), (31, UInt8),
                  (257, UInt16),
                  (Sys.WORD_SIZE == 64 ? [(65521, UInt16), (65537, Int)] : [])...]

function sq_same(a, b)
    a.m == b.m || return false
    stabilizer_matrix(a) == stabilizer_matrix(b) || return false
    a.iscanonical == b.iscanonical || return false
    a.xdotz_cache == b.xdotz_cache || return false
    a isa DestabilizerTableau && (destabilizer_matrix(a) == destabilizer_matrix(b) || return false)
    return true
end

# A generator-major fixture: a random mixed or pure state, or a local one
# (Z on every other qudit, then a few gates on neighbours).
function sq_fixture(TT, d, E, storephase, kind, n, seed)
    rng = Xoshiro(seed)
    t = TT(d, n; state = :mixed, eltype = E, storephase, layout = :generator)
    if kind === :mixed
        random_state!(rng, t; m = n - n ÷ 3)
    elseif kind === :pure
        random_state!(rng, t; m = n)
    else
        for q in 1:2:n
            measure!(rng, t, SinglePauli(q, 0, 1))
        end
        for q in 1:(n - 1)
            rand(rng, Bool) && apply!(t, random_clifford(rng, d, [q, q + 1]))
        end
    end
    return t
end

# A product of `k` random generators of `t` with random powers, as a dense
# Pauli: in the span.
function sq_inspan(rng, t, k)
    n, d, m = t.n, t.d, t.m
    m == 0 && return GeneralPauli(zeros(Int, 2n), 0)
    S = stabilizer_matrix(t)[1:(2n), 1:m]
    a = zeros(Int, m)
    for j in randperm(rng, m)[1:min(k, m)]
        a[j] = rand(rng, 1:(d - 1))
    end
    return GeneralPauli(mod.(S * a, d), rand(rng, 0:(d == 2 ? 3 : d - 1)))
end

# The same product as an `NPauli` when it acts on one to four qudits, so the
# phase taken from the operand sees a few-qudit operand too.
function sq_few(op::GeneralPauli, n)
    supp = [q for q in 1:n if op.xz[q] != 0 || op.xz[n + q] != 0]
    1 <= length(supp) <= 4 || return op
    return NPauli(Tuple(supp), Tuple(op.xz[supp]), Tuple(op.xz[n .+ supp]), op.phase)
end

sq_pair(a, b, n, d) = mod(sum(a[1:n] .* b[(n + 1):(2n)]) - sum(a[(n + 1):(2n)] .* b[1:n]), d)

# A Pauli commuting with every generator of the DestabilizerTableau `t`: a
# random vector with every pairing against a generator removed through its
# dual. Usually outside the span when `t` is mixed.
function sq_logical(rng, t; sites = 1:t.n)
    n, d, m = t.n, t.d, t.m
    S = stabilizer_matrix(t)[1:(2n), 1:m]
    D = destabilizer_matrix(t)[:, 1:m]
    v = zeros(Int, 2n)
    for q in sites
        v[q] = rand(rng, 0:(d - 1))
        v[n + q] = rand(rng, 0:(d - 1))
    end
    for j in 1:m
        c = sq_pair(v, S[:, j], n, d)
        c == 0 && continue
        v = mod.(v .- c * invmod(sq_pair(D[:, j], S[:, j], n, d), d) .* D[:, j], d)
    end
    return GeneralPauli(v, 0)
end

function sq_random_op(rng, t)
    n, d = t.n, t.d
    e() = rand(rng, 0:(d - 1))
    r = rand(rng)
    r < 0.2 && return sq_few(sq_inspan(rng, t, rand(rng, 1:3)), n)
    r < 0.35 && return sq_inspan(rng, t, t.m)
    r < 0.45 && t isa DestabilizerTableau && return sq_logical(rng, t)
    r < 0.6 && return SinglePauli(rand(rng, 1:n), e(), e(), rand(rng, 0:3))
    r < 0.75 && n >= 2 && (p = randperm(rng, n); return DoublePauli(p[1], e(), e(), p[2], e(), e()))
    r < 0.85 && n >= 4 && (p = randperm(rng, n)[1:4]; return NPauli(Tuple(p), ntuple(_ -> e(), 4), ntuple(_ -> e(), 4), 0))
    return GeneralPauli([rand(rng) < 0.3 ? e() : 0 for _ in 1:(2n)], rand(rng, 0:3))
end

sq_try(f) = try
    (:ok, f())
catch err
    (:error, typeof(err))
end

@testset "qudit-major span kernels match generator-major after every call" begin
    seed = 0
    for (d, E) in SQ_CASES, TT in (StabilizerTableau, DestabilizerTableau), storephase in (false, true),
        kind in (:mixed, :pure, :local), n in (9, 70)

        seed += 1
        g = sq_fixture(TT, d, E, storephase, kind, n, 1000 + seed)
        q = qudit_major!(copy(g))
        rng = Xoshiro(seed)
        ok = sq_same(g, q)
        for step in 1:40
            r = rand(rng)
            if r < 0.15
                U = random_clifford(rng, d, randperm(rng, n)[1:2])
                apply!(g, U)
                apply!(q, U)
            elseif r < 0.2
                site = rand(rng, 1:n)
                reset!(g, [site])
                reset!(q, [site])
            elseif r < 0.25 && TT === StabilizerTableau
                canonicalize!(g)
                canonicalize!(q)
            elseif r < 0.3
                # The channels and the clipped gauge move support bounds too.
                k = rand(rng, 1:3)
                site = rand(rng, 1:n)
                if k == 1
                    op = SinglePauli(site, rand(rng, 0:(d - 1)), rand(rng, 0:(d - 1)))
                    ok &= sq_try(() -> dephase!(g, op)) == sq_try(() -> dephase!(q, op))
                elseif k == 2
                    traceout!(g, [site])
                    traceout!(q, [site])
                else
                    ok &= sq_try(() -> canonicalize_clip!(g)) == sq_try(() -> canonicalize_clip!(q))
                end
            elseif r < 0.6
                op = sq_random_op(rng, g)
                ok &= sq_try(() -> expect_int!(g, op)) == sq_try(() -> expect_int!(q, op))
            else
                op = sq_random_op(rng, g)
                o = rand(rng, 0:(d - 1))
                ok &= sq_try(() -> measure!(Xoshiro(step), g, op; outcome = o, phase_policy = 1)) ==
                      sq_try(() -> measure!(Xoshiro(step), q, op; outcome = o, phase_policy = 1))
            end
            ok &= sq_same(g, q)
            ok || (@error "layouts differ" TT d E storephase kind n step; break)
        end
        @test ok
    end
end

# The appending steps of `_measure_commuting!` on the qudit-major
# DestabilizerTableau `t` for an operand `op` that commutes with every
# generator and lies outside their span, with the hook's cutoff `div`.
function sq_append!(t, op, outcome, div)
    L = SQ_QM
    kop = SQ._measurement_phase(t, op, outcome, 1)
    SQ.coeffs_from_generators!(t, L, op)
    SQ._in_span_from_coeffs!(t, L, op) && error("operand in span")
    newcol = t.m + 1
    t.m = newcol
    SQ._set_support!(t, newcol, SQ._operand_bounds(t, op))
    SQ._set_appended_operator!(t, L, newcol, op)
    t.storephase && (SQ._phase(t)[newcol] = SQ._measured_generator_phase(outcome, kop, t.d))
    SQ._qm_after_append!(t, L, SQ._stab(t, L), newcol, t.res_workspace, div)
    t.iscanonical = false
    return t
end

# The same on a packed qudit-major DestabilizerTableau, with the cutoff `cut`
# of `_qm_bit_after_append!`.
function sq_bit_append!(t, op, outcome, cut)
    L = SQ_QM
    kop = SQ._measurement_phase(t, op, outcome, 1)
    opc = SQ._commutation_operand!(t, op)
    ws = t.word_workspace
    SQ._bit_pack_operand!(ws, opc, t.n)
    SQ._bit_coeff_mask!(t, L, opc)
    first(SQ._bit_residual_phase!(t, L)) && error("operand in span")
    newcol = t.m + 1
    t.m = newcol
    SQ._set_support!(t, newcol, SQ._operand_bounds(t, op))
    SQ._set_appended_operator!(t, L, newcol, op)
    t.storephase && (SQ._phase(t)[newcol] = SQ._measured_generator_phase(outcome, kop, 2))
    SQ._qm_bit_after_append!(t, L, newcol, opc, cut)
    t.iscanonical = false
    return t
end

# The k nonzero coefficients among generators 1:m.
sq_nonzero(t) = count(!iszero, view(t.c_workspace, 1:t.m))

@testset "qudit-major span kernels: every path gives the generic result" begin
    hits = Dict{Symbol,Int}()
    hit(k) = (hits[k] = get(hits, k, 0) + 1)
    seed = 0
    for (d, E) in SQ_CASES, TT in (StabilizerTableau, DestabilizerTableau), storephase in (false, true),
        kind in (:mixed, :pure, :local)

        E === Bits && continue
        seed += 1
        n = 40
        t = qudit_major!(sq_fixture(TT, d, E, storephase, kind, n, 2000 + seed))
        L = SQ_QM
        stab = SQ._stab(t, L)
        fits = SQ._qm_span_fits(d, t.m)
        rng = Xoshiro(seed)
        ok = true
        for trial in 1:12
            op = sq_random_op(rng, t)
            # A StabilizerTableau that is not canonical keeps its basis, and
            # its cache is not valid: the phase sums x_j·z_j itself.
            if TT === StabilizerTableau && trial > 6
                canonicalize!(t)
                stab = SQ._stab(t, L)
            end
            # A DestabilizerTableau's coefficients of the dense operand: one
            # column of the duals at a time against one pairing per dual.
            if TT === DestabilizerTableau
                v = zeros(Int, 2n)
                SQ.set_operator!(v, t, op)
                c_ref = copy(SQ._coeffs_from_destab_dense_generic!(t, L, v)[1:t.m])
                ok &= SQ._coeffs_from_destab_dense!(t, L, v)[1:t.m] == c_ref
                hit(SQ._qm_pairings_fit(d, n) ? :coeffs_columns : :coeffs_fallback)
            end
            SQ._span_coeffs_keep_basis!(t, L, op)
            in_ref = SQ._in_span_generic!(t, L, op)
            res_ref = t.res_workspace[1:(2n)]
            k_ref = SQ._phase_exponent_generic!(t, L)
            k = sq_nonzero(t)
            for div in (1, typemax(Int)), chunk in (SQ._UINT8_DOT_CHUNK, 3)
                in_span = SQ._qm_in_span!(t, L, stab, op, div, chunk)
                ok &= in_span == in_ref
                # The residual up to its first nonzero qudit.
                qf = something(findfirst(p -> res_ref[p] != 0 || res_ref[n + p] != 0, 1:n), n)
                ok &= t.res_workspace[1:qf] == res_ref[1:qf] &&
                      t.res_workspace[(n + 1):(n + qf)] == res_ref[(n + 1):(n + qf)]
                fits || (hit(:fallback); continue)
                hit(k == 0 ? :res_zero : div == 1 ? :res_listed : :res_dense)
            end
            # Reduction runs up to the longest the bounds allow (0: that one).
            for div in (1, typemax(Int)), blk in unique(min.((0, 1, 2, 7), SQ._qm_scan_chunk(d, t.m)))
                ok &= SQ._qm_phase_exponent!(t, L, stab, div, blk) == k_ref
                (fits && storephase && k > 0) || continue
                weigh = d != 2 && !(TT === DestabilizerTableau || t.iscanonical)
                path = k == 1 ? :phase_single : div == 1 ? :phase_listed : :phase_dense
                hit(Symbol(path, weigh ? :_weighted : :_cached))
            end
            # In span, the phase from the operand (commuting generators) or
            # the column pass.
            if in_ref
                ok &= SQ._phase_exponent_in_span!(t, L, op) == k_ref
                cached = TT === DestabilizerTableau || t.iscanonical
                few = op isa SQ._BuiltinFewQuditPauli
                storephase &&
                    hit(d != 2 && cached ? (few ? :inspan_commuting_few : :inspan_commuting) :
                        :inspan_columns)
            end
            ok || (@error "kernel differs" TT d E storephase kind trial op; break)
        end
        @test ok
    end
    for key in (:res_zero, :res_listed, :res_dense, :phase_single_weighted, :phase_single_cached,
                :phase_listed_weighted, :phase_listed_cached, :phase_dense_weighted, :phase_dense_cached,
                :inspan_commuting, :inspan_commuting_few, :inspan_columns, :coeffs_columns)
        @test get(hits, key, 0) > 0
    end
    Sys.WORD_SIZE == 64 && @test get(hits, :fallback, 0) > 0
    Sys.WORD_SIZE == 64 && @test get(hits, :coeffs_fallback, 0) > 0
end

@testset "qudit-major append hooks: every path gives the generator-major result" begin
    hits = Dict{Symbol,Int}()
    hit(k) = (hits[k] = get(hits, k, 0) + 1)
    seed = 0
    for (d, E) in SQ_CASES, storephase in (false, true), kind in (:mixed, :local), n in (40, 70)
        seed += 1
        g = sq_fixture(DestabilizerTableau, d, E, storephase, kind, n, 3000 + seed)
        rng = Xoshiro(seed)
        ok = true
        for trial in 1:8
            g.m < n || break
            # A logical operator over all qudits, or over the qudits no
            # generator of a local fixture touches (an empty pairing mask).
            free = [p for p in 1:n if all(iszero, stabilizer_matrix(g)[[p, n + p], 1:g.m])]
            op = sq_logical(rng, g; sites = (trial <= 3 && !isempty(free)) ? free : 1:n)
            (g.m < n && SQ._commutes_with_generators(g, SQ._layout_marker(g), op) &&
             expect_int!(copy(g), op) == -1) || continue
            o = rand(rng, 0:(d - 1))
            ref = copy(g)
            measure!(Xoshiro(1), ref, op; outcome = o, phase_policy = 1)
            q = qudit_major!(copy(g))
            if E === Bits
                nwm = SQ._nwords(g.m)
                for cut in (nwm, -1, SQ._bit_span_sparse_cut(nwm, false))
                    a = sq_bit_append!(copy(q), op, o, cut)
                    ok &= sq_same(a, ref)
                end
            else
                for div in (1, typemax(Int))
                    a = sq_append!(copy(q), op, o, div)
                    ok &= sq_same(a, ref)
                end
                SQ._qm_span_fits(d, n) || hit(:fallback)
            end
            # The pairings the hook saw: column qf of the generators, qf the
            # first qudit of the generic residual.
            c = copy(g)
            GM = SQ.GeneratorMajor()
            SQ.coeffs_from_generators!(c, GM, op)
            SQ._in_span_generic!(c, GM, op)
            res = c.res_workspace
            qf = findfirst(p -> res[p] != 0 || res[n + p] != 0, 1:n)
            S = stabilizer_matrix(g)
            npair = count(j -> (res[qf] != 0 ? S[qf, j] : S[n + qf, j]) != 0, 1:g.m)
            pairs = npair == 0 ? :no_pairing : npair <= g.m ÷ 8 ? :few_pairings : :many_pairings
            hit(E === Bits ? Symbol(:bit_, pairs) : pairs)
            measure!(Xoshiro(1), g, op; outcome = o, phase_policy = 1)
            ok || (@error "append differs" d E storephase kind n trial; break)
        end
        @test ok
    end
    for key in (:no_pairing, :few_pairings, :many_pairings, :bit_no_pairing, :bit_many_pairings)
        @test get(hits, key, 0) > 0
    end
    Sys.WORD_SIZE == 64 && @test get(hits, :fallback, 0) > 0
end

@testset "qudit-major span sums at their bounds" begin
    # Every entry and coefficient d - 1, the largest the unreduced sums meet,
    # over more rows than one reduction run, against BigInt.
    for (d, E, m) in ((2, UInt8, 1000), (251, UInt8, 70_000), (257, UInt16, 70_000),
                      (65521, UInt16, 5000))
        e = d - 1
        B = SQ._qm_scan_chunk(d, m)
        @test B >= 1
        # The longest run that fits, and no longer.
        fits(b) = big(e) + b * big(e)^2 <= typemax(UInt32) &&
                  b * big(e)^2 * (big(e) + b * big(e)^2) <= typemax(UInt64)
        @test fits(B)
        @test B == clamp(m, 1, 1 << 24) || !fits(B + 1)
        a = fill(E(e), m)
        c = fill(e, m)
        idx = collect(1:m)
        buf = zeros(Int, m)
        # S_j = (j - 1) e^2, so Σ_j e e S_j = e^4 m (m - 1) / 2.
        cross = mod(big(e)^4 * (big(m) * (m - 1) ÷ 2), d)
        xz = mod(big(e)^3 * m, d)
        for b in unique((B, min(B, 7)))
            cr, s = SQ._qm_cross_column(a, a, a, a, buf, m, d, b)
            @test mod(cr, d) == cross && mod(s, d) == xz
            cr, s = SQ._qm_cross_column_listed(c, c, a, a, idx, m, d, b)
            @test cr == cross && s == xz
        end
        if SQ._qm_dot_fits(d, m)
            @test SQ._qm_dot(a, a) == big(e)^2 * m
            @test SQ._qm_dot_listed(c, a, idx, m) == big(e)^2 * m
        end
    end
    @test SQ._qm_scan_chunk(65537, 10) == 0
    @test !SQ._qm_span_fits(65537, 10)
    # 40 (d-1)^2 fits Int32 at d = 6007, the dense coefficients' 80 (d-1)^2
    # does not: a 32-bit host takes the generic pairings there.
    @test SQ._qm_pairings_fit(6007, 40) == (Sys.WORD_SIZE == 64)
    g = sq_fixture(DestabilizerTableau, 6007, UInt16, true, :mixed, 40, 11)
    t = qudit_major!(copy(g))
    rng = Xoshiro(12)
    for _ in 1:4
        v = rand(rng, 0:6006, 80)
        c_ref = copy(SQ._coeffs_from_destab_dense_generic!(t, SQ_QM, v)[1:t.m])
        @test SQ._coeffs_from_destab_dense!(t, SQ_QM, v)[1:t.m] == c_ref
    end
end

@testset "qudit-major phase on generators that do not commute" begin
    # A tableau built with check = false from random generators. The column
    # pass multiplies them out in order, as the generic phase does. The phase
    # taken from the operand assumes they commute and can differ, which is
    # documented (src/span_qudit_major.jl, the expect_int! docstring).
    L = SQ_QM
    GM = SQ.GeneratorMajor()
    differs = 0
    for TT in (StabilizerTableau, DestabilizerTableau),
        (d, E) in ((2, UInt8), (3, UInt8), (5, UInt16), (7, Int)), n in (6, 40), seed in 1:4

        rng = Xoshiro(seed + 10n + d)
        m = TT === DestabilizerTableau ? n : rand(rng, 1:n)
        M = rand(rng, 0:(d - 1), 2n + 1, m)
        d == 2 && (M[end, :] .= rand(rng, 0:3, m))
        g = TT(d, M; eltype = E, storephase = true, layout = :generator, check = false)
        q = qudit_major!(copy(g))
        stab = SQ._stab(q, L)
        S = stabilizer_matrix(g)[1:(2n), 1:m]
        ok = true
        for trial in 1:6
            c = [rand(rng) < (trial <= 3 ? 0.15 : 0.8) ? rand(rng, 1:(d - 1)) : 0 for _ in 1:m]
            g.c_workspace[1:m] .= c
            k_ref = SQ._phase_exponent_generic!(g, GM)
            for div in (1, typemax(Int)), blk in unique(min.((0, 1, 3), SQ._qm_scan_chunk(d, m)))
                q.c_workspace[1:m] .= c
                ok &= SQ._qm_phase_exponent!(q, L, stab, div, blk) == k_ref
            end
            q.c_workspace[1:m] .= c
            differs += SQ._phase_exponent_in_span!(q, L, GeneralPauli(mod.(S * c, d), 0)) != k_ref
        end
        @test ok
    end
    # The documented difference occurs (odd d, with a valid xdotz_cache).
    @test differs > 0
end

# The allocations of one `measure!` that appends `op` to a fresh copy of
# `t0`, after a warm-up on another copy, and whether it appended.
function sq_append_allocations(t0, op)
    r = Xoshiro(1)
    measure!(r, copy(t0), op; outcome = 0, phase_policy = 1)
    u = copy(t0)
    m0 = u.m
    a = @allocated measure!(r, u, op; outcome = 0, phase_policy = 1)
    return a, u.m == m0 + 1
end

function sq_allocations(f, t)
    for _ in 1:3
        f(t)
    end
    return @allocated f(t)
end

@testset "qudit-major span kernels allocate nothing" begin
    L = SQ_QM
    for (d, E) in ((2, UInt8), (3, UInt8), (3, Int), (257, UInt16)),
        TT in (StabilizerTableau, DestabilizerTableau)

        n = 64
        g = sq_fixture(TT, d, E, true, :mixed, n, 7)
        rng = Xoshiro(8)
        dense = sq_inspan(rng, g, g.m)
        sparse = sq_inspan(rng, g, 2)
        out = SinglePauli(n, 1, 1)
        t = qudit_major!(copy(g))
        for op in (dense, sparse, out)
            @test sq_allocations(x -> expect_int!(x, op), t) == 0
            # The fixed outcome on a StabilizerTableau that is not canonical
            # takes the coefficient solve and sums x_j·z_j in the phase pass.
            u = qudit_major!(copy(g))
            r = Xoshiro(1)
            @test sq_allocations(x -> measure!(r, x, op; outcome = 0, phase_policy = 1), u) == 0
        end
        stab = SQ._stab(t, L)
        SQ._span_coeffs_keep_basis!(t, L, dense)
        for div in (1, typemax(Int))
            @test sq_allocations(x -> SQ._qm_in_span!(x, L, stab, dense, div), t) == 0
            @test sq_allocations(x -> SQ._qm_phase_exponent!(x, L, stab, div, 1), t) == 0
        end
    end
    # The appending branch of measure!, the append hooks (packed ones too)
    # included, on a fresh copy each time: a single-qudit Z and, on a
    # DestabilizerTableau, a dense operator commuting with every generator.
    for (d, E) in ((2, UInt8), (2, Bits), (3, UInt8), (257, UInt16)),
        TT in (StabilizerTableau, DestabilizerTableau)

        n = 64
        t0 = TT(d, n; state = :mixed, eltype = E, storephase = true, layout = :qudit)
        for q in 1:2:n
            measure!(Xoshiro(q), t0, SinglePauli(q, 0, 1); outcome = 0)
        end
        ops = Any[SinglePauli(2, 0, 1)]
        TT === DestabilizerTableau && push!(ops, sq_logical(Xoshiro(3), t0; sites = 2:2:n))
        for op in ops
            a, appended = sq_append_allocations(t0, op)
            @test appended
            @test a == 0
        end
    end
end
