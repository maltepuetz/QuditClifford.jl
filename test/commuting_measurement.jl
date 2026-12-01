using QuditClifford
using Test
using Random
include(joinpath(@__DIR__, "env_switch.jl"))

# Differential tests of `measure!`'s commuting branches -- an operator that
# commutes with every generator either lies in their span (a fixed outcome) or
# is appended as a new generator -- against the canonicalizing span pipeline
# and the dense destabilizer construction of an appended generator.
#
# A `DestabilizerTableau` must match the reference bit for bit: outcome, raised
# error, RNG consumption, generators, destabilizers and `xdotz_cache`. A
# `StabilizerTableau` no longer canonicalizes for a commuting measurement, so
# its outcome, error and RNG consumption must match, the state must be the
# same, and its generator columns must be exactly the ones it had, plus the
# appended column the reference writes.

const CM = QuditClifford

# The destabilizer of an appended generator, built over all 2n rows.
cmref_after_append!(::StabilizerTableau, ::Int, ::AbstractVector{Int}) = nothing
function cmref_after_append!(tab::DestabilizerTableau, newcol::Int, res::AbstractVector{Int})
    n = tab.n
    d = tab.d
    m = newcol - 1
    S = stabilizer_matrix(tab)
    pair(v, col) = sum(v[q] * S[n+q, col] - v[n+q] * S[q, col] for q in 1:n)
    q = findfirst(i -> res[i] != 0 || res[n+i] != 0, 1:n)
    q === nothing && throw(ArgumentError("Failed to construct destabilizer: residual is zero."))
    D = destabilizer_matrix(tab)
    v = zeros(Int, 2n)
    res[q] != 0 ? (v[n+q] = 1) : (v[q] = 1)
    for j in 1:m
        t = mod(pair(v, j), d)
        t == 0 && continue
        v .= mod.(v .- t .* D[1:(2n), j], d)
    end
    β = mod(pair(v, newcol), d)
    β == 0 && throw(ArgumentError("Failed to construct destabilizer: β = 0."))
    D[1:(2n), newcol] .= mod.(invmod(β, d) .* v, d)
    for j in 1:m
        t = mod(pair(view(D, :, j), newcol), d)
        t == 0 && continue
        D[1:(2n), j] .= mod.(D[1:(2n), j] .- t .* D[1:(2n), newcol], d)
    end
    QuditClifford._load_destabilizer_matrix!(tab, D)
    tab.xdotz_cache[newcol] = CM.dot_xz_col(CM._stab(tab, CM._layout_marker(tab)), newcol, d)
    return nothing
end

# `measure!`'s commuting branch as it was: `in_span_and_coeffs!`, which
# canonicalizes a `StabilizerTableau`, and the dense append above. Only called
# for operators that commute with every generator.
function cmref_commuting!(rng, tab, op; outcome = nothing, phase_policy = 0)
    d = tab.d
    n = tab.n
    m = tab.m
    kop = tab.storephase ? CM._effective_measurement_phase(op, d, phase_policy) : op.phase
    kop = mod(kop, CM.phase_modulus(d))
    tab.m == n && !tab.storephase && return 0
    in_span = CM.in_span_and_coeffs!(tab, CM._layout_marker(tab), op)
    res = tab.res_workspace
    if in_span
        tab.storephase || return 0
        kacc = CM.phase_exponent_from_coeffs!(tab, CM._layout_marker(tab))
        if d == 2
            k = mod(-kacc + kop, 4)
            isodd(k) && throw(ArgumentError(
                "the measured operator has eigenvalue $(k == 1 ? "i" : "-i") on this state, " *
                "so it has no outcome in 0:1: the operator or a stored generator is not " *
                "Hermitian. Pass phase_policy=1 to measure the Hermitian operator, or use " *
                "expect_int! for the phase exponent."))
            return k >> 1
        end
        return mod(-kacc + kop, d)
    end
    (m < n) || throw(ArgumentError("Cannot append generator: tableau at full capacity (m==n)."))
    t = CM._random_outcome(rng, outcome, d)
    newcol = m + 1
    tab.m = newcol
    CM.set_operator!(tab, CM._layout_marker(tab), newcol, op)
    if tab.storephase
        S = stabilizer_matrix(tab)
        S[2n+1, newcol] = CM._measured_generator_phase(t, kop, d)
        QuditClifford._load_stabilizer_matrix!(tab, S)
    end
    cmref_after_append!(tab, newcol, res)
    tab.iscanonical = false
    return t
end

cmref_exp(rng, d) = rand(rng, -2d:2d)

# A sparse Pauli of every type, or a dense one.
function cmref_random_op(rng, d, n)
    kind = rand(rng, 1:5)
    ph = rand(rng, -5:5)
    if kind == 2 && n >= 2
        q1, q2 = randperm(rng, n)[1:2]
        return DoublePauli(q1, cmref_exp(rng, d), cmref_exp(rng, d),
                           q2, cmref_exp(rng, d), cmref_exp(rng, d), ph)
    elseif kind == 3 && n >= 3
        q = randperm(rng, n)[1:3]
        return TriplePauli(q[1], cmref_exp(rng, d), cmref_exp(rng, d),
                           q[2], cmref_exp(rng, d), cmref_exp(rng, d),
                           q[3], cmref_exp(rng, d), cmref_exp(rng, d), ph)
    elseif kind == 4 && n >= 4
        q = Tuple(randperm(rng, n)[1:4])
        return NPauli(q, ntuple(_ -> cmref_exp(rng, d), 4), ntuple(_ -> cmref_exp(rng, d), 4), ph)
    elseif kind == 5
        xz = zeros(Int, 2n)
        for q in randperm(rng, n)[1:rand(rng, 1:n)]
            xz[q] = cmref_exp(rng, d)
            xz[n+q] = cmref_exp(rng, d)
        end
        return GeneralPauli(xz, ph)
    end
    q = rand(rng, 1:n)
    r = rand(rng)
    r < 0.3 && return SinglePauli(q, 0, 1)
    r < 0.5 && return SinglePauli(q, 1, 0)
    return SinglePauli(q, cmref_exp(rng, d), cmref_exp(rng, d), ph)
end

# A product of a few generators with random powers and a random phase, so the
# span solve has several nonzero coefficients to find.
function cmref_span_op(rng, tab)
    n = tab.n
    d = tab.d
    xz = zeros(Int, 2n)
    for j in randperm(rng, tab.m)[1:min(tab.m, rand(rng, 1:4))]
        xz .= mod.(xz .+ rand(rng, 1:(d - 1)) .* stabilizer_matrix(tab)[1:(2n), j], d)
    end
    return GeneralPauli(xz, rand(rng, -5:5))
end

cmref_op(rng, tab) = tab.m > 0 && rand(rng) < 0.4 ? cmref_span_op(rng, tab) :
                     cmref_random_op(rng, tab.d, tab.n)

# Pure states (`:local` near a product state, `:random`) and mixed ones
# (`:mixed` from random measurements, `:young` from a short monitored circuit
# on the maximally mixed state).
function cmref_state(rng, TT, d, n, flavor, storephase)
    tab = TT(d, n; state = flavor in (:mixed, :young) ? :mixed : :Z, storephase = storephase)
    local_gate!() = (q = rand(rng, 1:n);
                     apply!(tab, random_clifford(rng, d, n >= 2 ? [q, mod1(q + 1, n)] : [q])))
    if flavor === :random
        random_state!(rng, tab)
    elseif flavor === :local
        foreach(_ -> local_gate!(), 1:2n)
    elseif flavor === :mixed
        for _ in 1:(n ÷ 2)
            measure!(rng, tab, cmref_random_op(rng, d, n); phase_policy = 1)
        end
    elseif flavor === :young
        for _ in 1:3, q in 1:n
            local_gate!()
            rand(rng) < 0.3 && measure!(rng, tab, SinglePauli(q, 0, 1))
        end
    end
    return tab
end

function cmref_same(a, b)
    a.m == b.m && stabilizer_matrix(a) == stabilizer_matrix(b) && a.iscanonical == b.iscanonical &&
        a.xdotz_cache[1:a.m] == b.xdotz_cache[1:b.m] &&
        (!(a isa DestabilizerTableau) || destabilizer_matrix(a) == destabilizer_matrix(b))
end

cmref_try(f) = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
    try
        f()
    catch e
        e isa ArgumentError || rethrow()
        (:threw, sprint(showerror, e))
    end
end

# The phase of a qubit generator made Hermitian, so that generators stay
# Hermitian and the stabilizer group never holds -I. Measuring a non-Hermitian
# operator under phase_policy 0 or 2 can store one, and then the phase of a
# product depends on the order of the factors.
function cmref_hermitian!(tab)
    (tab.d == 2 && tab.storephase) || return tab
    n = tab.n
    S = stabilizer_matrix(tab)
    for j in 1:tab.m
        isodd(S[2n+1, j] - CM.dot_xz_col(CM._stacked_views(S, n, false)[1], j, 2)) || continue
        S[2n+1, j] = mod(S[2n+1, j] + 1, 4)
    end
    QuditClifford._load_stabilizer_matrix!(tab, S)
    return tab
end

function cmref_fuzz(TT, d, n, flavor, storephase, nsteps, seed)
    rng = Xoshiro(seed)
    tab = cmref_state(rng, TT, d, n, flavor, storephase)
    counts = Dict(:fixed => 0, :append => 0, :threw => 0, :canonical => 0)
    for step in 1:nsteps
        op = cmref_op(rng, tab)
        policy = rand(rng, 0:2)
        out = rand(rng) < 0.5 ? nothing : rand(rng, 0:(d - 1))
        if !CM._commutes_with_generators(tab, CM._layout_marker(tab), op)
            # The random branch only moves the state along; test/measurement_kernel.jl
            # checks it.
            measure!(rng, tab, op; phase_policy = 1)
            continue
        end
        TT === StabilizerTableau && rand(rng) < 0.25 && canonicalize!(tab)
        pre = copy(tab)
        ref = copy(tab)
        ra = Xoshiro(seed + step)
        rb = copy(ra)
        resa = cmref_try(() -> cmref_commuting!(ra, ref, op; outcome = out, phase_policy = policy))
        resb = cmref_try(() -> measure!(rb, tab, op; outcome = out, phase_policy = policy))
        ok = resa == resb && rand(ra, UInt64) == rand(rb, UInt64)
        m0 = pre.m
        if TT === DestabilizerTableau
            ok &= cmref_same(ref, tab)
        else
            ok &= tab == ref && tab.m == ref.m
            if tab.m == m0
                # fixed outcome or error: the generators are untouched
                ok &= stabilizer_matrix(tab) == stabilizer_matrix(pre) && tab.iscanonical == pre.iscanonical
            else
                ok &= stabilizer_matrix(tab)[:, 1:m0] == stabilizer_matrix(pre)[:, 1:m0] &&
                      stabilizer_matrix(tab)[:, m0 + 1] == stabilizer_matrix(ref)[:, m0 + 1] &&
                      all(iszero, stabilizer_matrix(tab)[:, (m0 + 2):n]) && !tab.iscanonical
            end
        end
        if !ok
            @info "mismatch" TT d n flavor storephase seed step op policy out resa resb
            return false, counts
        end
        if resb isa Tuple
            counts[:threw] += 1
        elseif tab.m > m0
            counts[:append] += 1
            cmref_hermitian!(tab)
        else
            counts[:fixed] += 1
        end
        pre.iscanonical && (counts[:canonical] += 1)
        if rand(rng) < 0.2 && n >= 2
            q = rand(rng, 1:n)
            apply!(tab, random_clifford(rng, d, [q, mod1(q + 1, n)]))
        end
    end
    return true, counts
end

@testset "measure!'s commuting branches match the canonicalizing reference" begin
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 5, 31, 257),
        storephase in (true, false)
        @testset "$(nameof(TT)) d=$d storephase=$storephase" begin
            total = Dict(:fixed => 0, :append => 0, :threw => 0, :canonical => 0)
            cases = ((1, :random), (2, :mixed), (3, :local), (5, :young), (8, :mixed),
                     (12, :random), (24, :local), (24, :young), (40, :mixed), (70, :young))
            for (n, flavor) in cases
                for seed in 1:(n <= 12 ? 5 : 2)
                    ok, c = cmref_fuzz(TT, d, n, flavor, storephase, n <= 12 ? 40 : 80,
                                       1000 * d + 17 * n + seed)
                    @test ok
                    mergewith!(+, total, c)
                end
            end
            @test total[:fixed] > 0
            @test total[:append] > 0
            TT === StabilizerTableau && @test total[:canonical] > 0
            d == 2 && storephase && @test total[:threw] > 0
        end
    end
end

@testset "Span solve on a copy finds the dual-basis coefficients" begin
    # Coefficients of an in-span operator are unique, so the copy solve on a
    # non-canonical StabilizerTableau must give exactly the DestabilizerTableau's
    # pairings. n = 64, 65 and 130 put the generator rows on word boundaries of
    # the bit-packed workspace; d = 131 takes the UInt16 lanes of the narrow
    # update and 257 the Int workspace.
    for d in (2, 3, 131, 257), n in (1, 2, 7, 64, 65, 130), seed in 1:2
        rng = Xoshiro(10d + n + seed)
        D = DestabilizerTableau(d, n; state = :Z)
        random_state!(rng, D)
        # Drop generators from the end, as in a mixed state.
        m = seed == 1 ? n : rand(rng, 0:n)
        S = StabilizerTableau(d, stabilizer_matrix(D)[:, 1:m]; m = m, check = false)
        @test !S.iscanonical
        for _ in 1:3
            xz = zeros(Int, 2n)
            for j in 1:m
                xz .= mod.(xz .+ rand(rng, 0:(d - 1)) .* stabilizer_matrix(D)[1:(2n), j], d)
            end
            op = GeneralPauli(xz, 0)
            CM.coeffs_from_generators!(D, CM._layout_marker(D), op)
            stab_before = copy(stabilizer_matrix(S))
            CM._span_coeffs_keep_basis!(S, CM._layout_marker(S), op)
            @test S.c_workspace[1:m] == D.c_workspace[1:m]
            @test CM._in_span_from_coeffs!(S, CM._layout_marker(S), op)
            @test stabilizer_matrix(S) == stab_before
            @test !S.iscanonical
        end
    end
end

cmref_support(S, n, j) = [q for q in 1:n if S[q, j] != 0 || S[n + q, j] != 0]

# A sparse operand from the exponent vector `xz` on its support, as an NPauli,
# or `nothing` if that has more than `kmax` sites.
function cmref_sparse(xz, n, kmax; phase = 0)
    sites = [q for q in 1:n if xz[q] != 0 || xz[n + q] != 0]
    (isempty(sites) || length(sites) > kmax) && return nothing
    return NPauli(Tuple(sites), Tuple(xz[sites]), Tuple(xz[n .+ sites]), phase)
end

@testset "Local span solve on the operand's sites" begin
    # A non-canonical StabilizerTableau tries the generators supported inside
    # the operand's sites S before the full solve. It succeeds exactly when the
    # operand is in the span and every generator of its (unique) decomposition
    # lies inside S, and then its coefficients are the dual pairings; otherwise
    # it declines and the full solve finds them.
    for d in (2, 3, 131, 257), (E, layout) in ((nothing, :generator), (nothing, :qudit),
                                                (:bits, :generator), (:bits, :qudit))
        E === :bits && d != 2 && continue
        kw = E === :bits ? (eltype = QuditClifford.Bits, layout = layout) : (layout = layout,)
        n = 12
        counts = Dict(true => 0, false => 0)
        for seed in 1:4
            rng = Xoshiro(100d + 10seed + (layout === :qudit) + 2 * (E === :bits))
            D = DestabilizerTableau(d, n; state = :Z)
            # Z₁ now needs the product of two generators with site-2 support.
            # This guarantees an in-span fallback on every Julia RNG version.
            apply!(D, SUM(2, 1))
            # Sites 3:4 keep their local Z generators.
            for _ in 1:30
                q = rand(rng, 5:11)
                apply!(D, random_clifford(rng, d, [q, q + 1]))
                rand(rng) < 0.2 && measure!(rng, D, SinglePauli(rand(rng, 5:12), 0, 1))
            end
            SD = stabilizer_matrix(D)
            S = StabilizerTableau(d, copy(SD); m = n, check = false, kw...)
            S.iscanonical = false
            L = CM._layout_marker(S)
            ops = Any[SinglePauli(1, 0, 1), SinglePauli(2, 0, 1, 3), SinglePauli(3, 0, d - 1),
                      DoublePauli(1, 0, 1, 4, 0, d == 2 ? 1 : 2),
                      NPauli((1, 2, 3), (0, 0, 0), (0, 0, 0), 1),
                      NPauli((4, 1, 3, 2), (0, 0, 0, 0), (1, 1, 1, 1)),
                      [SinglePauli(q, 0, 1) for q in 5:n]...]
            # Products of a few generators, on their support.
            for _ in 1:40
                xz = zeros(Int, 2n)
                for j in randperm(rng, n)[1:rand(rng, 1:3)]
                    xz .= mod.(xz .+ rand(rng, 1:(d - 1)) .* SD[1:(2n), j], d)
                end
                op = cmref_sparse(xz, n, CM._LOCAL_SPAN_MAX_WEIGHT; phase = rand(rng, 0:3))
                op === nothing || push!(ops, op)
            end
            for op in ops
                CM._commutes_with_generators(S, L, op) || continue
                CM.coeffs_from_generators!(D, CM._layout_marker(D), op)
                c = D.c_workspace[1:n]
                in_span = CM._in_span_from_coeffs!(D, CM._layout_marker(D), op)
                sites = collect(CM._few_qudit_pauli_data(op)[1])
                expected = in_span && all(j -> c[j] == 0 || cmref_support(SD, n, j) ⊆ sites, 1:n)
                @test CM._local_span_coeffs!(S, L, op) == expected
                counts[expected] += 1
                expected && @test S.c_workspace[1:n] == c
                CM._span_coeffs_keep_basis!(S, L, op)
                @test S.c_workspace[1:n] == c
                @test !S.iscanonical
                @test stabilizer_matrix(S) == SD
                # The fixed outcome agrees with the destabilizer tableau's.
                @test measure!(copy(S), op; phase_policy = 1) == measure!(copy(D), op; phase_policy = 1)
            end
            # The initial SUM makes Z₁ a two-generator product even though
            # the observable is local. It must take the full solve.
            z1 = SinglePauli(1, 0, 1)
            @test !CM._local_span_coeffs!(S, L, z1)
            CM._span_coeffs_keep_basis!(S, L, z1)
            @test count(!iszero, S.c_workspace[1:n]) == 2
            @test CM._in_span_from_coeffs!(S, L, z1)
            # Too many sites for the local solve.
            big = NPauli(Tuple(1:9), ntuple(_ -> 0, 9), ntuple(_ -> 0, 9))
            @test !CM._local_span_coeffs!(S, L, big)
            # A mixed state without generator 1: Z on its site is outside the span.
            M = StabilizerTableau(d, SD[:, 2:n]; m = n - 1, check = false, kw...)
            M.iscanonical = false
            op = SinglePauli(1, 0, 1)
            @test !CM._local_span_coeffs!(M, CM._layout_marker(M), op)
            @test measure!(M, op; outcome = 0) == 0
            @test M.m == n
        end
        @test counts[true] > 0
        @test counts[false] > 0
    end
end

@testset "GF(2) back-substitution packs coefficients into Int32 or Int64" begin
    # generator_workspace holds Int, which is Int32 on 32-bit hosts: the packed
    # coefficient words must survive being split into two entries.
    for n in (40, 64, 65, 130)
        rng = Xoshiro(n)
        D = DestabilizerTableau(2, n; state = :Z)
        random_state!(rng, D)
        S = StabilizerTableau(2, copy(stabilizer_matrix(D)); m = n, check = false)
        xz = mod.(stabilizer_matrix(D)[1:(2n), :] * rand(rng, 0:1, n), 2)
        CM.coeffs_from_generators!(D, CM._layout_marker(D), GeneralPauli(xz, 0))
        for T in (Int32, Int64)
            CM._copy_generator_rows!(S.bit_workspace, CM._stab(S, CM._layout_marker(S)), n)
            c = zeros(Int, n)
            rank = CM._solve_generator_rows!(S.bit_workspace, copy(xz), zeros(Int, n), c,
                                             zeros(T, 2n), n, n)
            @test rank == n
            @test c == D.c_workspace[1:n]
        end
    end
    cw = zeros(Int32, 4)
    CM._set_coeff_bit!(cw, 1)
    CM._set_coeff_bit!(cw, 33)
    CM._set_coeff_bit!(cw, 64)
    CM._set_coeff_bit!(cw, 65)
    @test CM._coeff_word(cw, 1) == (UInt64(1) | UInt64(1) << 32 | UInt64(1) << 63)
    @test CM._coeff_word(cw, 2) == 1
end

@testset "Dependent generators get coefficient zero" begin
    # Outside the contract (check=false): generator 2 repeats generator 1, so
    # no pivot takes lead 2, and the solve still finds op = g1.
    for d in (2, 3, 257)
        n = 6
        raw = copy(stabilizer_matrix(StabilizerTableau(d, n; state = :Z)))
        raw[:, 2] = raw[:, 1]
        S = StabilizerTableau(d, raw; m = n, check = false)
        S.iscanonical = false
        op = SinglePauli(1, 0, 1)
        CM._span_coeffs_keep_basis!(S, CM._layout_marker(S), op)
        @test S.c_workspace[1:n] == [1, 0, 0, 0, 0, 0]
        @test CM._in_span_from_coeffs!(S, CM._layout_marker(S), op)
    end
end

@testset "Generator rows are copied site by site" begin
    for (d, E) in ((2, Int), (3, UInt8), (3, Int), (257, UInt16), (257, Int)),
        n in (1, 9, 64, 65, 130)
        ws_of = CM._rank_workspace
        rng = Xoshiro(n + d)
        S = StabilizerTableau(d, n; state = :Z, eltype = E)
        random_state!(rng, S)
        for m in unique((0, 1, n ÷ 2, n - 1, n))
            m < 0 && continue
            S.m = m
            ws = ws_of(S)
            CM._copy_generator_rows!(ws, CM._stab(S, CM._layout_marker(S)), m)
            h = size(ws, 1) >> 1
            for q in 1:n, j in 1:m
                if d == 2
                    w = (j - 1) >> 6 + 1
                    b = (j - 1) & 63
                    @test (ws[w, q] >> b) & 1 == stabilizer_matrix(S)[q, j]
                    @test (ws[h + w, q] >> b) & 1 == stabilizer_matrix(S)[n + q, j]
                else
                    @test ws[j, q] == stabilizer_matrix(S)[q, j]
                    @test ws[h + j, q] == stabilizer_matrix(S)[n + q, j]
                end
            end
            if d == 2 && m % 64 != 0
                # bits past the last generator stay zero
                @test all(q -> ws[cld(m, 64), q] >> (m % 64) == 0, 1:n)
            end
        end
        S.m = n
    end
end

@testset "measure! keeps a StabilizerTableau's generator basis on commuting operators" begin
    for d in (2, 3)
        rng = Xoshiro(d)
        n = 12
        S = StabilizerTableau(d, n; state = :Z)
        random_state!(rng, S)
        before = copy(stabilizer_matrix(S))
        @test !S.iscanonical
        # Fixed outcome: columns, order and flag unchanged.
        xz = mod.(stabilizer_matrix(S)[1:(2n), 3] .+ stabilizer_matrix(S)[1:(2n), 7], d)
        # Hermitian at d = 2: phase exponent ≡ x·z (mod 2).
        op = GeneralPauli(xz, d == 2 ? mod(sum(xz[1:n] .* xz[n+1:2n]), 2) : 0)
        expected = expect_int!(copy(S), op)
        t = measure!(S, op)
        @test stabilizer_matrix(S) == before
        @test !S.iscanonical
        @test (d == 2 ? 2t : t) == expected
        # A canonical tableau stays canonical.
        canonicalize!(S)
        canon = copy(stabilizer_matrix(S))
        measure!(S, op)
        @test S.iscanonical
        @test stabilizer_matrix(S) == canon
        # Appending: the old columns stay as they were.
        M = StabilizerTableau(d, stabilizer_matrix(S)[:, 1:5]; m = 5, check = false)
        M.iscanonical = false
        old = copy(stabilizer_matrix(M))
        target = findfirst(q -> CM._commutes_with_generators(M, CM._layout_marker(M), SinglePauli(q, 0, 1)) &&
                                !CM.in_span_and_coeffs!(copy(M), CM._layout_marker(M), SinglePauli(q, 0, 1)), 1:n)
        @test target !== nothing
        measure!(M, SinglePauli(target, 0, 1); outcome = 0)
        @test M.m == 6
        @test stabilizer_matrix(M)[:, 1:5] == old[:, 1:5]
        @test !M.iscanonical
    end
end

function cmref_allocs(rng, tab, op)
    warm = copy(tab)
    t = copy(tab)
    measure!(rng, warm, op; outcome = 0, phase_policy = 1)
    return @allocated measure!(rng, t, op; outcome = 0, phase_policy = 1)
end

@testset "measure! allocates nothing in the commuting branches" begin
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 31, 257)
        n = 64
        rng = Xoshiro(5)
        # Pure, not canonical: Z on a qudit is a fixed outcome after the gates
        # only on product-like sites, so take products of generators.
        tab = TT(d, n; state = :Z)
        for q in 1:2:(n - 1)
            apply!(tab, random_clifford(rng, d, [q, q + 1]))
        end
        inspan = GeneralPauli(mod.(stabilizer_matrix(tab)[1:(2n), 2] .+ stabilizer_matrix(tab)[1:(2n), 9], d), 0)
        @test cmref_allocs(rng, tab, inspan) == 0
        # Mixed: an operator outside the span is appended.
        mixed = TT(d, n; state = :mixed)
        for q in 1:n
            measure!(rng, mixed, SinglePauli(q, 0, 1); outcome = 0)
            q == n ÷ 2 && break
        end
        for q in 1:2:(n ÷ 2)
            apply!(mixed, random_clifford(rng, d, [q, q + 1]))
        end
        @test cmref_allocs(rng, mixed, SinglePauli(n, 0, 1)) == 0
        @test cmref_allocs(rng, mixed, DoublePauli(n - 1, 1, 0, n, 1, 0)) == 0
    end
end

@testset "Empty-support and dense commuting measurements" begin
    for layout in (:generator, :qudit), (d, E) in ((2, UInt8), (2, Bits), (3, UInt8))
        tab = StabilizerTableau(d, 4; state=:Z, layout, eltype=E)
        rng = Xoshiro(42)
        measure!(rng, tab, SinglePauli(1, 1, 0); outcome=1)
        @test !tab.iscanonical
        before = stabilizer_matrix(tab)

        # The dense representation of X₁ needs the full coefficient solve.
        dense_x = GeneralPauli([1, 0, 0, 0, 0, 0, 0, 0], 0)
        @test !CM._local_span_coeffs!(tab, CM._layout_marker(tab), dense_x)
        @test measure!(rng, tab, dense_x) == 1

        # A scalar identity has no generator factors, even with stale coefficients.
        fill!(tab.c_workspace, 1)
        scalar = NPauli((), (), (), d == 2 ? 2 : 1)
        @test measure!(rng, tab, scalar) == 1
        @test all(iszero, tab.c_workspace)
        @test stabilizer_matrix(tab) == before && !tab.iscanonical
        @test rand(rng, UInt64) == rand(Xoshiro(42), UInt64)
    end
end

@testset "Commuting fallback with cancelling off-site support" begin
    for layout in (:generator, :qudit), E in (UInt8, Bits)
        # Z₁Z₃ and Z₂Z₃ multiply to Z₁Z₂. Neither generator lies inside {1, 2}.
        raw = zeros(Int, 17, 2)
        raw[9, 1] = raw[10, 2] = raw[11, 1] = raw[11, 2] = 1
        raw[17, 1] = 2
        tab = StabilizerTableau(2, raw; m=2, eltype=E, layout, check=false)
        tab.iscanonical = false
        op = DoublePauli(1, 0, 1, 2, 0, 1)
        @test !CM._local_span_coeffs!(tab, CM._layout_marker(tab), op)
        rng = Xoshiro(42)
        before = stabilizer_matrix(tab)
        @test measure!(rng, tab, op) == 1
        @test stabilizer_matrix(tab) == before && !tab.iscanonical && tab.m == 2
        @test rand(rng, UInt64) == rand(Xoshiro(42), UInt64)

        # Raw dependent generators can fill capacity without spanning Z₂.
        raw = zeros(Int, 17, 8)
        raw[9, :] .= 1
        tab = StabilizerTableau(2, raw; m=8, eltype=E, layout, check=false)
        tab.iscanonical = false
        rng = Xoshiro(123)
        before = stabilizer_matrix(tab)
        @test_throws ArgumentError measure!(rng, tab, SinglePauli(2, 0, 1))
        @test stabilizer_matrix(tab) == before && !tab.iscanonical && tab.m == 8
        @test rand(rng, UInt64) == rand(Xoshiro(123), UInt64)
    end
end
