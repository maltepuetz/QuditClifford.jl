using QuditClifford, Test, Random
include(joinpath(@__DIR__, "env_switch.jl"))
const ng_QC = QuditClifford

# The `st_` helpers live in test/storage_helpers.jl.
isdefined(Main, :st_padding_zero) || include(joinpath(@__DIR__, "storage_helpers.jl"))

# The gate-specific kernels of the named gates on qudit-major storage
# (src/apply_named.jl, and the word loops of src/apply_bits.jl), against the
# generic kernel after every call.

const ng_TYPES = (StabilizerTableau, DestabilizerTableau)

# The storage types a tableau at dimension `d` admits.
ng_eltypes(d) = d == 2 ? (Bits, UInt8, UInt16, Int) :
    Tuple(filter(E -> ng_QC._eltype_admissible(E, d), (UInt8, UInt16, Int)))

# The reference: the generic kernel, whatever `apply!` would choose.
ng_generic!(t, g) = ng_QC._apply_prepared!(t, ng_QC._prepare(g, t.d, t.inversemod, t.storephase))

# Everything a gate may write: every generator slot of every block, the
# phases, the cache, the canonical flag and the support bounds.
function ng_same(a, b)
    ok = a.m == b.m && a.iscanonical == b.iscanonical &&
         stabilizer_matrix(a) == stabilizer_matrix(b) &&
         collect(a.xdotz_cache) == collect(b.xdotz_cache) &&
         a.support_lo == b.support_lo && a.support_hi == b.support_hi &&
         a.support_gate_state == b.support_gate_state &&
         a.only_bounded_col == b.only_bounded_col
    a isa DestabilizerTableau && (ok &= destabilizer_matrix(a) == destabilizer_matrix(b))
    return ok && st_capacity_zero(a) && st_padding_zero(a)
end

# A coefficient for dimension `d`: every residue, from reduced and unreduced
# values of either sign.
ng_coeff(rng, d) = rand(rng, (0, 1, d - 1, rand(rng, 0:d - 1), rand(rng, -3d:3d)))

function ng_gate(rng, d, n)
    p = randperm(rng, n)
    kind = n == 1 ? rand(rng, 4:7) : rand(rng, 1:7)
    kind == 1 && return SUM(p[1], p[2], ng_coeff(rng, d))
    kind == 2 && return CPhase(p[1], p[2], ng_coeff(rng, d))
    kind == 3 && return SWAP(p[1], p[2])
    kind == 4 && return Fourier(p[1])
    kind == 5 && return Phase(p[1])
    if kind == 6
        a = ng_coeff(rng, d)
        return Multiplier(p[1], mod(a, d) == 0 ? a + 1 : a)
    end
    return PauliGate(p[1], ng_coeff(rng, d), ng_coeff(rng, d))
end

# A seeded stream of named gates on a random state with `m` generators, applied
# through `apply!` to one copy and through the generic kernel to the other.
# Every fifteenth step measures one qudit on both, which moves the support
# bounds out of their steady state. Every fifth seed uses the inverse computed
# on demand.
function ng_check_stream(TT, d, E, n, m, storephase, layout, seed; ngates = 90,
                         inversemod = seed % 5 == 0 ? ng_QC.JustInTimeInvMod() :
                                      ng_QC.PrecomputedInvMod(d))
    rng = Xoshiro(seed)
    t = TT(d, n; eltype = E, storephase, layout, inversemod)
    random_state!(rng, t; m)
    u = copy(t)
    ok = ng_same(t, u)
    for i in 1:ngates
        g = ng_gate(rng, d, n)
        apply!(t, g)
        ng_generic!(u, g)
        if i % 15 == 0
            op = rand(rng, Bool) ? SinglePauli(rand(rng, 1:n), 1, 0) :
                                   SinglePauli(rand(rng, 1:n), 0, 1)
            s = rand(rng, UInt)
            measure!(Xoshiro(s), t, op)
            measure!(Xoshiro(s), u, op)
        end
        ok &= ng_same(t, u)
        ok || (@error "kernel differs from the generic path" TT d E n m storephase layout i g; break)
    end
    return ok
end

# Dimensions at the boundaries of the primitives' tiers: the narrow Shoup lane
# changes at 2d = 2^8 (127, 131) and 2^16 (32749, 32771), the storage type at
# 251/257 and 65521, and 1000003 has no Barrett constant on `Int` storage.
function ng_dimensions()
    ds = [2, 3, 5, 7, 127, 131, 251, 257, 4093]
    Sys.WORD_SIZE == 64 && append!(ds, (32749, 32771, 65521, 1000003))
    return ds
end

@testset "named gate kernels" begin

@testset "named gates match the generic kernel" begin
    seed = 0
    for TT in ng_TYPES, storephase in (true, false), d in ng_dimensions(),
        E in ng_eltypes(d), n in (1, 2, 5, 64, 130)

        # Pure and mixed states; the last case of each size has few generators.
        for m in unique((n, max(1, n - 2), max(1, n ÷ 3)))
            seed += 1
            (n > 5 && m != n && isodd(seed)) && continue
            @test ng_check_stream(TT, d, E, n, m, storephase, :qudit, seed)
        end
    end
end

@testset "generator-major and the overflow-safe tier keep the generic kernel" begin
    seed = 10_000
    for TT in ng_TYPES, storephase in (true, false), d in (2, 3, 257), E in ng_eltypes(d)
        seed += 1
        @test ng_check_stream(TT, d, E, 9, 7, storephase, :generator, seed; ngates = 60)
    end
    for TT in ng_TYPES
        @test ng_QC._named_kernel_tier(TT(2, 4; eltype = Bits))
        @test ng_QC._named_kernel_tier(TT(251, 4; eltype = UInt8))
        @test ng_QC._named_kernel_tier(TT(257, 4; eltype = UInt16))
        @test ng_QC._named_kernel_tier(TT(3, 4; eltype = Int))
    end
    if Sys.WORD_SIZE == 64
        # 4 (d-1)^2 overflows `Int`, so `Int` storage runs the overflow-safe
        # tier of the generic kernel. No inverse table at this size.
        d = 2147483647
        jit = ng_QC.JustInTimeInvMod()
        for TT in ng_TYPES, storephase in (true, false)
            @test !ng_QC._named_kernel_tier(TT(d, 2; eltype = Int, inversemod = jit))
            @test ng_check_stream(TT, d, Int, 2, 2, storephase, :qudit, 20_001; ngates = 60,
                                  inversemod = jit)
        end
    end
end

# A tableau whose generators take every value of the target coordinates on
# qudits 1 and 2: generator `j` holds the base-`d` digits of `j - 1` as
# `(x1, x2, z1, z2)`. The other entries, the phases and the destabilizer block
# are random, and the cache is recomputed, so each closed form is compared with
# the generic evaluators for every input. Gates do not need the generators to
# commute.
function ng_exhaustive_tableau(TT, d, E, storephase, rng)
    n = d^4
    t = TT(d, n; state = :product, eltype = E, storephase, layout = :qudit)
    L = ng_QC._layout_marker(t)
    blocks = t isa DestabilizerTableau ? (ng_QC._stab(t, L), ng_QC._destab(t, L)) :
             (ng_QC._stab(t, L),)
    for (k, b) in enumerate(blocks), j in 1:n, q in 1:n
        ng_QC._xset!(b, rand(rng, 0:d - 1), q, j)
        ng_QC._zset!(b, rand(rng, 0:d - 1), q, j)
    end
    stab = blocks[1]
    for j in 1:n
        v = digits(j - 1; base = d, pad = 4)
        ng_QC._xset!(stab, v[1], 1, j); ng_QC._xset!(stab, v[2], 2, j)
        ng_QC._zset!(stab, v[3], 1, j); ng_QC._zset!(stab, v[4], 2, j)
        storephase && (ng_QC._phase(t)[j] = rand(rng, 0:ng_QC.phase_modulus(d) - 1))
        t.xdotz_cache[j] = mod(sum(ng_QC._xget(stab, q, j) * ng_QC._zget(stab, q, j) for q in 1:n), d)
    end
    ng_QC._full_support!(t)
    t.iscanonical = false
    return t
end

function ng_all_gates(d)
    gates = Any[Fourier(1), Fourier(2), Phase(1), Phase(2), SWAP(1, 2), SWAP(2, 1)]
    for a in 0:d - 1
        push!(gates, SUM(1, 2, a), SUM(2, 1, a), CPhase(1, 2, a), CPhase(2, 1, a))
        a == 0 || push!(gates, Multiplier(1, a), Multiplier(2, a))
        for b in 0:d - 1
            push!(gates, PauliGate(1, a, b), PauliGate(2, a, b))
        end
    end
    return gates
end

@testset "closed forms for every value of the target coordinates" begin
    rng = Xoshiro(41)
    for TT in ng_TYPES, storephase in (true, false), d in (2, 3, 5), E in ng_eltypes(d)
        t = ng_exhaustive_tableau(TT, d, E, storephase, rng)
        ok = true
        for g in ng_all_gates(d)
            # Each gate starts from the tableau that holds every input.
            a = copy(t)
            b = copy(t)
            apply!(a, g)
            ng_generic!(b, g)
            ok &= ng_same(a, b)
            ok || (@error "closed form differs" TT d E storephase g; break)
        end
        @test ok
    end
end

@testset "parameters, errors and empty tableaux" begin
    for TT in ng_TYPES, d in (2, 3, 31), E in ng_eltypes(d)
        n = 6
        t = TT(d, n; eltype = E, layout = :qudit)
        random_state!(Xoshiro(5), t; m = n)
        ref = copy(t)

        # Invalid input throws before anything is written.
        @test_throws ArgumentError apply!(t, Multiplier(1, 0))
        @test_throws ArgumentError apply!(t, Multiplier(2, -3d))
        for g in (Fourier(n + 1), Phase(n + 1), Multiplier(n + 1, 1), PauliGate(n + 1, 1, 0),
                  SUM(1, n + 1), SUM(n + 2, 1), CPhase(n + 1, 2), SWAP(3, n + 1))
            @test_throws ArgumentError apply!(t, g)
        end
        @test ng_same(t, ref)
        # The messages of the generic path.
        msg(f) = try f(); "" catch e; sprint(showerror, e) end
        for g in (SUM(1, n + 1), SUM(n + 2, n + 1), Fourier(n + 3), Multiplier(1, d))
            @test msg(() -> apply!(t, g)) ==
                  msg(() -> invoke(apply!, Tuple{AbstractTableau, AbstractClifford}, copy(t), g))
        end
        # A bad target is reported before a bad coefficient, as before.
        @test occursin("outside the register", msg(() -> apply!(t, Multiplier(n + 1, 0))))
        @test ng_same(t, ref)

        # Identities and extreme coefficients.
        gates = Any[SUM(1, 2, 0), SUM(1, 2, d), CPhase(3, 1, 0), CPhase(3, 1, -d),
                    Multiplier(4, 1), Multiplier(4, d + 1), PauliGate(5, 0, 0), PauliGate(5, d, 2d),
                    SUM(2, 3, typemax(Int)), SUM(2, 3, typemin(Int)),
                    CPhase(1, 6, typemax(Int)), CPhase(1, 6, typemin(Int)),
                    PauliGate(2, typemin(Int), typemax(Int))]
        mod(typemax(Int), d) == 0 || push!(gates, Multiplier(3, typemax(Int)))
        mod(typemin(Int), d) == 0 || push!(gates, Multiplier(3, typemin(Int)))
        for g in gates
            canonicalize!(t); canonicalize!(ref)
            apply!(t, g)
            ng_generic!(ref, g)
            @test ng_same(t, ref)
            @test !t.iscanonical
        end

        # No active generator: nothing to update, and the flag is still cleared.
        for storephase in (true, false)
            e = TT(d, n; state = :mixed, eltype = E, storephase, layout = :qudit)
            f = copy(e)
            @test e.m == 0
            for g in (Fourier(1), Phase(2), Multiplier(3, 1), PauliGate(1, 1, 1), SUM(1, 2),
                      CPhase(2, 3), SWAP(1, 4))
                @test apply!(e, g) === e
                ng_generic!(f, g)
                @test ng_same(e, f)
            end
            @test !e.iscanonical
        end
    end
end

# Bytes allocated by a second `apply!` of `g`.
function ng_allocations(t, g)
    apply!(t, g)
    return @allocated apply!(t, g)
end

@testset "named gates allocate nothing" begin
    for TT in ng_TYPES, storephase in (true, false), d in (2, 3, 131, 257), E in ng_eltypes(d)
        t = TT(d, 70; eltype = E, storephase, layout = :qudit)
        random_state!(Xoshiro(9), t; m = 66)
        for g in (Fourier(3), Phase(70), Multiplier(5, d - 1), Multiplier(5, 2d + 1),
                  PauliGate(7, 1, 0), PauliGate(7, 1, d - 1), SUM(1, 2), SUM(69, 4, d - 1),
                  SUM(8, 9, 3), CPhase(2, 66), CPhase(3, 5, 2), SWAP(1, 70))
            @test ng_allocations(t, g) == 0
        end
    end
end

@testset "elementwise product mod d" begin
    # UInt8: every pair of residues at every prime the type admits.
    for d in filter(ng_QC.Primes.isprime, 2:251)
        u = UInt8[a for a in 0:d - 1 for _ in 0:d - 1]
        v = UInt8[b for _ in 0:d - 1 for b in 0:d - 1]
        w = fill(0xff, length(u))
        @test ng_QC._mulcols_mod!(w, u, v, d) === w
        @test w == mod.(Int.(u) .* Int.(v), d)
    end
    rng = Xoshiro(17)
    cases = Any[(UInt16, 2), (UInt16, 3), (UInt16, 251), (UInt16, 257), (UInt16, 32749),
                (UInt16, 32771), (UInt16, 65521), (Int, 2), (Int, 3), (Int, 131), (Int, 251),
                (Int, 4093), (Int, 23167)]
    Sys.WORD_SIZE == 64 && push!(cases, (Int, 65521), (Int, 65537), (Int, 148931), (Int, 1000003),
                                 (Int, 1000000007))
    for (E, d) in cases
        u = E.(rand(rng, 0:d - 1, 4000))
        v = E.(rand(rng, 0:d - 1, 4000))
        # The largest products, and zeros.
        u[1:4] .= E.((d - 1, d - 1, 0, d - 1)); v[1:4] .= E.((d - 1, 0, d - 1, 1))
        w = similar(u)
        ng_QC._mulcols_mod!(w, u, v, d)
        @test w == mod.(widen.(Int.(u)) .* Int.(v), d)
        # A square reads one vector twice.
        ng_QC._mulcols_mod!(w, u, u, d)
        @test w == mod.(widen.(Int.(u)) .* Int.(u), d)
    end
    # Empty columns.
    @test ng_QC._mulcols_mod!(UInt8[], UInt8[], UInt8[], 3) == UInt8[]
    @test ng_QC._mulcols_mod!(Int[], Int[], Int[], 3) == Int[]
end

@testset "column loops" begin
    rng = Xoshiro(23)
    for (E, d) in ((UInt8, 2), (UInt8, 3), (UInt8, 251), (UInt16, 257), (UInt16, 65521),
                   (Int, 2), (Int, 5), (Int, 4093))
        x = E.(rand(rng, 0:d - 1, 301)); z = E.(rand(rng, 0:d - 1, 301))
        x[1] = 0; z[1] = 0; z[2] = 0
        x0, z0 = copy(x), copy(z)
        ng_QC._fourier_cols!(x, z, d)
        @test x == mod.(-Int.(z0), d) && z == x0
        ng_QC._swap_cols!(x, z)
        @test z == mod.(-Int.(z0), d) && x == x0
    end
    # The multiplier loops: the tiers of src/modular.jl and, on `Int` columns
    # past its Barrett table, the widened-product reduction.
    cases = Any[(UInt8, 3), (UInt8, 127), (UInt8, 131), (UInt8, 251), (UInt16, 257),
                (UInt16, 32749), (UInt16, 32771), (UInt16, 65521), (Int, 3), (Int, 5), (Int, 31), (Int, 1021),
                (Int, 1031), (Int, 4093), (Int, 23167)]
    Sys.WORD_SIZE == 64 && push!(cases, (Int, 65521), (Int, 65537), (Int, 1000003),
                                 (Int, 2147483647))
    for (E, d) in cases
        @test ng_QC._named_wide(E, 2, d) == (E === Int && d > 3)
        @test !ng_QC._named_wide(E, 1, d) && !ng_QC._named_wide(E, d - 1, d)
        x = E.(rand(rng, 0:d - 1, 301)); y = E.(rand(rng, 0:d - 1, 301))
        x[1:4] .= E.((d - 1, d - 1, 0, 0)); y[1:4] .= E.((d - 1, 0, d - 1, 0))
        X, Y = big.(x), big.(y)
        for a in (0, 1, 2, d ÷ 2, d - 2, d - 1, rand(rng, 0:d - 1))
            a < d || continue
            w = copy(x)
            @test ng_QC._named_addmul!(w, y, a, d) === w && w == mod.(X .+ a .* Y, d)
            w = copy(x)
            @test ng_QC._named_submul!(w, y, a, d) === w && w == mod.(X .- a .* Y, d)
            w = copy(x)
            @test ng_QC._named_mulcopy!(w, y, a, d) === w && w == mod.(a .* Y, d)
            w = copy(x)
            @test ng_QC._named_scale!(w, a, d) === w && w == mod.(a .* X, d)
        end
        w = copy(x)
        @test ng_QC._named_double!(w, d) === w && w == mod.(2 .* X, d)
    end
    # The reduction itself, up to the largest value and modulus of each lane.
    for W in (UInt16, UInt32, UInt64)
        top = typemax(W)
        half = Int128(top >> 1) + 1
        for dd in (2, 3, 251, 257, 32771, 65521, 1000003, half - 19, half)
            (dd <= half && dd <= typemax(Int)) || continue
            d = Int(dd)
            M = ng_QC._mulhi_constant(W, d)
            ps = W[0, 1, d - 1, d % W, top - 1, top]
            append!(ps, rand(rng, W, 300))
            2 * Int128(d) - 1 <= top && push!(ps, (2 * Int128(d) - 1) % W)
            @test all(p -> ng_QC._mulhi_reduce(p, M, d % W) == p % (d % W), ps)
        end
    end
    # C(x, 2) mod d, for every residue of the narrow types and sampled ones.
    for (E, d) in ((UInt8, 3), (UInt8, 251), (UInt16, 257), (UInt16, 65521), (Int, 3),
                   (Int, 4093), (Int, 23167),
                   (Sys.WORD_SIZE == 64 ? ((Int, 65521), (Int, 65537), (Int, 1000003),
                                           (Int, 2147483647)) : ())...)
        x = d <= 65521 ? E.(0:d - 1) : E.(vcat(0, 1, d - 1, rand(rng, 0:d - 1, 2000)))
        w = similar(x)
        @test ng_QC._choose2_mod!(w, x, d) === w
        @test w == mod.((big.(x) .* (big.(x) .- 1)) .÷ 2, d)
    end
    @test ng_QC._named_lane32(65536) && !ng_QC._named_lane32(65537)
    v = rand(rng, 0:3, 50); w = rand(rng, UInt8(0):UInt8(1), 50); v0 = copy(v)
    ng_QC._qm_add_twice_mod4!(v, w, 40)
    @test v[1:40] == mod.(v0[1:40] .+ 2 .* w[1:40], 4) && v[41:50] == v0[41:50]
    v = rand(rng, 0:6, 50); w8 = rand(rng, UInt8(0):UInt8(6), 50); v0 = copy(v)
    ng_QC._qm_add_deltas!(v, w8, 40, 7)
    @test v[1:40] == mod.(v0[1:40] .+ w8[1:40], 7) && v[41:50] == v0[41:50]
end


@testset "kernel pieces called on their own" begin
    rng = Xoshiro(31)
    # The lane loops, in both lanes where the host has two.
    lanes = Any[(UInt32, 5), (UInt32, 4093), (UInt32, 23167), (UInt, 4093)]
    Sys.WORD_SIZE == 64 && push!(lanes, (UInt32, 65521), (UInt, 65537), (UInt, 1000003))
    for (W, d) in lanes
        x = rand(rng, 0:d - 1, 301); y = rand(rng, 0:d - 1, 301)
        x[1:3] .= (d - 1, 0, d - 1); y[1:3] .= (d - 1, d - 1, 0)
        X, Y = big.(x), big.(y)
        for a in (2, d - 2, rand(rng, 0:d - 1))
            w = copy(x)
            @test ng_QC._addmul_lane!(W, w, y, a, d) === w && w == mod.(X .+ a .* Y, d)
            w = copy(x)
            @test ng_QC._mulcopy_lane!(W, w, y, a, d) === w && w == mod.(a .* Y, d)
            w = copy(x)
            @test ng_QC._scale_lane!(W, w, a, d) === w && w == mod.(a .* X, d)
        end
        w = similar(x)
        @test ng_QC._mulcols_lane!(W, w, x, y, d) === w && w == mod.(X .* Y, d)
        @test ng_QC._choose2_lane!(W, w, x, d) === w && w == mod.((X .* (X .- 1)) .÷ 2, d)
    end
    # The steps of `_named_apply!`, one call each, against `apply!`.
    L = ng_QC.QuditMajor()
    for TT in (StabilizerTableau, DestabilizerTableau),
        (d, E) in ((2, Bits), (2, UInt8), (3, UInt8), (257, UInt16), (5, Int)),
        storephase in (true, false)

        t = TT(d, 70; eltype = E, storephase, layout = :qudit)
        random_state!(rng, t; m = 70)
        for g in (Fourier(3), Phase(69), Multiplier(2, d - 1), PauliGate(5, 1, d - 1),
                  SUM(1, 70, d - 1), CPhase(64, 65, 1), SWAP(7, 66))
            u = copy(t)
            apply!(u, g)
            r = ng_QC._named_residues(g, d, t.inversemod)
            ng_QC._before_gate!(t, L, ng_QC._clifford_targets(g))
            if E === Bits
                nw = ng_QC._nwords(t.m)
                ng_QC._bit_named!(ng_QC._stab(t, L), ng_QC._bit_phase_planes(t),
                                  ng_QC._bit_cache(t), nw, g, r)
                ng_QC._bit_named_duals!(t, L, nw, g, r)
            else
                stab = ng_QC._stab(t, L)
                phase = storephase ? ng_QC._phase(t) : nothing
                ng_QC._named_deltas!(t, stab, t.m, d, phase, ng_QC._qm_cache(t), g, r)
                ng_QC._named_block!(stab, t.m, d, g, r)
                ng_QC._named_duals!(t, L, t.m, d, g, r)
            end
            t.iscanonical = false
            @test ng_same(t, u)
        end
    end
end

end
