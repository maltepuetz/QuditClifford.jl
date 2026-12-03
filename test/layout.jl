using QuditClifford
using Test
using Random
include(joinpath(@__DIR__, "env_switch.jl"))

# The `ly_` helpers shared with the gate-kernel files live in
# test/layout_helpers.jl.
isdefined(Main, :ly_check_gate_stream) || include(joinpath(@__DIR__, "layout_helpers.jl"))
# `st_capacity_zero` and `st_padding_zero` live in test/storage_helpers.jl.
isdefined(Main, :st_padding_zero) || include(joinpath(@__DIR__, "storage_helpers.jl"))

# The raw X and Z blocks of a tableau, destabilizers included.
ly_blocks(tab::StabilizerTableau) = (tab.stab_x, tab.stab_z)
ly_blocks(tab::DestabilizerTableau) = (tab.stab_x, tab.stab_z, tab.destab_x, tab.destab_z)

# Allocations of one switch each way, measured after a warm-up round trip.
function ly_switch_allocs(tab)
    qudit_major!(tab)
    generator_major!(tab)
    a = @allocated qudit_major!(tab)
    b = @allocated generator_major!(tab)
    return a, b
end

# Allocations of `copy!` into `dst` from a source of the other layout, measured
# after a warm-up; the sources alternate so every measured call switches the
# layout of `dst`.
function ly_copy_allocs(dst, src_a, src_b)
    copy!(dst, src_a)
    copy!(dst, src_b)
    a = @allocated copy!(dst, src_a)
    b = @allocated copy!(dst, src_b)
    return a + b
end

@testset "layout keyword and query" begin
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 257), E in ly_eltypes(d)
        n = 4
        presets = (
            (; state = :mixed),
            (; state = :product, basis = :X),
            (; state = :product, basis = :Y),
            (; state = :product, basis = :Z),
            (; state = :ghz),
        )
        for kw in presets
            g = TT(d, n; kw..., eltype = E, layout = :generator)
            q = TT(d, n; kw..., eltype = E, layout = :qudit)
            @test tableau_layout(g) === :generator
            @test tableau_layout(TT(d, n; kw..., eltype = E)) === ly_QC._DEFAULT_LAYOUT[]
            @test tableau_layout(TT(d, n; kw..., eltype = E, layout = :generator)) === :generator
            @test tableau_layout(q) === :qudit
            @test q isa typeof(g)
            @test ly_matrices(q) == ly_matrices(g)
        end
        raw = stabilizer_matrix(TT(d, n; state = :ghz))
        g = TT(d, raw; eltype = E, layout = :generator)
        q = TT(d, raw; eltype = E, layout = :qudit)
        qt = TT(d, permutedims(raw); eltype = E, layout = :qudit)
        @test tableau_layout(g) === :generator
        @test tableau_layout(q) === :qudit
        @test tableau_layout(qt) === :qudit
        @test ly_matrices(q) == ly_matrices(g)
        @test ly_matrices(qt) == ly_matrices(g)
    end
    for TT in (StabilizerTableau, DestabilizerTableau)
        @test_throws ArgumentError TT(3, 4; layout = :rows)
        @test_throws ArgumentError TT(3, 4, :ghz; layout = :rows)
        @test_throws ArgumentError TT(3, stabilizer_matrix(TT(3, 2; state = :ghz)); layout = :rows)
    end
end

@testset "switch round trip" begin
    cases = vcat(
        [(UInt8, 3, n) for n in (1, 2, 5, 255, 256, 257, 512, 1023, 1024)],
        [(UInt16, 257, n) for n in (127, 128, 129)],
        [(Int, 3, n) for n in (31, 32, 33)],
    )
    rng = Xoshiro(20261120)
    for TT in (StabilizerTableau, DestabilizerTableau), (E, d, n) in cases
        tab = TT(d, n; eltype = E, layout = :generator)
        random_state!(rng, tab; m = n ÷ 2)
        P = map(b -> copy(parent(b)), ly_blocks(tab))
        X0 = map(copy, ly_blocks(tab))
        mats = ly_matrices(tab)
        phase, m, canon, cache = copy(tab.phase), tab.m, tab.iscanonical, copy(tab.xdotz_cache)

        @test qudit_major!(tab) === tab
        @test tableau_layout(tab) === :qudit
        @test tab.stab_x == permutedims(X0[1])
        @test all(map((b, b0) -> b == permutedims(b0), ly_blocks(tab), X0))
        @test ly_matrices(tab) == mats
        @test tab.phase == phase
        @test tab.m == m
        @test tab.iscanonical == canon
        @test tab.xdotz_cache == cache

        Q = map(b -> copy(parent(b)), ly_blocks(tab))
        @test qudit_major!(qudit_major!(tab)) === tab
        @test map(parent, ly_blocks(tab)) == Q

        @test generator_major!(tab) === tab
        @test tableau_layout(tab) === :generator
        @test all(map(==, map(parent, ly_blocks(tab)), P))
        @test generator_major!(tab) === tab
        @test all(map(==, map(parent, ly_blocks(tab)), P))
        @test ly_matrices(tab) == mats

        @test ly_switch_allocs(tab) == (0, 0)
        @test tableau_layout(tab) === :generator
    end
end

@testset "copy and copy! across layouts" begin
    rng = Xoshiro(7)
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3), n in (5, 300)
        src = TT(d, n; layout = :generator)
        random_state!(rng, src; m = n ÷ 2)
        q = qudit_major!(copy(src))
        @test tableau_layout(q) === :qudit
        c = copy(q)
        @test tableau_layout(c) === :qudit
        @test ly_matrices(c) == ly_matrices(src)
        @test all(map(==, ly_blocks(c), ly_blocks(q)))

        g = TT(d, n; layout = :generator)
        copy!(g, q)
        @test tableau_layout(g) === :qudit
        @test ly_matrices(g) == ly_matrices(src)
        @test g.m == src.m
        @test ly_copy_allocs(g, q, src) == 0
        @test tableau_layout(g) === :generator

        g2 = TT(d, n; layout = :qudit)
        copy!(g2, src)
        @test tableau_layout(g2) === :generator
        @test ly_matrices(g2) == ly_matrices(src)
        copy!(q, g2)
        @test tableau_layout(q) === :generator
        @test ly_matrices(q) == ly_matrices(src)
    end
end

@testset "reset! keeps layout" begin
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3), E in ly_eltypes(d)
        n = 6
        q = TT(d, n; state = :ghz, eltype = E, layout = :qudit)
        @test reset!(q; state = :product) === q
        @test tableau_layout(q) === :qudit
        @test ly_QC._storage_eltype(q) === E
        fresh = TT(d, n; state = :product, eltype = E)
        @test ly_matrices(q) == ly_matrices(fresh)
        @test q.m == fresh.m
        @test q.xdotz_cache == fresh.xdotz_cache
        reset!(q, :ghz)
        @test tableau_layout(q) === :qudit
        @test ly_matrices(q) == ly_matrices(TT(d, n; state = :ghz, eltype = E))
        reset!(q; state = :product, basis = [:X, :Y, :Z, :X, :Y, :Z])
        @test ly_matrices(q) ==
              ly_matrices(TT(d, n; state = :product, basis = [:X, :Y, :Z, :X, :Y, :Z], eltype = E))
        reset!(q)
        @test q.m == 0
        @test tableau_layout(q) === :qudit
    end
end

@testset "show names the layout" begin
    @test occursin("Storage:          qudit-major, UInt8",
                   sprint(show, StabilizerTableau(3, 2; layout = :qudit)))
    @test occursin("Storage:          generator-major, UInt8",
                   sprint(show, StabilizerTableau(3, 2; layout = :generator)))
    for TT in (StabilizerTableau, DestabilizerTableau), state in (:ghz, :mixed)
        g = TT(3, 4; state, eltype = Int, layout = :generator)
        q = TT(3, 4; state, eltype = Int, layout = :qudit)
        sg, sq = sprint(show, g), sprint(show, q)
        @test occursin("Storage:          qudit-major, $Int", sq)
        @test replace(sq, "qudit-major" => "generator-major") == sg
    end
end

@testset "in-place transpose leaves the padding alone" begin
    for E in (UInt8, UInt16, Int), n in (1, 3, 31, 32, 33, 65, 257)
        A = ly_QC._padded_block(E, n, 1024)
        P = parent(A)
        rng = Xoshiro(n)
        P .= rand(rng, E, size(P)...)
        P0 = copy(P)
        A0 = copy(A)
        ly_QC._transpose_block!(A)
        @test A == permutedims(A0)
        cols = parentindices(A)[2]
        @test P[n+1:end, :] == P0[n+1:end, :]
        @test P[:, setdiff(axes(P, 2), cols)] == P0[:, setdiff(axes(P, 2), cols)]
        ly_QC._transpose_block!(A)
        @test P == P0
    end
end

@testset "dense states of a qudit-major tableau" begin
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3)
        n = 4
        g = TT(d, n; layout = :generator)
        random_state!(Xoshiro(20261120 + d), g)
        q = qudit_major!(copy(g))
        @test state_vector(q) == state_vector(g)
        @test ket(q) == ket(g)
        @test density_matrix(q) == density_matrix(g)
        traceout!(g, 2)
        traceout!(q, 2)
        @test density_matrix(q) == density_matrix(g)
        @test tableau_layout(q) === :qudit
        @test ly_matrices(q) == ly_matrices(g)
    end
end

@testset "generator-major copy of a block" begin
    for E in (UInt8, UInt16, Int), n in (1, 3, 33, 40, 65, 129)
        g = ly_QC.XZBlock{ly_QC.GeneratorMajor}(ly_QC._stab_blocks(E, n)...)
        rng = Xoshiro(n)
        g.x .= rand(rng, E(0):E(2), n, n)
        g.z .= rand(rng, E(0):E(2), n, n)
        X0, Z0 = copy(g.x), copy(g.z)
        cg = ly_QC._generator_major_copy(g)
        @test cg isa ly_QC.XZBlock{ly_QC.GeneratorMajor, Matrix{E}}
        @test cg.x == X0 && cg.z == Z0
        @test cg.x !== g.x
        ly_QC._transpose_block!(g.x)
        ly_QC._transpose_block!(g.z)
        qb = ly_QC.XZBlock{ly_QC.QuditMajor}(g.x, g.z)
        cq = ly_QC._generator_major_copy(qb)
        @test cq isa ly_QC.XZBlock{ly_QC.GeneratorMajor, Matrix{E}}
        @test cq.x == X0 && cq.z == Z0
        @test all(ly_QC._xget(cq, i, j) == ly_QC._xget(qb, i, j) &&
                  ly_QC._zget(cq, i, j) == ly_QC._zget(qb, i, j) for i in 1:n, j in 1:n)
        cq.x[1, 1] = E(7)
        @test qb.x == permutedims(X0)
    end
end

@testset "workspace x·z dot and matrix loads in both layouts" begin
    for E in (UInt8, UInt16, Int), n in (1, 3, 33), d in (2, 3)
        g = ly_QC.XZBlock{ly_QC.GeneratorMajor}(ly_QC._stab_blocks(E, n)...)
        rng = Xoshiro(10n + d)
        g.x .= rand(rng, E(0):E(d - 1), n, n)
        g.z .= rand(rng, E(0):E(d - 1), n, n)
        ws = rand(rng, E(0):E(d - 1), 2n)
        gm = [ly_QC.dot_xz_ws_vs_col(ws, g, j, d) for j in 1:n]
        ly_QC._transpose_block!(g.x)
        ly_QC._transpose_block!(g.z)
        qb = ly_QC.XZBlock{ly_QC.QuditMajor}(g.x, g.z)
        @test [ly_QC.dot_xz_ws_vs_col(ws, qb, j, d) for j in 1:n] == gm
    end
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3), E in ly_eltypes(d)
        ref = TT(d, 5; state = :Z, eltype = E)
        random_state!(Xoshiro(d), ref)
        q = TT(d, 5; state = :Z, eltype = E, layout = :qudit)
        ly_QC._load_stabilizer_matrix!(q, stabilizer_matrix(ref))
        @test tableau_layout(q) === :qudit
        @test stabilizer_matrix(q) == stabilizer_matrix(ref)
        if TT === DestabilizerTableau
            ly_QC._load_destabilizer_matrix!(q, destabilizer_matrix(ref))
            @test destabilizer_matrix(q) == destabilizer_matrix(ref)
        end
    end
end

# Allocations of one call, the least of three measurements after a warm-up
# call. One function per operation: a shared varargs helper allocates on
# Julia 1.10.
function ly_stabilizer_matrix_allocs(t)
    stabilizer_matrix(t)
    return minimum(@allocated(stabilizer_matrix(t)) for _ in 1:3)
end
function ly_destabilizer_matrix_allocs(t)
    destabilizer_matrix(t)
    return minimum(@allocated(destabilizer_matrix(t)) for _ in 1:3)
end
function ly_equal_allocs(a, b)
    a == b
    return minimum(@allocated(a == b) for _ in 1:3)
end

@testset "generator reads agree across layouts at sizes off the tile" begin
    for E in (UInt8, UInt16, Int), TT in (StabilizerTableau, DestabilizerTableau),
        n in (1, 2, 5, 31, 33, 65, 257)
        g = TT(3, n; eltype = E, layout = :generator)
        random_state!(Xoshiro(20261121 + n), g)
        @test !g.iscanonical
        q = qudit_major!(copy(g))
        @test stabilizer_matrix(q) == stabilizer_matrix(g)
        @test stabilizer_matrix(q; layout = :qudit) == stabilizer_matrix(g; layout = :qudit)
        if TT === DestabilizerTableau
            @test destabilizer_matrix(q) == destabilizer_matrix(g)
            @test destabilizer_matrix(q; layout = :qudit) ==
                  destabilizer_matrix(g; layout = :qudit)
        end
        # The same state in another generator basis, so `==` and `hash` go
        # through a canonical copy of the non-canonical side.
        gc = copy(g)
        canonicalize!(gc)
        qc = copy(q)
        canonicalize!(qc)
        @test stabilizer_matrix(qc) == stabilizer_matrix(gc)
        for (a, b) in ((q, g), (g, q), (q, q), (q, gc), (gc, q), (q, qc), (qc, q))
            @test a == b
            @test hash(a) == hash(b)
        end
        other = copy(g)
        random_state!(Xoshiro(1 + n), other)
        if other != g
            qo = qudit_major!(copy(other))
            @test q != qo && qo != q && q != other && g != qo
        end
        if n <= 5
            @test ket(q) == ket(g)
            @test state_vector(q) == state_vector(g)
        end
        @test tableau_layout(q) === :qudit && !q.iscanonical
        # Both layouts allocate only the result. Julia counts a malloc'd
        # buffer by its usable size, so the two counts differ by what the
        # allocator hands out for the same request. Windows reports a few
        # bytes' difference from call to call. glibc serves a result of
        # 128 KiB or more (n = 257) from a free heap chunk of the exact size
        # when it has one and from `mmap`, rounded up to a page, when it has
        # not, and which of the two depends on the heap at that moment. The
        # tolerance is therefore 64 bytes for a small result and one 16 KiB
        # page for a large one, a quarter of the smallest extra n × n buffer
        # at n = 257.
        tol = sizeof(Int) * 2n * n < 2^17 ? 64 : 2^14
        @test abs(ly_stabilizer_matrix_allocs(q) - ly_stabilizer_matrix_allocs(g)) <= tol
        if TT === DestabilizerTableau
            @test abs(ly_destabilizer_matrix_allocs(q) - ly_destabilizer_matrix_allocs(g)) <= tol
        end
        qq = copy(q)
        @test ly_equal_allocs(q, qq) == 0
        @test ly_equal_allocs(qc, copy(qc)) == 0
    end
end

# The Barrett reduction of `x` evaluated in the lane type `T`, under a signed
# constant (product formed in its type) or an unsigned one (product formed in
# the next wider unsigned type).
ly_reduce(::Type{T}, x::Integer, d::Integer, M::Integer, s::Int) where {T<:Signed} =
    ly_QC._barrett_reduce(T(x), T(d), M, s)

const ly_LANES = (Int16, Int32, Int64)

# `T` holds the kernel's largest unreduced value `X = 2S·d·(d-1)`.
ly_holds(T, S, d) = big(2S) * d * (d - 1) <= typemax(T)

ly_has_constant(W, S, d) = ly_QC._clifford_barrett(W, S, d)[1] != 0
ly_has_unsigned(T, S, d) = ly_QC._clifford_barrett_unsigned(unsigned(T), S, d)[1] != 0

# The constant a lane reduces with: its own signed one, or (`wide`) the
# unsigned one of its width.
ly_lane_constant(T, wide, S, d) =
    wide ? ly_QC._clifford_barrett_unsigned(unsigned(T), S, d) : ly_QC._clifford_barrett(T, S, d)

# A lane is usable if it holds `X` and has its own signed or (below Int64) an
# unsigned constant.
ly_lane_ok(T, S, d) = T === Int64 ? ly_has_constant(Int64, S, d) :
    ly_holds(T, S, d) && (ly_has_constant(T, S, d) || ly_has_unsigned(T, S, d))

ly_lane_type(S, d) =
    (b = ly_QC._clifford_lane_bytes(S, d); b == 0 ? nothing : only(filter(T -> sizeof(T) == b, ly_LANES)))

# Every `x ∈ 0:2S·d·(d-1)` reduces to `mod(x, d)` in lane `T` under `(M, s)`.
function ly_reduces_exactly(::Type{T}, S, d, M, s) where {T}
    for x in 0:(2S * d * (d - 1))
        ly_reduce(T, x, d, M, s) == mod(x, d) || return false
    end
    return true
end

# The same in the lane chosen for `(S, d)`, with the constant `_clifford_lane`
# returns.
function ly_lane_reduces_exactly(S, d)
    T = ly_lane_type(S, d)
    _, M64, s, wide = ly_QC._clifford_lane(S, d)
    M, sc = ly_lane_constant(T, wide, S, d)
    (M64, s) == (Int64(M), sc) || return false
    return ly_reduces_exactly(T, S, d, M, s)
end

# `(M, s)` is an exact unsigned constant of type `U` for `(S, d)`: the checks
# of `_clifford_barrett_unsigned`, in `BigInt`.
function ly_unsigned_constant_valid(::Type{U}, S, d, M, s) where {U}
    M isa U || return false
    X = big(2S) * d * (d - 1)
    p2 = big(2)^s
    M == cld(p2, d) || return false
    1 <= s <= 16 * sizeof(U) - 2 || return false
    return (big(M) * d - p2) * X < p2 && X * M <= typemax(widen(U))
end

@testset "lane selection" begin
    ds = vcat(filter(ly_QC.Primes.isprime, 2:1031),
              [4093, 10357, 10369, 10391, 11579, 11587, 11597, 11777, 13399, 16381, 23189, 32749, 65521])
    nwide = 0
    for S in (2, 4, 6, 8, 10), d in ds
        b, M, s, wide = ly_QC._clifford_lane(S, d)
        @test b == ly_QC._clifford_lane_bytes(S, d)
        @test b in (0, 2, 4, 8)
        # Every prime up to 1031 has a lane.
        d <= 1031 && @test b != 0
        for T in ly_LANES
            if b == 0 || sizeof(T) < b
                @test !ly_lane_ok(T, S, d)
            elseif sizeof(T) == b
                @test ly_holds(T, S, d)
                # The lane's own signed constant when it has one, else the
                # unsigned one.
                @test wide == !ly_has_constant(T, S, d)
                Mc, sc = ly_lane_constant(T, wide, S, d)
                @test (M, s) == (Int64(Mc), sc)
                @test M != 0
                @test !(T === Int64 && wide)
                nwide += wide
            end
        end
    end
    @test nwide > 0
    # The lanes of the boundary d of the gate-kernel cases (test/layout_helpers.jl).
    @test [ly_QC._clifford_lane_bytes(2, d) for d in (89, 97, 23189)] == [2, 4, 8]
    @test [ly_QC._clifford_lane_bytes(4, d) for d in (61, 67)] == [2, 4]
    @test [ly_QC._clifford_lane_bytes(6, d) for d in (47, 53, 11777, 13399)] == [2, 4, 4, 8]
    # d = 11777 at S = 6 has no signed constant of any width.
    @test !ly_has_constant(Int32, 6, 11777) && !ly_has_constant(Int64, 6, 11777)
    # S = 8 and 10 are the supports of four- and five-qudit stored operators.
    @test [ly_QC._clifford_lane_bytes(8, d) for d in (43, 47, 11579, 11597)] == [2, 4, 4, 8]
    @test [ly_QC._clifford_lane_bytes(10, d) for d in (37, 41, 10357, 10369)] == [2, 4, 4, 8]
    # No lane: beyond Int32 and without an Int64 signed constant.
    @test ly_QC._clifford_lane_bytes(8, 11587) == 0
    @test ly_QC._clifford_lane_bytes(10, 10391) == 0
    for S in (2, 6, 8, 10), d in filter(ly_QC.Primes.isprime, 2:251)
        @test ly_lane_reduces_exactly(S, d)
    end
end

@testset "unsigned Barrett constant" begin
    # Exhaustive over `0:X`, in the 16-bit lane (d <= 47) and the 32-bit lane.
    for (S, d) in vcat(vec(collect(Iterators.product((2, 4, 6), (3, 5, 47, 127, 251, 257, 4099)))),
                       vec(collect(Iterators.product((8, 10), (3, 5, 37, 41, 43, 127)))))
        T = ly_holds(Int16, S, d) ? Int16 : Int32
        M, s = ly_QC._clifford_barrett_unsigned(unsigned(T), S, d)
        @test ly_unsigned_constant_valid(unsigned(T), S, d, M, s)
        @test ly_reduces_exactly(T, S, d, M, s)
    end
    # The largest value of each lane, and the largest d with an Int32 lane.
    for (T, S, d) in ((Int16, 2, 89), (Int16, 4, 61), (Int16, 6, 47),
                      (Int16, 8, 43), (Int16, 10, 37),
                      (Int32, 2, 23167), (Int32, 4, 16381), (Int32, 6, 13367),
                      (Int32, 8, 11579), (Int32, 10, 10357))
        @test ly_holds(T, S, d)
        M, s = ly_QC._clifford_barrett_unsigned(unsigned(T), S, d)
        @test ly_unsigned_constant_valid(unsigned(T), S, d, M, s)
        X = 2S * d * (d - 1)
        @test all(x -> ly_reduce(T, x, d, M, s) == mod(x, d), (X - 3d):X)
    end
    # Every odd prime whose `X` a lane holds has a constant in it; a `d` whose
    # `X` it does not hold has none.
    nconst = 0
    for S in (2, 4, 6, 8, 10), d in filter(ly_QC.Primes.isprime, 3:23203), T in (Int16, Int32)
        M, s = ly_QC._clifford_barrett_unsigned(unsigned(T), S, d)
        if ly_holds(T, S, d)
            nconst += 1
            ly_unsigned_constant_valid(unsigned(T), S, d, M, s) ||
                @test (T, S, d, M, s) === nothing
        else
            (M, s) == (0, 0) || @test (T, S, d, M, s) === nothing
        end
    end
    @test nconst > 6000
    # Any other modulus is rejected or exact, powers of two included.
    for S in (1, 2, 6, 40), d in 2:300, T in (Int16, Int32)
        M, s = ly_QC._clifford_barrett_unsigned(unsigned(T), S, d)
        if M == 0
            @test s == 0
            @test !ly_holds(T, S, d) || ispow2(d)
        else
            @test ly_unsigned_constant_valid(unsigned(T), S, d, M, s)
        end
    end
    @test ly_QC._clifford_barrett_unsigned(UInt16, 0, 3) == (0, 0)
    @test ly_QC._clifford_barrett_unsigned(UInt32, 2, 1) == (0, 0)
end

@testset "coeff_workspace" begin
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 257), E in ly_eltypes(d),
        layout in (:generator, :qudit)
        n = 7
        tab = TT(d, n; state = :ghz, eltype = E, layout)
        @test size(tab.coeff_workspace) == (n, 3)
        @test eltype(tab.coeff_workspace) === E
        tab.coeff_workspace .= E(1)
        c = copy(tab)
        @test size(c.coeff_workspace) == (n, 3) && all(iszero, c.coeff_workspace)
        @test c.coeff_workspace !== tab.coeff_workspace
    end
end

# One gate through the qudit-major kernel in lane `T` under the constant
# `(M, s)`, bypassing the lane selection.
function ly_apply_in_lane!(q, gate, ::Type{T}, M, s) where {T}
    prep = gate isa CliffordOperator ?
        ly_QC._prepare_tuple(gate, q.storephase, Val(length(gate.targets))) :
        ly_QC._prepare(gate, q.d, q.inversemod, q.storephase)
    ly_QC._qm_apply!(q, prep, ly_QC.QuditMajor(), T, M, s)
    q.iscanonical = false
    return q
end

# A stream of `K`-qudit gates applied generator-major by `apply!` and
# qudit-major in lane `T` with the signed constant on one copy and the
# unsigned one on another.
function ly_check_both_forms(TT, d, K, ::Type{T}, n, storephase, seed) where {T}
    S = 2K
    Ms, ss = ly_QC._clifford_barrett(T, S, d)
    Mu, su = ly_QC._clifford_barrett_unsigned(unsigned(T), S, d)
    (Ms != 0 && Mu != 0) || return false
    rng = Xoshiro(seed)
    g = TT(d, n; storephase, layout = :generator)
    random_state!(rng, g; m = max(1, n - 2))
    qs = qudit_major!(copy(g))
    qu = qudit_major!(copy(g))
    for i in 1:60
        tg = randperm(rng, n)[1:K]
        gate = K == 1 && isodd(i) ? Fourier(tg[1]) :
               K == 2 && isodd(i) ? SUM(tg[1], tg[2], rand(rng, 1:d - 1)) :
               random_clifford(rng, d, tg)
        apply!(g, gate)
        ly_apply_in_lane!(qs, gate, T, Ms, ss)
        ly_apply_in_lane!(qu, gate, T, Mu, su)
        (ly_same_state(g, qs) && ly_same_state(g, qu)) ||
            (@error "reduction forms differ" TT d K T storephase i gate; return false)
    end
    return true
end

@testset "both reduction forms of a lane" begin
    # (d, K, lane) with a signed constant of the lane's own type, so the
    # selection never runs the unsigned one there.
    cases = ((3, 1, Int16), (3, 2, Int16), (3, 3, Int16), (3, 4, Int16), (3, 5, Int16),
             (5, 1, Int16), (101, 1, Int32), (71, 2, Int32), (61, 3, Int32),
             (61, 4, Int32), (43, 5, Int32))
    seed = 100
    for TT in (StabilizerTableau, DestabilizerTableau), storephase in (true, false),
        (d, K, T) in cases, n in (5, 70)
        seed += 1
        @test ly_lane_type(2K, d) === T && !ly_QC._clifford_lane(2K, d)[4]
        @test ly_check_both_forms(TT, d, K, T, n, storephase, seed)
    end
end

# Measured operator `i` of a seeded stream on `n ≥ 4` qudits at dimension `d`:
# every built-in Pauli type, and a dense `GeneralPauli` every fifth call.
function ly_measure_op(rng, d, n, i)
    tg = randperm(rng, n)
    e() = rand(rng, -d:2d)
    ph = rand(rng, 0:3)
    kind = mod1(i, 5)
    if kind == 1
        r = rand(rng)
        r < 0.4 && return SinglePauli(tg[1], 0, 1)
        r < 0.6 && return SinglePauli(tg[1], 1, 0)
        return SinglePauli(tg[1], e(), e(), ph)
    end
    kind == 2 && return DoublePauli(tg[1], e(), e(), tg[2], e(), e(), ph)
    kind == 3 && return TriplePauli(tg[1], e(), e(), tg[2], e(), e(), tg[3], e(), e(), ph)
    kind == 4 && return NPauli(Tuple(tg[1:4]), ntuple(_ -> e(), 4), ntuple(_ -> e(), 4), ph)
    return GeneralPauli(rand(rng, 0:d-1, 2n), ph)
end

@testset "same rng stream in both layouts" begin
    n = 40
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 31), storephase in (true, false)
        g = TT(d, n; state = :mixed, storephase, layout = :generator)
        q = TT(d, n; state = :mixed, storephase, layout = :qudit)
        rng_g = Xoshiro(7)
        rng_q = Xoshiro(7)
        src = Xoshiro(1000d + n)
        ok = true
        for i in 1:300
            op = ly_measure_op(src, d, n, i)
            tg = measure!(rng_g, g, op; phase_policy = 1)
            tq = measure!(rng_q, q, op; phase_policy = 1)
            ok &= tg == tq && ly_matrices(g) == ly_matrices(q) && ly_same_state(g, q) &&
                  g.iscanonical == q.iscanonical
            ok || (@error "layouts differ" TT d storephase i op tg tq; break)
            if rand(src) < 0.5
                gate = ly_stream_gate(src, d, n, i)
                apply!(g, gate)
                apply!(q, gate)
            end
        end
        @test ok
        @test tableau_layout(q) === :qudit
        @test rand(rng_g) == rand(rng_q)
    end
end

# Fixtures for the qudit-major canonicalization and dephasing kernels, all
# generator-major: a brickwork circuit with Z measurements at rate `p`, the
# same with a third of the qudits traced out (mixed), a random pure state and
# a GHZ state.
function ly_fixture(TT, d, n, E, storephase, kind, seed)
    rng = Xoshiro(seed)
    tab = TT(d, n; state = kind === :ghz ? :ghz : :Z, eltype = E, storephase,
             layout = :generator)
    kind === :ghz && return tab
    if kind === :random
        random_state!(rng, tab)
        return tab
    end
    for l in 1:8
        for q in (isodd(l) ? 1 : 2):2:(n - 1)
            apply!(tab, random_clifford(rng, d, [q, q + 1]))
        end
        for q in 1:n
            rand(rng) < 0.15 && measure!(rng, tab, SinglePauli(q, 0, 1))
        end
    end
    kind === :mixed && traceout!(tab, randperm(rng, n)[1:(n ÷ 3)])
    return tab
end

ly_same_full(g, q) = ly_same_state(g, q) && g.iscanonical == q.iscanonical &&
    g.pivcol_of_row == q.pivcol_of_row && ly_matrices(g) == ly_matrices(q)

@testset "qudit-major canonicalize!" begin
    L = ly_QC.QuditMajor()
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 31), E in ly_eltypes(d),
        storephase in (true, false), kind in (:monitored, :mixed, :random, :ghz), n in (5, 48)
        g = ly_fixture(TT, d, n, E, storephase, kind, 7d + n)
        q = qudit_major!(copy(g))
        # Divisor 1 updates row by row whenever a generator has a nonzero β;
        # `typemax(Int)` takes the column updates whenever one has.
        s = copy(q)
        w = copy(q)
        canonicalize!(g)
        canonicalize!(q)
        ly_QC._canonicalize_qm!(s, L, 1)
        ly_QC._canonicalize_qm!(w, L, typemax(Int))
        ok = ly_same_full(g, q) && ly_same_full(g, s) && ly_same_full(g, w)
        # A canonical tableau stays as it is.
        canonicalize!(g)
        canonicalize!(q)
        ok &= ly_same_full(g, q)
        ok || @error "layouts differ" TT d E storephase kind n
        @test ok
    end
end

@testset "qudit-major canonicalize! dual accumulators" begin
    # The dual sums run in UInt16 at d = 31, UInt32 at d = 251 and UInt64 at
    # d = 65521 (64-bit hosts only: 65520^2 overflows a 32-bit `Int`). Row by
    # row, the path for a `d` at which even UInt64 overflows, and the wider
    # accumulators are also forced at d = 3, on every host.
    L = ly_QC.QuditMajor()
    cases = Any[(31, UInt8), (251, UInt8)]
    Sys.WORD_SIZE == 64 && push!(cases, (65521, UInt16))
    for (d, E) in cases, storephase in (true, false)
        g = ly_fixture(DestabilizerTableau, d, 24, E, storephase, :random, d % 1000)
        q = qudit_major!(copy(g))
        w = copy(q)
        canonicalize!(g)
        canonicalize!(q)
        ly_QC._canonicalize_qm!(w, L, typemax(Int))
        @test ly_same_full(g, q) && ly_same_full(g, w)
    end
    for dual in (ly_QC._QMDualRows(), ly_QC._QMDualAcc{UInt64}()), div in (1, typemax(Int)),
        kind in (:monitored, :random)
        g = ly_fixture(DestabilizerTableau, 3, 40, UInt8, true, kind, 5)
        q = qudit_major!(copy(g))
        canonicalize!(g)
        ly_QC._canonicalize_qm!(ly_QC._stab(q, L), q.phase, ly_QC._destab(q, L), dual, q, div)
        @test ly_same_full(g, q)
    end
end

@testset "qudit-major canonicalize! at m = 0 and n = 1" begin
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 31), storephase in (true, false)
        cases = Any[TT(d, 7; state = :mixed, storephase, layout = :generator)]
        for state in (:mixed, :Z, :ghz)
            push!(cases, TT(d, 1; state, storephase, layout = :generator))
        end
        g1 = TT(d, 1; state = :Z, storephase, layout = :generator)
        apply!(g1, random_clifford(Xoshiro(d), d, [1]))
        push!(cases, g1)
        for g in cases
            q = qudit_major!(copy(g))
            canonicalize!(g)
            canonicalize!(q)
            @test ly_same_full(g, q)
        end
    end
end

@testset "qudit-major paired-dual update, forced sparse and dense" begin
    # `_qm_orthogonalize_duals!` with divisor 1 updates only the rows of the
    # paired duals whenever one is nonzero; `typemax(Int)` always updates whole
    # columns. Both must equal the generic update on a generator-major copy.
    G, Q = ly_QC.GeneratorMajor(), ly_QC.QuditMajor()
    for d in (2, 3, 31), E in ly_eltypes(d), kind in (:monitored, :random)
        n = 64
        g = ly_fixture(DestabilizerTableau, d, n, E, true, kind, 17d)
        ok = true
        for col in (1, g.m ÷ 2, g.m)
            g2 = copy(g)
            a = qudit_major!(copy(g))
            b = copy(a)
            supp = g2.support_workspace
            nsupp = ly_QC._column_support!(supp, ly_QC._stab(g2, G), col)
            sites = g2.zacc_workspace
            nsites = ly_QC._column_support!(sites, ly_QC._destab(g2, G), col)
            ly_QC._orthogonalize_duals!(g2, G, col, g2.m, supp, nsupp, sites, nsites,
                                        ly_QC._pivot_support_is_sparse(nsites, n))
            for (t, dv) in ((a, 1), (b, typemax(Int)))
                ns = ly_QC._column_support!(t.support_workspace, ly_QC._stab(t, Q), col)
                nd = ly_QC._column_support!(t.zacc_workspace, ly_QC._destab(t, Q), col)
                ly_QC._qm_orthogonalize_duals!(t, Q, col, t.m, t.support_workspace, ns,
                                               t.zacc_workspace, nd, dv)
                ok &= ly_matrices(t) == ly_matrices(g2)
            end
        end
        ok || @error "paired-dual update differs" d E kind
        @test ok
    end
end

@testset "traceout! and reset! with sites in a workspace" begin
    # The qudit-major `dephase!` writes c_workspace and zacc_workspace; sites
    # stored there are copied first, so both layouts agree.
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3), ws in (:zacc, :c)
        n = 24
        g = ly_fixture(TT, d, n, ly_QC._default_eltype(d), true, :monitored, 19d)
        q = qudit_major!(copy(g))
        for (t, f!) in ((g, traceout!), (q, traceout!))
            w = ws === :zacc ? t.zacc_workspace : t.c_workspace
            w[1:3] .= (2, 9, 17)
            f!(t, view(w, 1:3))
        end
        @test ly_same_full(g, q)
        for t in (g, q)
            w = ws === :zacc ? t.zacc_workspace : t.c_workspace
            w[1:2] .= (4, 11)
            reset!(t, view(w, 1:2); basis = :X)
        end
        @test ly_same_full(g, q)
    end
end

@testset "qudit-major canonicalize! inside expect! and measure!" begin
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 31), storephase in (true, false)
        n = 40
        g = ly_fixture(TT, d, n, ly_QC._default_eltype(d), storephase, :mixed, 3d)
        q = qudit_major!(copy(g))
        rng = Xoshiro(d)
        ok = true
        for i in 1:60
            op = ly_measure_op(rng, d, n, i)
            if isodd(i)
                ok &= expect_int!(g, op) == expect_int!(q, op)
            else
                ok &= measure!(Xoshiro(i), g, op; phase_policy = 1) ==
                      measure!(Xoshiro(i), q, op; phase_policy = 1)
            end
            ok &= ly_same_full(g, q)
            ok || (@error "layouts differ" TT d storephase i op; break)
        end
        @test ok
    end
end

@testset "qudit-major dephase!, traceout! and reset!" begin
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 31), E in ly_eltypes(d),
        storephase in (true, false), kind in (:monitored, :random)
        n = 48
        g = ly_fixture(TT, d, n, E, storephase, kind, 11d)
        q = qudit_major!(copy(g))
        rng = Xoshiro(5d)
        ok = true
        for i in 1:30
            r = rand(rng, 1:4)
            if r == 1
                op = ly_measure_op(rng, d, n, i)
                dephase!(g, op)
                dephase!(q, op)
            elseif r == 2
                v = rand(rng, 0:(d - 1), 2n)
                dephase!(g, v)
                dephase!(q, v)
            elseif r == 3
                s = randperm(rng, n)[1:rand(rng, 1:4)]
                traceout!(g, s)
                traceout!(q, s)
            else
                s = randperm(rng, n)[1:rand(rng, 1:4)]
                basis = rand(rng, (:X, :Y, :Z))
                reset!(g, s; basis)
                reset!(q, s; basis)
            end
            ok &= ly_same_full(g, q)
            ok || (@error "layouts differ" TT d E storephase kind i r; break)
        end
        @test ok
    end
end

# Allocations of one call on a copy of `tab`, measured after a warm-up call on
# another copy. One function per operation: a shared varargs helper allocates
# on Julia 1.10.
ly_canonicalize_allocs(t) = @allocated canonicalize!(t)
ly_dephase_allocs(t, op) = @allocated dephase!(t, op)
ly_traceout_allocs(t, sites) = @allocated traceout!(t, sites)
function ly_allocs(f, tab, args...)
    f(copy(tab), args...)
    return f(copy(tab), args...)
end

@testset "canonicalize!, dephase! and traceout! allocate nothing" begin
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 31), E in ly_eltypes(d),
        layout in (:generator, :qudit)
        n = 48
        g = ly_fixture(TT, d, n, E, true, :mixed, 13d)
        layout === :qudit && qudit_major!(g)
        @test ly_allocs(ly_canonicalize_allocs, g) == 0
        @test ly_allocs(ly_dephase_allocs, g, SinglePauli(5, 1, 0)) == 0
        @test ly_allocs(ly_traceout_allocs, g, [3, 9]) == 0
    end
end

# Two tableaux of one layout with the same generators, phases, caches and flags.
ly_same_tab(a, b) = a.m == b.m && a.phase == b.phase && a.xdotz_cache == b.xdotz_cache &&
    a.iscanonical == b.iscanonical && ly_matrices(a) == ly_matrices(b)

# Every stored support bound covers its generator's actual endpoints.
ly_bounds_ok(t) = all(t.support_lo[i] <= lo && hi <= t.support_hi[i]
                      for (i, (lo, hi)) in enumerate(stabilizer_endpoints(t)) if lo <= hi)

# The same stored support bounds, in every slot including the inactive ones.
ly_same_bounds(a, b) = a.support_lo == b.support_lo && a.support_hi == b.support_hi &&
    a.only_bounded_col == b.only_bounded_col

ly_dephase_qm_allocs(t, op, div) = @allocated ly_QC._dephase_qm!(t, ly_QC.QuditMajor(), op, div)

@testset "qudit-major dephase! sparse and dense updates against the generic function" begin
    # Divisor 1 takes the sparse update whenever a generator other than the
    # pivot anticommutes, `typemax(Int)` the dense one. The dense update visits
    # only the rows from the first to the last receiver. Each step dephases the
    # qudit-major tableau through both, and through `_dephase_generic!` on a
    # qudit-major and a generator-major copy. Sequences of X and Z on one site
    # (a partial trace) drive `m` down to the point where the last generator is
    # often the pivot or one of the receivers.
    L, G = ly_QC.QuditMajor(), ly_QC.GeneratorMajor()
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 31), E in ly_eltypes(d),
        storephase in (true, false), kind in (:monitored, :random)
        n = 40
        g = ly_fixture(TT, d, n, E, storephase, kind, 17d + n)
        q = qudit_major!(copy(g))
        a, b, r = copy(q), copy(q), copy(q)
        rng = Xoshiro(3d)
        ok = true
        for i in 1:60
            ops = if isodd(i)
                (ly_measure_op(rng, d, n, i),)
            else
                s = rand(rng, 1:n)
                (SinglePauli(s, 1, 0), SinglePauli(s, 0, 1))
            end
            for op in ops
                ly_QC._dephase_qm!(a, L, op, 1)
                ly_QC._dephase_qm!(b, L, op, typemax(Int))
                ly_QC._dephase_generic!(r, L, op)
                ly_QC._dephase_generic!(g, G, op)
            end
            ok &= ly_same_tab(a, r) && ly_same_tab(b, r) && ly_same_full(g, a) &&
                  ly_same_bounds(a, r) && ly_same_bounds(b, r) && ly_same_bounds(g, a) &&
                  ly_bounds_ok(a) && ly_bounds_ok(b) && st_capacity_zero(a) && st_capacity_zero(b)
            ok || (@error "qudit-major dephase! differs" TT d E storephase kind i; break)
        end
        @test ok
        # Both paths allocate nothing, on a state where the first X dephasing
        # has a pivot and receivers.
        t = qudit_major!(ly_fixture(TT, d, n, E, storephase, :random, 5d))
        @test ly_allocs(ly_dephase_qm_allocs, t, SinglePauli(3, 1, 0), 1) == 0
        @test ly_allocs(ly_dephase_qm_allocs, t, SinglePauli(3, 1, 0), typemax(Int)) == 0
    end
end

@testset "packed qudit-major dephase! and traceout! in both drop store modes" begin
    # At n = 340 a packed block takes more than 8 KiB, so the drop's store
    # mode depends on the pivot and the receivers (`_sparse_drop`, tested
    # directly below); the n = 40 cases above reach the sparse mode only
    # with `Int` storage. Compared against generator-major `UInt8` storage
    # after every call.
    n = 340
    for TT in (StabilizerTableau, DestabilizerTableau), storephase in (true, false),
        kind in (:monitored, :random)
        g = ly_fixture(TT, 2, n, UInt8, storephase, kind, 29)
        q = qudit_major!(ly_fixture(TT, 2, n, Bits, storephase, kind, 29))
        @test ly_QC._drop_block_bytes(q) > ly_QC._DENSE_DROP_BLOCK_BYTES >=
              ly_QC._drop_block_bytes(ly_fixture(TT, 2, 40, Bits, storephase, :ghz, 1))
        ok = ly_same_full(g, q)
        rng = Xoshiro(31)
        for i in 1:40
            if isodd(i)
                op = ly_measure_op(rng, 2, n, i)
                dephase!(g, op)
                dephase!(q, op)
            else
                s = randperm(rng, n)[1:4]
                traceout!(g, s)
                traceout!(q, s)
            end
            ok &= ly_same_full(g, q) && ly_same_bounds(g, q) && ly_bounds_ok(q) && st_padding_zero(q)
            ok || (@error "packed qudit-major dephase! differs" TT storephase kind i; break)
        end
        @test ok
    end
end

@testset "drop store mode and packed receiver count" begin
    # Every entry is written on blocks of at most 8 KiB, and on larger ones
    # when the pivot covers more than half of the sites while more than
    # m ÷ 32 generators anticommuted; otherwise only the changes.
    small = StabilizerTableau(3, 90; eltype = UInt8, layout = :qudit)   # 8100 bytes
    big = StabilizerTableau(3, 91; eltype = UInt8, layout = :qudit)     # 8281 bytes
    bits = DestabilizerTableau(2, 340; layout = :qudit)
    @test ly_QC._drop_block_bytes(small) <= ly_QC._DENSE_DROP_BLOCK_BYTES < ly_QC._drop_block_bytes(big)
    @test !ly_QC._sparse_drop(small, 0, 0)
    for t in (big, bits)
        n, kmax = t.n, t.m ÷ ly_QC._QM_SPARSE_UPDATE_DIV
        @test ly_QC._sparse_drop(t, n ÷ 2, t.m)
        @test ly_QC._sparse_drop(t, n, kmax)
        @test !ly_QC._sparse_drop(t, n ÷ 2 + 1, kmax + 1)
    end
    # The receivers counted over the mask words of `m` generators: bits in
    # the first and second word, none past them.
    ws = zeros(UInt64, 3, 2)
    ws[1, 1] = UInt64(0b1011)
    ws[2, 1] = UInt64(1) << 63
    @test ly_QC._qm_bit_mask_count(ws, 128) == 4
    @test ly_QC._qm_bit_mask_count(ws, 64) == 3
    @test ly_QC._qm_bit_mask_count(ws, 0) == 0
end

@testset "_move_clear_gen! on the support sites" begin
    # Generators `j` and `k` vanish outside `lo:hi`; moving `k` into `j` and
    # clearing `k` on those sites only, in either store mode, equals the
    # whole-generator move and clear. Packed pairs share a word (1, 2), sit in neighbouring words (64,
    # 65) or far apart; the site ranges cross word boundaries, are empty or
    # cover every site.
    for TT in (StabilizerTableau, DestabilizerTableau), layout in (:generator, :qudit),
        E in (UInt8, UInt16, Int, Bits), n in (5, 70, 130)
        d = E === Bits ? 2 : 3
        t0 = TT(d, n; eltype = E, layout)
        random_state!(Xoshiro(n), t0)
        L = ly_QC._layout_marker(t0)
        for (j, k) in ((1, 2), (2, 1), (64, 65), (65, 64), (3, n), (n, 3), (4, 4)),
            (lo, hi) in ((1, n), (2, n - 1), (63, 66), (n, n), (3, 2)), sparse in (true, false)
            (j <= n && k <= n && hi <= n) || continue
            got, want = copy(t0), copy(t0)
            for t in (got, want), s in 1:n, c in (j, k)
                lo <= s <= hi && continue
                ly_QC._xset!(ly_QC._stab(t, L), 0, s, c)
                ly_QC._zset!(ly_QC._stab(t, L), 0, s, c)
            end
            ly_QC._move_clear_gen!(ly_QC._stab(got, L), j, k, lo, hi, sparse)
            sw = ly_QC._stab(want, L)
            j == k || ly_QC._move_gen!(sw, j, k)
            ly_QC._zero_gen!(sw, k)
            @test stabilizer_matrix(got) == stabilizer_matrix(want)
            @test st_padding_zero(got)
        end
    end
end
