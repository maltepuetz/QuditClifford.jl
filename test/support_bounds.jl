using QuditClifford, Test, Random
include("env_switch.jl")

const SB = QuditClifford
bounds(tab) = collect(zip(tab.support_lo, tab.support_hi))

function check_support_bounds(tab)
    S = stabilizer_matrix(tab)
    for j in 1:tab.n
        lo, hi = tab.support_lo[j], tab.support_hi[j]
        if j <= tab.m
            if tab.support_gate_state == SB._BoundsFull ||
               (tab.only_bounded_col != 0 && j != tab.only_bounded_col)
                @test (lo, hi) == (1, tab.n)
            end
            @test all(q -> lo <= q <= hi || S[q, j] == S[tab.n+q, j] == 0, 1:tab.n)
        else
            @test (lo, hi) == (tab.n+1, 0)
        end
    end
end

@testset "Support bounds across tableau mutations" begin
    for T in (StabilizerTableau, DestabilizerTableau), layout in (:qudit, :generator),
        (d, E) in ((2, Bits), (2, UInt8), (3, Int), (5, UInt8)), phases in (true, false)
        n = 8
        tab = T(d, n; state=:ghz, eltype=E, layout, storephase=phases)
        @test bounds(tab) == stabilizer_endpoints(tab)
        raw = stabilizer_matrix(tab)[:, 1:3]
        raw[6, 2] += d # zero after reduction
        tab = T(d, raw; eltype=E, layout, storephase=phases)
        @test bounds(tab)[1:3] == stabilizer_endpoints(tab)
        check_support_bounds(tab)
        ref = copy(tab)
        @test ref.support_lo !== tab.support_lo && ref.support_hi !== tab.support_hi
        oldlo, oldhi = ref.support_lo, ref.support_hi
        copy!(ref, tab)
        @test ref.support_lo === oldlo && ref.support_hi === oldhi
        rng = Xoshiro(83)
        rref = copy(rng)
        gate = SUM(1, n)
        for k in 1:60
            SB._full_support!(ref)
            @test ref == tab && hash(ref) == hash(tab)
            q = mod1(3k, n)
            op = isodd(k) ? SinglePauli(q, 1, 0) : DoublePauli(q, 0, d-1, mod1(q+1, n), 0, 1)
            function step!(t, r)
                i = k % 15
                i == 0 && return random_state!(r, t; m=k % (n+1))
                i == 1 && return apply!(t, gate)
                i == 2 && return canonicalize_clip!(t)
                i == 3 && return dephase!(t, op)
                i == 4 && return traceout!(t, q)
                i == 5 && return reset!(t, q; basis=:X)
                i == 6 && return canonicalize!(t)
                i == 7 && return qudit_major!(t)
                i == 9 && return generator_major!(t)
                i == 10 && return reset!(t; state=:mixed)
                return measure!(r, t, op)
            end
            a, b = step!(tab, rng), step!(ref, rref)
            a isa Integer && @test a == b
            @test stabilizer_matrix(tab) == stabilizer_matrix(ref)
            if T === DestabilizerTableau
                @test destabilizer_matrix(tab) == destabilizer_matrix(ref)
                @test tab.xdotz_cache == ref.xdotz_cache
            end
            @test rand(copy(rng), UInt64) == rand(copy(rref), UInt64)
            check_support_bounds(tab)
        end
    end
end

@testset "Bounded pivot gather and observed support inheritance" begin
    # Both generators anticommute with X65. The first is replaced, and its
    # measured support 64:65 extends the second's interval to 64:129.
    n = 129
    raw = zeros(Int, 2n, 2)
    raw[n+64, 1] = raw[n+65, 1] = raw[n+65, 2] = raw[2n, 2] = 1
    for layout in (:generator, :qudit), E in (UInt8, Bits), loose in (false, true)
        tab = StabilizerTableau(2, raw; layout, eltype=E, storephase=false)
        if loose
            tab.support_lo[1], tab.support_hi[1] = 1, n
        end
        fill!(tab.pivot_workspace, 0x7f)
        fill!(tab.word_workspace, typemax(UInt64))
        measure!(tab, SinglePauli(65, 1, 0); outcome=1)
        @test bounds(tab)[1:2] == [(65, 65), (64, 129)]
        check_support_bounds(tab)
        if !loose && E === Bits
            planes = layout === :qudit ? (3:4) : (1:2)
            @test all(==(typemax(UInt64)), tab.word_workspace[3, planes])
        elseif !loose
            @test tab.pivot_workspace[1] == tab.pivot_workspace[2n] == 0x7f
        end
    end
end

@testset "Clipping and gate extensions" begin
    for layout in (:generator, :qudit), E in (Bits, UInt8)
        tab = StabilizerTableau(2, [0 0; 0 0; 0 0; 1 1; 0 0; 1 0]; layout, eltype=E)
        canonicalize_clip!(tab)
        @test bounds(tab)[1:2] == stabilizer_endpoints(tab)
        @test bounds(tab)[2] == (3, 3)
        measure!(tab, SinglePauli(3, 1, 0); outcome=1)
        check_support_bounds(tab)
        tab = StabilizerTableau(2, 129; state=:X, layout, eltype=E)
        tab.support_lo[2], tab.support_hi[2] = 1, 64
        apply!(tab, SUM(64, 129))
        @test bounds(tab)[2] == (1, 64) # a hole at 64
        @test bounds(tab)[64] == (64, 129)
        check_support_bounds(tab)
    end
end

@testset "Gate bursts and resumption of tracking" begin
    for layout in (:qudit, :generator), E in (Bits, UInt8)
        tab = StabilizerTableau(2, 65; state=:X, layout, eltype=E)
        apply!(tab, SUM(1, 2))
        ref = copy(tab)
        for t in (tab, ref)
            apply!(t, SUM(3, 4))
            @test all(==((1, 65)), bounds(t))
            measure!(t, SinglePauli(65, 0, 1); outcome=0)
            @test bounds(t)[65] == (65, 65)
            apply!(t, SWAP(3, 65))
            @test bounds(t)[65] == (3, 65)
            @test t.only_bounded_col == 65
            apply!(t, SUM(4, 5))
            @test bounds(t)[65] == (3, 65)
            # Dropping column 1 moves the tracked last slot into its place.
            dephase!(t, SinglePauli(1, 0, 1))
            @test t.only_bounded_col == 1
            check_support_bounds(t)
        end
    end
end
