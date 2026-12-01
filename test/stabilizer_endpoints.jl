using Test
using Random
using QuditClifford

@testset "Stored generator endpoints" begin
    raw = [0 0; 0 0; 1 0; 1 1]
    for T in (StabilizerTableau, DestabilizerTableau), layout in (:qudit, :generator),
        E in (UInt8, Bits)
        tab = T(2, raw; layout, eltype=E)
        ends = stabilizer_endpoints(tab)
        @test ends == [(1, 2), (2, 2)]
        ends[1] = (2, 2)
        @test stabilizer_endpoints(tab) == [(1, 2), (2, 2)]
        @test stabilizer_endpoints(T(2, reverse(raw; dims=2); layout, eltype=E)) == [(2, 2), (1, 2)]
        @test stabilizer_endpoints(T(2, 3; layout, eltype=E))::Vector{Tuple{Int,Int}} == []
    end
end

@testset "Clip stored basis" begin
    tab = StabilizerTableau(2, [0 0; 0 0; 1 0; 1 1])
    @test canonicalize_clip!(tab) === tab
    @test stabilizer_endpoints(tab) == [(1, 1), (2, 2)]
end

@testset "Clipping over a prime field" begin
    # At d=5 the leading Z² requires subtracting two copies of the donor.
    raw = [0 0; 0 0; 0 0; 1 2; 1 0; 0 1; 2 3]
    for T in (StabilizerTableau, DestabilizerTableau), layout in (:qudit, :generator)
        tab = T(5, raw; layout)
        canonicalize_clip!(tab)
        @test stabilizer_endpoints(tab) == [(1, 2), (2, 3)]
        @test stabilizer_matrix(tab)[:, 2] == [0, 0, 0, 0, 3, 1, 4]
        @test tab == T(5, raw)
    end
    # The third generator's local vector is the sum of two independent
    # donors. Its phase must follow both products in order.
    for d in (2, 3, 5), layout in (:generator, :qudit), E in (d == 2 ? (UInt8, Bits) : (UInt8,))
        raw = [1 0 1; 1 0 1; 0 0 0; 0 1 1; 0 (d-1) (d-1); 0 0 1; 0 0 2]
        for perm in ([1, 2, 3], [3, 2, 1])
            rows = vcat(perm, 3 .+ perm, 7)
            tab = DestabilizerTableau(d, raw[rows, :]; layout, eltype=E)
            before = copy(tab)
            canonicalize_clip!(tab)
            pair = extrema(index for (index, site) in enumerate(perm) if site <= 2)
            q = findfirst(==(3), perm)
            @test stabilizer_endpoints(tab) == [pair, pair, (q, q)]
            @test density_matrix(tab) ≈ density_matrix(before)
        end
    end
end

isdefined(Main, :st_padding_zero) || include(joinpath(@__DIR__, "storage_helpers.jl"))

@testset "Clipped endpoints and interval entropies" begin
    rng = Xoshiro(4081)
    for T in (StabilizerTableau, DestabilizerTableau), layout in (:generator, :qudit),
        d in (2, 3, 5), E in (d == 2 ? (Bits, UInt8) : (Int, UInt16)),
        storephase in (true, false), m in (0, 1, 3, 5)
        n = 5
        tab = T(d, n; layout, eltype=E, storephase)
        random_state!(rng, tab; m)
        before = copy(tab)
        @test canonicalize_clip!(tab) === tab
        @test tableau_layout(tab) == layout
        @test tab == before
        @test tab.m == m
        S = stabilizer_matrix(tab)
        ends = stabilizer_endpoints(tab)
        for j in 1:m
            occupied = [q for q in 1:n if S[q,j] != 0 || S[n+q,j] != 0]
            @test ends[j] == extrema(occupied)
        end
        for q in 1:n
            for side in 1:2
                js = findall(e -> e[side] == q, ends)
                @test length(js) <= 2
                if length(js) == 2
                    i, j = js
                    @test mod(S[q,i]*S[n+q,j] - S[n+q,i]*S[q,j], d) != 0
                end
            end
            if m == n
                @test count(e -> first(e) == q, ends) + count(e -> last(e) == q, ends) == 2
                @test 2 * entanglement_entropy(before, 1:q) == count(e -> e[1] <= q < e[2], ends)
            end
            for r in q:n
                @test entanglement_entropy(before, q:r) == r-q+1 - count(e -> q <= e[1] <= e[2] <= r, ends)
            end
        end
        if tab isa DestabilizerTableau
            D = destabilizer_matrix(tab)
            for i in 1:m, j in 1:m
                @test mod(sum(D[q,i]*S[n+q,j] - D[n+q,i]*S[q,j] for q in 1:n), d) == (i == j)
            end
            @test all(j -> tab.xdotz_cache[j] == mod(sum(S[q,j]*S[n+q,j] for q in 1:n), d), 1:m)
        end
        saved = copy(tab)
        canonicalize_clip!(tab)
        @test stabilizer_matrix(tab) == S
        @test tab.iscanonical == saved.iscanonical
        @test tab.pivcol_of_row == saved.pivcol_of_row
        @test tab.xdotz_cache == saved.xdotz_cache
        if tab isa DestabilizerTableau
            @test destabilizer_matrix(tab) == destabilizer_matrix(saved)
        end
        @test st_capacity_zero(tab) && st_padding_zero(tab)
        r1 = Xoshiro(83)
        r2 = copy(r1)
        for op in (SinglePauli(2, 1, 0), DoublePauli(1, 0, 1, 4, 0, d-1))
            @test measure!(r1, tab, op) == measure!(r2, before, op)
            @test tab == before
        end
        @test rand(r1, UInt64) == rand(r2, UInt64)
    end
end

@testset "Clipped and RCEF metadata" begin
    for T in (StabilizerTableau, DestabilizerTableau)
        tab = canonicalize!(T(3, [0 0; 0 0; 0 0; 1 0; 0 1; 1 1; 2 1]))
        @test tab.iscanonical && stabilizer_endpoints(tab) == [(1, 3), (2, 3)]
        before = copy(tab)
        canonicalize_clip!(tab)
        @test !tab.iscanonical && tab == before
        @test canonicalize!(tab) == before
        tab = canonicalize!(T(3, 5; state=:product))
        pivots = copy(tab.pivcol_of_row)
        canonicalize_clip!(tab)
        @test tab.iscanonical && tab.pivcol_of_row == pivots
    end
end

@testset "Packed endpoint boundaries" begin
    for layout in (:qudit, :generator), n in (1, 63, 64, 65, 129)
        tab = StabilizerTableau(2, n; state=:ghz, eltype=Bits, layout)
        ends = [(1,n); [(q-1,q) for q in 2:n]]
        @test stabilizer_endpoints(tab) == ends
        before = copy(tab)
        canonicalize_clip!(tab)
        @test tab == before && st_padding_zero(tab)
    end
end

@testset "Packed elimination across word boundaries" begin
    for layout in (:qudit, :generator), n in (63, 64, 65, 129)
        # Z₁Zₙ and Zₙ share their right end. Eliminating column n from
        # column 1 also updates dual n, across a generator word at n > 64.
        raw = zeros(Int, 2n + 1, n)
        for j in 1:n
            raw[n+j, j] = 1
        end
        raw[2n, 1] = 1
        raw[end, n] = 2
        packed = DestabilizerTableau(2, raw; layout, eltype=Bits)
        unpacked = DestabilizerTableau(2, raw; layout, eltype=UInt8)
        @test first(stabilizer_endpoints(packed)) == (1, n)
        canonicalize_clip!(packed)
        canonicalize_clip!(unpacked)
        @test stabilizer_endpoints(packed) == [(j, j) for j in 1:n]
        @test stabilizer_matrix(packed) == stabilizer_matrix(unpacked)
        @test destabilizer_matrix(packed) == destabilizer_matrix(unpacked)
        @test packed.phase[1] == 2 && st_padding_zero(packed)
        # For this final Z product basis the dual X block must be identity.
        D = destabilizer_matrix(packed)
        @test all(D[q,j] == (q == j) for q in 1:n, j in 1:n)
    end
end
