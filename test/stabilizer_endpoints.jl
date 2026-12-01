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
