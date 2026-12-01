# End-to-end timing, separate from the CI microbenchmarks.
# julia -t1 -O2 --project=. benchmark/measurement_bounds.jl open 2 qudit 4096
# Optional trailing arguments: checkpoint, draw|replay, seed. A checkpoint
# serializes (raw X/Z generator matrix, RNG). Use "-" for a fresh X product.
using QuditClifford, Random, Serialization, SHA, Statistics

function event(rng, circuit, n)
    if circuit == :open
        return rand(rng) < 0.5 ? rand(rng, 1:n) : -rand(rng, 1:n-1)
    end
    if rand(rng) < 0.688
        a = rand(rng, 1:2n)
        rand(rng, 1:1) # historical draw of the Fendley exponent b = 1
        return n + a
    end
    j = rand(rng, 1:n)
    return rand(rng) < 0.5 ? j : -j
end

function parity_string(n, x, z1, z2)
    v = zeros(Int, 2n)
    v[1:n] .= 1
    x != 0 && (v[x] = 0)
    v[n+z1] = v[n+z2] = 1
    return GeneralPauli(v, 0)
end

function run_event!(rng, tab, code)
    n = tab.n
    if code < 0
        j = -code
        j == n && return measure!(rng, tab, parity_string(n, 0, n, 1))
        return measure!(rng, tab, DoublePauli(j, 0, tab.d-1, j+1, 0, 1))
    elseif code <= n
        return measure!(rng, tab, SinglePauli(code, 1, 0))
    end
    a = code - n
    j = cld(a, 2)
    k, l = mod1(j+1, n), mod1(j+2, n)
    if isodd(a)
        j == n-1 && return measure!(rng, tab, parity_string(n, j, k, l))
        return measure!(rng, tab, TriplePauli(j,1,0,k,0,1,l,0,1))
    end
    j == n && return measure!(rng, tab, parity_string(n, l, j, k))
    return measure!(rng, tab, TriplePauli(j,0,1,k,0,1,l,1,0))
end

function advance!(tab, rng, circuit, count, trace, offset)
    for i in 1:count
        code = isnothing(trace) ? event(rng, circuit, tab.n) : trace[offset+i]
        run_event!(rng, tab, code)
    end
end

function main(args)
    circuit, d, layout, n = Symbol(args[1]), parse(Int,args[2]), Symbol(args[3]), parse(Int,args[4])
    circuit in (:open,:ring) && n >= 3 || error("expected open or ring and L ≥ 3")
    circuit == :ring && d != 2 && error("Majorana ring requires d=2")
    path = get(args,5,"-")
    mode = get(args,6,"draw")
    mode in ("draw","replay") || error("expected draw or replay")
    rng = Xoshiro(parse(Int,get(args,7,"1")))
    E = d == 2 ? Bits : UInt8
    setup = @elapsed if path == "-"
        tab = StabilizerTableau(d,n; state=:X, storephase=false, layout, eltype=E)
    else
        raw,rng = deserialize(path)
        size(raw) == (2n,n) || error("checkpoint shape")
        tab = StabilizerTableau(d,raw; check=false, storephase=false, layout, eltype=E)
    end
    trace = if mode == "replay"
        ref, rr = copy(tab), copy(rng)
        map(1:((64+6*20)*2n)) do _
            code = event(rr,circuit,n)
            run_event!(rr,ref,code)
            code
        end
    end
    advance!(tab,rng,circuit,64*2n,trace,0)
    samples = Float64[]
    allocations = Int[]
    for w in 0:5
        trial = @timed advance!(tab,rng,circuit,20*2n,trace,(64+20w)*2n)
        if w > 0
            push!(samples, 1000trial.time/20)
            push!(allocations, trial.bytes)
        end
    end
    matrix = htol.(Int64.(stabilizer_matrix(tab)))
    digest = bytes2hex(sha256(reinterpret(UInt8,vec(matrix))))
    println((; circuit,d,layout,n,mode,package=pkgdir(QuditClifford),setup,
             ms_per_step=samples,median=median(samples),bytes_per_window=allocations,
             digest,next_rng=rand(rng,UInt64)))
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
