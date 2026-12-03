##### byte transposes out of qudit-major UInt8 blocks #####
#
# A qudit-major `UInt8` block holds the generators of site `q` in the
# contiguous column `x[:, q]`. The rank workspaces want them the other way
# round, a generator per column, so every copy into them is a transpose. Read
# and written one byte at a time it costs about a cycle per entry; here it
# runs in SIMD registers, 16 source columns by 8 generators per tile:
#
#   - each source column gives 8 bytes, the entries of generators o+1:o+8;
#   - zipping source r with source r+8 and three rounds of the byte unpack
#     (row i with row i+4, lower and upper halves) leave in vector g the 16
#     sources' entries of generator o+g, in source order. A round maps the
#     7-bit index (row, column) of a byte to its rotation by one bit, so three
#     rounds after the zip move the column bits into the row.
#
# The shuffles are generic LLVM `shufflevector`s on `<8 x i8>`/`<16 x i8>`,
# which every target lowers to its own byte shuffles; vectors are loaded and
# stored in element order, so the result does not depend on endianness.
#
# A tile writes 16 contiguous entries into each of 8 destination columns.
# Sixteen columns at once would put 16 lines into one L1 set whenever the
# destination column stride is a multiple of 4 KiB (the rank workspace has
# 2n rows, so n = 2048 and its neighbours) and thrash it: at n = 2048 that
# made the interleaved copy 2x slower than 8 columns. Tiles are visited in
# blocks of `_BYTE_TILE_COLS` generators by `_BYTE_TILE_ROWS` destination
# rows, so the source lines a block reads stay in L1 while its 8-column strips
# are written.
# On an i7-13700 (d = 3, n = 1023-4096) blocks of 128 x 128 and 128 x 256 were
# within 5% of the best of 64-256 each way; the half-chain copy took 0.22-0.30x
# and the interleaved copy 0.35-0.46x the time of the scalar tiled transpose.
#
# `stabilizer_matrix` does not use this: widened to `Int`, the same tiles took
# as long as the scalar `_transpose_into!` at n = 256-1024 (the 8-byte stores
# into the fresh matrix set the time, not the transpose), and at most 16% less
# at n = 2047-2048, where first touching the result takes longer than either.

const _V8 = NTuple{8, VecElement{UInt8}}
const _V16 = NTuple{16, VecElement{UInt8}}

const _BYTE_TILE_COLS = 128
const _BYTE_TILE_ROWS = 256

# The bytes of `a` and `b` alternately, a[1], b[1], a[2], b[2], ...
@inline _zip_bytes(a::_V8, b::_V8) = Base.llvmcall("""
    %r = shufflevector <8 x i8> %0, <8 x i8> %1, <16 x i32> <i32 0, i32 8, i32 1, i32 9, i32 2, i32 10, i32 3, i32 11, i32 4, i32 12, i32 5, i32 13, i32 6, i32 14, i32 7, i32 15>
    ret <16 x i8> %r""", _V16, Tuple{_V8, _V8}, a, b)

# The lower and upper eight bytes of `a` and `b`, zipped.
@inline _unpack_lo(a::_V16, b::_V16) = Base.llvmcall("""
    %r = shufflevector <16 x i8> %0, <16 x i8> %1, <16 x i32> <i32 0, i32 16, i32 1, i32 17, i32 2, i32 18, i32 3, i32 19, i32 4, i32 20, i32 5, i32 21, i32 6, i32 22, i32 7, i32 23>
    ret <16 x i8> %r""", _V16, Tuple{_V16, _V16}, a, b)
@inline _unpack_hi(a::_V16, b::_V16) = Base.llvmcall("""
    %r = shufflevector <16 x i8> %0, <16 x i8> %1, <16 x i32> <i32 8, i32 24, i32 9, i32 25, i32 10, i32 26, i32 11, i32 27, i32 12, i32 28, i32 13, i32 29, i32 14, i32 30, i32 15, i32 31>
    ret <16 x i8> %r""", _V16, Tuple{_V16, _V16}, a, b)

@inline function _unpack_round(R::NTuple{8, _V16})
    return ntuple(Val(8)) do k
        @inline
        i = (k - 1) >> 1
        isodd(k) ? _unpack_lo(R[i + 1], R[i + 5]) : _unpack_hi(R[i + 1], R[i + 5])
    end
end

# Vector g holds byte `o + g - 1` past `p + s[k]` in entry k, for k in 1:16.
@inline function _byte_tile(p::Ptr{UInt8}, s::NTuple{16, Int}, o::Int)
    R = ntuple(Val(8)) do r
        @inline
        _zip_bytes(unsafe_load(Ptr{_V8}(p + s[r] + o)), unsafe_load(Ptr{_V8}(p + s[r + 8] + o)))
    end
    return _unpack_round(_unpack_round(_unpack_round(R)))
end

@inline _store_tile!(pd::Ptr{UInt8}, i::Int, ld::Int, R::NTuple{8, _V16}) =
    Base.Cartesian.@nexprs 8 g -> unsafe_store!(Ptr{_V16}(pd + i + (g - 1) * ld), R[g])

# `dst[r + i, j] = unsafe_load(p + src(i) + j - 1)` for i in 1:R and j in 1:m:
# row `i` of the destination comes from the source column that starts at byte
# `src(i)` past `p`, one byte per generator. The caller keeps the source alive
# and every byte it names in bounds.
function _transpose_bytes!(dst::Matrix{UInt8}, r::Int, p::Ptr{UInt8}, src::F, R::Int, m::Int) where {F}
    (R <= 0 || m <= 0) && return dst
    checkbounds(dst, r + 1, 1)
    checkbounds(dst, r + R, m)
    ld = size(dst, 1)
    m8 = m & ~7
    R16 = R & ~15
    GC.@preserve dst begin
        pd = pointer(dst)
        @inbounds for jb in 1:_BYTE_TILE_COLS:m8, ib in 1:_BYTE_TILE_ROWS:R16
            je = min(jb + _BYTE_TILE_COLS - 1, m8)
            ie = min(ib + _BYTE_TILE_ROWS - 1, R16)
            for j0 in jb:8:je, i0 in ib:16:ie
                s = ntuple(k -> (@inline; src(i0 + k - 1)), Val(16))
                _store_tile!(pd, (j0 - 1) * ld + r + i0 - 1, ld, _byte_tile(p, s, j0 - 1))
            end
        end
    end
    # The rows past the last whole tile, then the generators past it. The at
    # most 15 rows left over take their source offsets from a tuple: calling
    # `src` for every entry made the half-chain copy at n = 8-15, where no
    # tile fits, up to 2x slower than the scalar tiled transpose.
    c = R - R16
    if c > 0 && m8 > 0
        s = ntuple(k -> (@inline; src(R16 + min(k, c))), Val(15))
        @inbounds for j in 1:m8, k in 1:c
            dst[r + R16 + k, j] = unsafe_load(p + s[k] + j - 1)
        end
    end
    @inbounds for j in (m8 + 1):m
        @simd for i in 1:R
            dst[r + i, j] = unsafe_load(p + src(i) + j - 1)
        end
    end
    return dst
end

# The 8 × 8 byte matrix held in eight words (entry (k, i) is byte `i` of word
# `k`, bytes least significant first), transposed: byte `k` of word `i` of the
# result is byte `i` of word `k`. Each round exchanges the bytes with bit `j`
# set of word `k` with the bytes without it of word `k + j`, for every `k`
# without bit `j`, as `_t64` does with bits.
@inline function _transpose_word_bytes(a::NTuple{8, UInt64})
    a1, a2, a3, a4, a5, a6, a7, a8 = a
    @inline function ex(u, v, s, m)
        t = ((u >> s) ⊻ v) & m
        return u ⊻ (t << s), v ⊻ t
    end
    m4, m2, m1 = 0x00000000ffffffff, 0x0000ffff0000ffff, 0x00ff00ff00ff00ff
    a1, a5 = ex(a1, a5, 32, m4); a2, a6 = ex(a2, a6, 32, m4)
    a3, a7 = ex(a3, a7, 32, m4); a4, a8 = ex(a4, a8, 32, m4)
    a1, a3 = ex(a1, a3, 16, m2); a2, a4 = ex(a2, a4, 16, m2)
    a5, a7 = ex(a5, a7, 16, m2); a6, a8 = ex(a6, a8, 16, m2)
    a1, a2 = ex(a1, a2, 8, m1); a3, a4 = ex(a3, a4, 8, m1)
    a5, a6 = ex(a5, a6, 8, m1); a7, a8 = ex(a7, a8, 8, m1)
    return (a1, a2, a3, a4, a5, a6, a7, a8)
end
