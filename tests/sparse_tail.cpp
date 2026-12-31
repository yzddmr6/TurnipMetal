// SPDX-License-Identifier: BSD-2-Clause-Patent
// A 2D array with two slices. The root owns a single tile row per slice
// for the last mip levels. Views always report levels relative to themselves.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

using NSUInteger = size_t;
struct MTLSize { NSUInteger width, height, depth; };
struct MTLRegion { struct { NSUInteger x, y, z; } origin; MTLSize size; };
MTLSize MTLSizeMake(NSUInteger x, NSUInteger y, NSUInteger z) { return {x, y, z}; }
MTLRegion MTLRegionMake2D(NSUInteger x, NSUInteger y, NSUInteger w, NSUInteger h) { return {{x,y,0}, {w,h,1}}; }
struct TextureShape {
    NSUInteger levels;
    MTLSize sizeOfLevel(NSUInteger n) const { return {512u >> n, 512u >> n, 1}; }
    NSUInteger slices() const { return 2; }
};
namespace adreno {
struct Tile { uint32_t level, slice, x, y; };
}
struct AdrenoMemory { struct { NSUInteger bytes; } _allocation; };
struct AdrenoHeap { AdrenoMemory *_memory; };
struct TilePlace { AdrenoMemory *memory; uint32_t tile; };
enum MTLSparseTextureMappingMode { MTLSparseTextureMappingModeMap, MTLSparseTextureMappingModeUnmap };
#define logRefusal(message) ((void)0)

struct SparseTiles {
    const NSUInteger tileBytes = 65536;
    struct { uint32_t firstLevel, tiles; } tail{3, 2};
    bool _image = true;
    AdrenoMemory *_addresses = nullptr;
    TextureShape _shape{10};
    MTLSize _tile{128, 128, 1};
    std::unordered_map<uint64_t, TilePlace> _places;
    std::vector<adreno::Tile> _changed;
    MTLSize sizeInTiles(NSUInteger) const;
    std::vector<adreno::Tile> within(const MTLRegion &, NSUInteger, NSUInteger) const;
    TilePlace placeOf(const adreno::Tile &) const;
    void put(const adreno::Tile &, TilePlace);
};
#include "mapping.inc"

static void viewMappings() {
    SparseTiles a, b;
    AdrenoMemory memory{{16 * a.tileBytes}};
    AdrenoHeap heap{&memory};
    View root{&a, 0, 0, {10}}, last{&a, 9, 1, {1}}, other{&b, 4, 0, {3}}, before{&a, 1, 0, {2}};
    assert(root.firstMipmapInTail() == 3 && root.tailSizeInBytes() == 2 * a.tileBytes);
    assert(!last.firstMipmapInTail() && last.tailSizeInBytes() == root.tailSizeInBytes());
    MTLRegion row{{0, 0, 0}, {last.tailSizeInBytes() / a.tileBytes, 1, 1}};
    auto all = last.tilesOf(row, 0, 0);
    assert(all.size() == row.size.width);
    place(a, all, &heap, MTLSparseTextureMappingModeMap, 6);
    auto parent = root.tilesOf(row, root.firstMipmapInTail(), 1);
    assert(parent.size() == all.size());
    const auto viaHeap = last.heapTiles({{}, {1,1,1}}, 0, 0);
    const auto viaRoot = root.heapTiles({{}, {1,1,1}}, 9, 1);
    assert(viaHeap.size() == parent.size() && viaRoot.size() == parent.size());
    for (size_t i = 0; i < all.size(); ++i) {
        assert(key(all[i]) == key(parent[i]));
        assert(key(viaHeap[i]) == key(parent[i]) && key(viaRoot[i]) == key(parent[i]));
        assert(a.placeOf(parent[i]).memory == &memory && a.placeOf(parent[i]).tile == 6 + i);
    }
    assert(!a.placeOf({3, 0, 0, 0}).memory);
    MTLRegion part{{1, 0, 0}, {1, 1, 1}};
    copy(a, last.tilesOf(part, 0, 0), b, other.tilesOf(part, 0, 0));
    assert(b.placeOf({3, 0, 1, 0}).tile == 7 && !b.placeOf({3, 0, 0, 0}).memory);
    place(a, all, nullptr, MTLSparseTextureMappingModeUnmap, 0);
    assert(a._places.empty() && b._places.size() == 1);
    assert(before.firstMipmapInTail() == 2 && !before.tailSizeInBytes());
    View top{&a, 0, 0, {1}}, plain{nullptr, 0, 0, {1}};
    assert(top.firstMipmapInTail() == 1 && !top.tailSizeInBytes());
    assert(!plain.firstMipmapInTail() && !plain.tailSizeInBytes());
    auto regular = before.tilesOf({{}, {1, 1, 1}}, 1, 1);
    assert(regular.size() == 1 && regular[0].level == 2 && regular[0].slice == 1);
    assert(last.tilesOf({{2, 0, 0}, {1, 1, 1}}, 0, 0).empty());
    puts("Sparse tail views: level, slice, map, partial copy, unmap and ordinary levels passed");
}

using MTLOrigin = decltype(MTLRegion::origin);
static void moveTiles(View *source, NSUInteger sourceSlice, NSUInteger sourceLevel, MTLOrigin sourceOrigin,
                      MTLSize size, View *destination, NSUInteger destinationSlice, NSUInteger destinationLevel,
                      MTLOrigin destinationOrigin) {
#include "move.inc"
}


static void moveMappings() {
    SparseTiles a, b;
    AdrenoMemory memory{{16 * a.tileBytes}};
    AdrenoHeap heap{&memory};
    View root{&a, 0, 0, {10}}, inside{&b, 5, 1, {4}}, before{&a, 1, 0, {2}};
    const MTLSize one{1, 1, 1};
    place(a, root.heapTiles({{}, one}, 9, 1), &heap, MTLSparseTextureMappingModeMap, 6);
    // Name a later mip at each end. Move just x=1 into x=0 of slice 1.
    moveTiles(&root, 1, 9, {1, 0, 0}, one, &inside, 0, 2, {});
    assert(!a.placeOf({3, 1, 1, 0}).memory && a.placeOf({3, 1, 0, 0}).tile == 6);
    assert(b.placeOf({3, 1, 0, 0}).tile == 7 && b._places.size() == 1);
    // An occupied destination leaves its corresponding source intact.
    moveTiles(&inside, 0, 0, {}, one, &root, 1, 3, {});
    assert(b.placeOf({3, 1, 0, 0}).tile == 7 && a.placeOf({3, 1, 0, 0}).tile == 6);
    moveTiles(&inside, 0, 4, {}, one, &root, 1, 3, {1, 0, 0});
    moveTiles(&inside, 0, 1, {}, one, &root, 1, 10, {1, 0, 0});
    assert(b._places.size() == 1 && a._places.size() == 1);
    moveTiles(&inside, 0, 1, {}, one, &root, 1, 8, {1, 0, 0});
    assert(b._places.empty() && a.placeOf({3, 1, 1, 0}).tile == 7);
    // Ordinary levels of a view without a visible tail retain their level and slice.
    a.put({2, 0, 0, 0}, {&memory, 11});
    moveTiles(&before, 0, 1, {}, one, &root, 1, 1, {1, 1, 0});
    assert(!a.placeOf({2, 0, 0, 0}).memory && a.placeOf({1, 1, 1, 1}).tile == 11);
    puts("Sparse tail moves: source and destination views passed");
}

int main() {
    viewMappings();
    moveMappings();
}
