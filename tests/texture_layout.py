#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Exercise the driver's actual block arithmetic / refusal order under ASan and UBSan,
without a Metal SDK. The extracted snippets stop before GPU or CPU access."""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
source = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
surface = (source / 'driver/Texture.mm').read_text()
surface = surface.split('- (instancetype)initWithSurface:', 1)[1]
row, = re.findall(r'^    const NSUInteger rowBytes = .*?;$', surface, re.M)
# Evaluate the actual refusal predicate with the shape and surface checks stubbed.
refusal, = re.findall(r'    if \((format == VK_FORMAT_UNDEFINED .*?)\) \{', surface, re.S)
refusal = refusal.replace('info.format', 'ordinaryFormat')
copy = (source / 'driver/Texture+Bytes.mm').read_text().split('toTexture:(bool)toTexture {', 1)[1]
copy = copy[copy.index('    if (coded &&'):copy.index('    if (!bytesPerRow)')].replace('@"', '"')
program = r'''
#include <cassert>
#include <cstddef>
#include <cstring>
using NSUInteger = std::size_t;
struct Size { NSUInteger width, height; };
struct Shape { NSUInteger width, levels = 1, samples = 1; };
struct Info { NSUInteger blockBytes, blockWidth, blockHeight; };
struct Coded { int second; NSUInteger texelBytes; };
constexpr int VK_FORMAT_UNDEFINED = 0, MTLPixelFormatInvalid = 0;
std::size_t resultRow, resultRows;
bool refused;
void logRefusal(const char *) { refused = true; }
void importRow(Shape shape, NSUInteger texelsPerBlock, NSUInteger texelBytes, int format) {
    const bool flat = true, fits = true, secondFits = true, drawn = false, compressed = false;
    const int ordinaryFormat = format;
''' + row + '\n    refused = ' + refusal + r''';
    resultRow = rowBytes;
}
void cpuCopy(Info info, const Coded *coded, unsigned _aspects, Size size) {
    struct { Size size; } region{size};
''' + copy + r'''
    resultRow = rowBytes;
    resultRows = rows;
}
int main(int argc, char **argv) {
    assert(argc == 2);
    if (!std::strcmp(argv[1], "surface")) {
        importRow({1280}, 0, 0, VK_FORMAT_UNDEFINED);
        assert(refused);
        importRow({1280}, 0, 4, 1); assert(refused);
        importRow({1280}, 2, 4, 1); assert(!refused && resultRow == 2560);
        importRow({13}, 4, 16, 1); assert(!refused && resultRow == 64);
        importRow({1280}, 1, 1, 1); assert(!refused && resultRow == 1280);
    } else {
        const Coded twoPlane{1, 1}, onePlane{MTLPixelFormatInvalid, 8};
        cpuCopy({0, 0, 0}, &twoPlane, 1, {1280, 960}); assert(refused);
        refused = false;
        cpuCopy({4, 0, 1}, nullptr, 1, {13, 5}); assert(refused);
        refused = false;
        cpuCopy({4, 1, 0}, nullptr, 1, {13, 5}); assert(refused);
        refused = false;
        cpuCopy({4, 1, 1}, nullptr, 3, {13, 5}); assert(refused);
        refused = false;
        cpuCopy({0, 1, 1}, &onePlane, 1, {13, 2}); assert(!refused && resultRow == 104 && resultRows == 2);
        cpuCopy({4, 1, 1}, nullptr, 1, {13, 5}); assert(!refused && resultRow == 52 && resultRows == 5);
        cpuCopy({4, 2, 1}, nullptr, 1, {14, 5}); assert(!refused && resultRow == 28 && resultRows == 5);
        cpuCopy({16, 4, 4}, nullptr, 1, {13, 5}); assert(!refused && resultRow == 64 && resultRows == 2);
    }
}
'''
cpp = out / 'texture-layout.cpp'
cpp.write_text(program)
exe = out / 'texture-layout'
subprocess.run(['c++', '-std=c++20', '-O1', '-Wall', '-Wextra', '-Werror', '-fsanitize=address,undefined',
                '-fno-sanitize-recover=all', str(cpp), '-o', str(exe)], check=True)
for mode in ('surface', 'bytes'):
    subprocess.run([str(exe), mode], check=True)
