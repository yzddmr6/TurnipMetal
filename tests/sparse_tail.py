#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Run the staged Metal view-to-tile and Metal 4 mapping code with host objects."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import re


def section(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def method_body(text, signature):
    return re.search(re.escape(signature) + r"\s*\{(.*?)\n?\}", text, re.S).group(1)


def mapping(driver):
    texture = (driver/'Texture.mm').read_text()
    sparse = (driver/'Sparse.mm').read_text()
    queue = (driver/'metal4/Queue4.mm').read_text()
    encoder = (driver/'ResourceStateEncoder.mm').read_text()
    # Update and both sides of copy go through the same view translation.
    assert '[one tilesOf:operation.textureRegion' in queue
    assert '[from tilesOf:operation.sourceRegion' in queue and '[to tilesOf:{operation.destinationOrigin' in queue
    assert '_firstLevel = parent->_firstLevel + level;' in texture
    assert '_sparse = parent->_sparse;' in texture
    yield section(sparse, 'uint64_t key(', '}  // namespace')
    body = section(sparse, 'MTLSize SparseTiles::sizeInTiles(', 'void SparseTiles::bind(')
    yield body.replace(section(body, '        logRefusal(', '        return {};'), '')
    yield section(queue, 'void place(SparseTiles', 'MTLRegion rowOf(')
    yield 'struct View { SparseTiles *_sparse; NSUInteger _firstLevel, _firstSlice; TextureShape _shape;'
    for name in ('firstMipmapInTail', 'tailSizeInBytes'):
        yield 'NSUInteger ' + name + '() {' + method_body(texture, '- (NSUInteger)' + name) + '}'
    yield 'std::vector<adreno::Tile> tilesOf(const MTLRegion &region, NSUInteger level, NSUInteger slice) {'
    yield section(texture, '- (std::vector<adreno::Tile>)tilesOf:', '\n}').split('{', 1)[1]
    yield '}'
    # A Metal 3 heap operation names any level in the tail and maps it as a whole.
    update = section(encoder, '    // The levels of the tail', '    for (const adreno::Tile &tile')
    yield 'auto heapTiles(MTLRegion region, NSUInteger level, NSUInteger slice) {'
    yield '    SparseTiles &tiles = *_sparse;'
    yield update.replace('texture.firstMipmapInTail', 'firstMipmapInTail()').replace('texture->', '')
    yield '    return tilesOf(region, level, slice);'
    yield '} };'


def move(driver):
    encoder = (driver / 'ResourceStateEncoder.mm').read_text()
    method = section(encoder, '- (void)moveTextureMappingsFromTexture:', '\n}')
    assert 'source->_heap != destination->_heap' in method
    body = method.split('[self change:{source, destination} by:^{', 1)[1].split('} for:_cmd];')[0]
    # Translate only the two ObjC selectors and accessors. The mapping keys,
    # slice/level selection, occupied-destination check and move are staged code.
    body, count = re.subn(r'\[(\w+) tilesOf:(\{[^}]+\}) level:(.*?) slice:(\w+)\]',
                          r'\1->tilesOf(\2, \3, \4)', body)
    assert count == 2
    return (body.replace('AdrenoTexture *', 'View *')
            .replace('texture.mipmapLevelCount', 'texture->_shape.levels')
            .replace('texture.firstMipmapInTail', 'texture->firstMipmapInTail()'))


if __name__ == '__main__':
    driver = Path(sys.argv[1]) / 'driver'
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        (tmp/'mapping.inc').write_text('\n'.join(mapping(driver)))
        (tmp/'move.inc').write_text(move(driver))
        subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O1', '-Wall', '-Wextra', '-Werror',
                        '-I', tmp, Path(__file__).with_suffix('.cpp'), '-o', tmp/'sparse-tail'], check=True)
        subprocess.run([tmp/'sparse-tail'], check=True)
