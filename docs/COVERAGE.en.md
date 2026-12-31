<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Metal feature coverage

[简体中文](COVERAGE.md)

Apple's [table of Metal features](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf) (of 2026-10-23), row by row: what the driver has, what it lacks, which case checks it, and who is working on it. To fill a gap, look at the column "Open" first and say so in that issue; where there is none, open a draft pull request. A pull request that changes a feature or adds a case also changes [`coverage/metal.toml`](../coverage/metal.toml) and runs `tools/coverage`, which updates this page.

| State | Meaning |
| :---: | --- |
| ✅ | Works; cases of the conformance program check it on the device |
| 🔵 | Is there, but no case checks it yet |
| 🟡 | Works in part; the column "What is missing" says what is not there |
| ⬜ | Is not there |
| ⛔ | The GPU cannot |
| ⚙️ | Belongs to a framework of macOS, over the driver's ordinary calls |

## The families reported

Programs and the system's frameworks choose their code by the GPU family. The driver reports Apple 1–3, Mac 1–2, Common 1–3 and Metal 4 now.

- **Apple 4–6**: most features of these families in the tables below are in `dev`. The commit that reports them is the draft pull request [#71](https://github.com/yzddmr6/TurnipMetal/pull/71). It cannot be merged yet: with these families reported, WindowServer corrupts its own heap and ends within minutes, and the cause is not known. Leads are welcome.
- **Apple 7**: there is no branch of its own. Apple 4–6 have to be reported first, and the gaps up to Apple 7 below filled. MetalFX's temporal upscaling and frame interpolation wait for it. The design is discussed in [#67](https://github.com/yzddmr6/TurnipMetal/issues/67).
- **Metal 3 and Mac Catalyst**: see [#54](https://github.com/yzddmr6/TurnipMetal/pull/54) and [#55](https://github.com/yzddmr6/TurnipMetal/pull/55).

## By family

The family is the first Apple GPU that has the feature. These are the features of the table; its limits and pixel formats have not been compared row by row yet.

<!-- tools/coverage writes what follows -->

| Family | ✅ | 🔵 | 🟡 | ⬜ | ⛔ | ⚙️ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple 2 | 19 | 7 | 1 | 1 | 0 | 2 |
| Apple 3 | 13 | 1 | 4 | 0 | 0 | 1 |
| Apple 4 | 7 | 3 | 2 | 0 | 0 | 0 |
| Apple 5 | 5 | 1 | 2 | 0 | 0 | 1 |
| Apple 6 | 8 | 4 | 6 | 2 | 0 | 0 |
| Apple 7 | 18 | 4 | 3 | 2 | 0 | 1 |
| Apple 8 | 4 | 0 | 1 | 1 | 0 | 0 |
| Apple 9 | 6 | 1 | 1 | 3 | 0 | 1 |
| Apple 10 | 0 | 4 | 1 | 2 | 0 | 0 |
| Apple 11 | 0 | 0 | 0 | 2 | 2 | 0 |
| **All** | **80** | **25** | **21** | **13** | **2** | **6** |

### Apple 2

| Feature | State | What is missing | Open | Cases |
| --- | :---: | --- | --- | --- |
| Separate depth and stencil attachments | 🟡 | Depth16Unorm beside a stencil attachment is refused; other pairs work. | | `depth-stencil.two-textures`, `depth-stencil.one-loaded-one-cleared`, `depth-stencil.halves-of-two-textures`, `depth-stencil.resolves-apart`, `depth-stencil.two-memoryless`, `depth-stencil.two-sizes` |
| PVRTC pixel formats | ⬜ | Refused. The textures would have to be decoded when they are filled. | | |
| Sampler maximum anisotropy | 🔵 | No case sets maxAnisotropy. | | |
| 16-bit unsigned integer coordinates | 🔵 | No case reads or writes a texture at ushort coordinates. | | |
| MSAA blits | 🔵 | No case copies between multisampled textures. | | |
| Uniform type | 🔵 | No test uses `uniform<T>`. | | |
| Fast resource loading | 🔵 | No case loads a file. | | |
| Depth sample compare bias and gradient | 🔵 | Comparisons are checked at a given level only, not with a bias or gradient. | | |
| Nonprivate depth stencil textures | 🔵 | Every depth texture of the cases is private or memoryless. | | |
| MetalKit | ⚙️ | Metal's own code over the driver's ordinary calls. | | |
| Metal performance shaders | ⚙️ | Metal's own kernels; the driver compiles and runs them. | | |
| Programmable blending | ✅ | | | `blend.read-the-attachment`, `blend.read-what-another-pipeline-drew`, `texture.formats-attachment` |
| EAC/ETC pixel formats | ✅ | | | `compressed.etc2-and-eac` |
| ASTC pixel formats | ✅ | | | `compressed.astc` |
| Wide color pixel format | ✅ | | | `texture.formats-read`, `texture.formats-render` |
| Depth-16 pixel format | ✅ | | | `depth.formats` |
| Linear textures | ✅ | | | `texture.of-a-buffer` |
| Stencil texture views | ✅ | | | `stencil.two-sides-and-sampling` |
| Sampler LOD clamp | ✅ | | | `sampler.levels` |
| Memoryless render targets | ✅ | | | `pass.memoryless`, `depth-stencil.two-memoryless`, `tile.memoryless` |
| Dual-source blending | ✅ | | | `blend.factors-unorm`, `blend.factors-float` |
| Programmable sample positions | ✅ | | | `msaa.positions-of-the-program`, `msaa.interpolants` |
| Deferred store action | ✅ | | | `pass.store-action-given-late` |
| Resource heaps | ✅ | | | `heap.automatic`, `heap.aliases-share-memory`, `heap.use-and-fences`, `heap.of-one-resource` |
| Function specialization | ✅ | | | `function.constants` |
| Extract, insert, and reverse bits | ✅ | | | `arithmetic.integers` |
| SIMD barrier | ✅ | | | `simdgroups.rows-of-a-threadgroup` |
| Argument buffers tier 1 | ✅ | | | `arguments.encoder`, `arguments.descriptors` |
| Texture swizzle | ✅ | | | `texture.swizzles` |
| Placement heap | ✅ | | | `heap.placement`, `heap.aliases-share-memory` |

### Apple 3

| Feature | State | What is missing | Open | Cases |
| --- | :---: | --- | --- | --- |
| Compressed volume texture formats | 🔵 | No case makes a compressed 3D texture. | | |
| Extended range pixel formats | 🟡 | XR textures cannot be gathered, compared, written by shaders, used as cubes or in vertex functions, nor set by an argument encoder; some blend factors are refused for BGR10_XR. | | `surface.extended-range`, `surface.drawing-an-extended-range`, `texture.cpu-extended-range`, `texture.formats-render`, `texture.formats-attachment` |
| Indirect command buffers (rendering) | 🟡 | A shader cannot choose the pipeline together with bound textures, ordered fragments, amplification or patches. | | `indirect-commands.draws-from-the-cpu`, `indirect-commands.draws-from-the-gpu`, `indirect-commands.draws-from-the-pass`, `indirect-commands.pipelines-from-the-gpu`, `indirect-commands.copies-by-a-kernel`, `indirect-commands.pipelines-in-a-range-from-the-gpu` |
| Indirect command buffers (compute) | 🟡 | Kernels of commands cannot use an imageblock with an explicit layout or an array of buffers bound directly. | | `indirect-commands.dispatches`, `indirect-commands.dispatches-from-the-gpu`, `indirect-commands.dispatch-copies-by-a-kernel`, `indirect-commands.dispatches-over-regions` |
| 64-bit integer math | 🟡 | mad_sat of 64-bit integers is refused. Add, multiply and shift are checked, division is not. | | `arithmetic.integers` |
| MSAA depth resolve | ✅ | | | `msaa.depth-and-stencil-resolve`, `depth-stencil.resolves-apart` |
| Array of textures (read) | ✅ | | | `arguments.every-slot`, `arguments.pointers-to-an-array-of-textures`, `arguments.textures-and-samplers` |
| Array of samplers | ✅ | | | `arguments.pointers-to-an-array-of-textures`, `arguments.textures-and-samplers` |
| MTLSamplerState support for comparison functions | ✅ | | | `sampler.compare` |
| Counting occlusion query | ✅ | | | `fragment.visibility-results`, `fragment.visibility-results-add-up` |
| Base vertex/instance drawing | ✅ | | | `draw.indexed`, `draw.negative-base-vertex`, `draw.vertex-start`, `vertex.steps` |
| Combined MSAA store and resolve action | ✅ | | | `msaa.coverage-and-resolve`, `depth-stencil.resolves-apart` |
| Memory barriers | ✅ | | | `compute.concurrent-with-barriers`, `indirect-commands.draws-from-the-pass`, `meshes.waiting-for-each-other` |
| Indirect command buffer support for memory barriers (compute) | ✅ | | | `indirect-commands.dispatches`, `indirect-commands.dispatches-over-regions` |
| Tessellation | ✅ | | | `tessellation.patches-without-holes`, `tessellation.triangles-and-culling`, `tessellation.factors-from-a-kernel`, `tessellation.where-the-vertices-are`, `tessellation.the-number-of-control-points` |
| Read/write buffers in functions | ✅ | | | `fragment.discard-and-writes`, `fragment.vertex-only`, `compute.atomics` |
| Indirect draw and dispatch arguments | ✅ | | | `draw.indirect`, `compute.indirect` |
| MetalFX spatial upscaling | ⚙️ | The framework's own shaders. | | |
| Binary archives | ✅ | | | `function.binary-archives`, `archives.render`, `archives.metal4`, `archives.script` |

### Apple 4

| Feature | State | What is missing | Open | Cases |
| --- | :---: | --- | --- | --- |
| Imageblocks | 🟡 | alias_implicit_imageblock, and an explicit imageblock returned together with depth or stencil. | [#67](https://github.com/yzddmr6/TurnipMetal/issues/67) | `tile.imageblock`, `tile.explicit-imageblock`, `tile.samples-and-layers`, `compute.imageblocks`, `texture.block-writes-only` |
| Tile shaders | 🟡 | A fragment function as the tile function. MetalFX frame interpolation needs it. | [#69](https://github.com/yzddmr6/TurnipMetal/issues/69) | `tile.threadgroup-memory`, `tile.reduction`, `tile.same-pipeline`, `tile.parallel-encoders`, `tile.draws-in-a-corner`, `tile.metal-4`, `texture.formats-tile-function` |
| Quad-scoped permute operations | 🔵 | quad_broadcast and quad_shuffle are not all checked. | | |
| Read/write cube map textures in functions | 🔵 | Reading and writing cubes are checked apart, access::read_write is not. | | |
| Relaxed math | 🔵 | No case sets MTLMathModeRelaxed. | | |
| Cube map texture arrays | ✅ | | | `texture.dimensions-read`, `texture.dimensions-write` |
| Read/write textures in functions | ✅ | | | `texture.read-write-access`, `blend.raster-order`, `texture.write-without-the-usage` |
| Imageblock sample coverage control | ✅ | | | `tile.samples-and-layers`, `tile.packed-formats` |
| Post-depth coverage | ✅ | | | `msaa.coverage-behind-the-tests` |
| Raster order groups | ✅ | | | `blend.raster-order` |
| Nonuniform threadgroup size | ✅ | | | `compute.thread-positions` |
| Dynamic stride for attribute buffers | ✅ | | | `vertex.stride-given-with-the-buffer`, `compute.stage-input-strides`, `indirect-commands.strides-of-their-buffers` |

### Apple 5

| Feature | State | What is missing | Open | Cases |
| --- | :---: | --- | --- | --- |
| Tessellation in indirect command buffers | 🟡 | A shader cannot choose a pipeline of patches for a command, and strides left open are refused. | | `indirect-commands.patches` |
| Stencil feedback | 🔵 | No case returns [[stencil]] from a fragment function. | | |
| MTLAttributeFormat.floatRGB9E5 and .floatRG11B10 | 🟡 | floatRGB9E5 is refused as a vertex attribute. | | `vertex.formats`, `vertex.shared-exponent` |
| Layered rendering | ✅ | | | `raster.layers` |
| Indirect tessellation arguments | ✅ | | | `tessellation.patches-counted-by-the-gpu` |
| Multiple viewports | ✅ | | | `raster.viewport-array` |
| Stencil resolve | ✅ | | | `msaa.depth-and-stencil-resolve`, `depth-stencil.resolves-apart` |
| Nonsquare tile dispatch | ✅ | | | `tile.reduction` |
| MetalFX frame interpolation | ⚙️ | The framework's own shaders. It asks for Apple7 and for a fragment function as the tile function. | [#67](https://github.com/yzddmr6/TurnipMetal/issues/67) | |

### Apple 6

| Feature | State | What is missing | Open | Cases |
| --- | :---: | --- | --- | --- |
| Array of textures (write) | 🔵 | Single textures are written, never an array of them. | | |
| Sparse textures | 🟡 | The counters of accesses to tiles are refused. | | `sparse.mapped`, `sparse.lost`, `sparse.tail`, `sparse.indirect`, `sparse.moved`, `sparse.kinds`, `sparse.drawn`, `sparse.asked`, `sparse.streamed`, `sparse.refused` |
| Variable rasterization rate | 🟡 | One layer per map. The target keeps its full size, and passes with layers or more than four samples ignore the map. | | `raster.rate-map` |
| Vertex amplification | 🟡 | Not with tessellation or meshes, nor when the fragment function reads both amplification_id and color attachments. | | `raster.vertex-amplification`, `raster.amplified-views`, `raster.amplified-patches-and-meshes` |
| Ray tracing in compute pipelines | 🟡 | Motion, curves, and structures written to files. | | `ray-tracing.triangles`, `ray-tracing.instances`, `ray-tracing.levels`, `ray-tracing.queries`, `ray-tracing.intersection-functions`, `ray-tracing.refit`, `ray-tracing.compaction` |
| Ray tracing in render pipelines | 🟡 | The gaps are those of kernels. Only a fragment function is checked, not a vertex or tile function. | | `ray-tracing.in-a-fragment-function` |
| Texture atomics | 🔵 | Of the 32-bit operations only compare-and-exchange is checked. | | |
| MTLDataType.bfloat (brain float) scalar and vector cases | 🔵 | Checked by the compiler's tests, not on the device. | | |
| Global built-ins and bindings | 🟡 | Built-ins of kernels only. Those of vertex and fragment functions, and buffers and textures at program scope, are missing. | | |
| Memory coherence for textures and buffers in shaders | 🔵 | No test of any kind. | | |
| Per-pipeline shader validation | ⬜ | The driver does nothing for it. | | |
| Shader logging | ⬜ | A shader that logs does not compile. | | |
| Argument buffers tier 2 | ✅ | | | `arguments.pointers`, `arguments.textures-and-samplers`, `function.tables-in-argument-buffers` |
| Quad-scoped ballot operation | ✅ | | | `simdgroups.quads-alone` |
| SIMD-scoped permute operations | ✅ | | | `simdgroups.every-function` |
| Render dynamic libraries | ✅ | | | `library.dynamic-in-draws` |
| Compute dynamic libraries | ✅ | | | `library.dynamic`, `library.dynamic-from-files`, `library.dynamic-under-a-table`, `metal4.dynamic-libraries` |
| Function pointers in compute pipelines | ✅ | | | `function.visible-tables`, `function.tables-of-names`, `function.recursion-through-a-table`, `function.groups`, `function.binary-functions` |
| Function pointers in render pipelines | ✅ | | | `function.tables-in-draws` |
| Residency sets | ✅ | | | `heap.residency-sets` |

### Apple 7

| Feature | State | What is missing | Open | Cases |
| --- | :---: | --- | --- | --- |
| Quad-scoped reduction operations | 🔵 | Only quad_sum is checked. | | |
| Floating-point atomics | 🔵 | Checked by the compiler's tests, not on the device. | | |
| Command allocators | 🟡 | allocatedSize always answers 0. | | `metal4.frames-in-flight` |
| Machine learning encoding | 🔵 | No case makes a machine learning encoder. | | |
| Tensors | 🟡 | Tensors of more than one plane are refused. | | `tensors.bytes`, `tensors.types`, `tensors.shader`, `tensors.sliced`, `tensors.of-a-pointer`, `tensors.copied`, `tensors.refused` |
| Acquire and release memory ordering atomics | 🟡 | The order that a shader asks for is not looked at. | | |
| 2 x 1 and 1 x 2 block texture reads | ⬜ | A shader that uses them does not compile. | | |
| Integer coordinate offsets for texture reads and atomics | 🔵 | Reads are checked with offsets, atomic operations are not. | | |
| Generic address space | ⬜ | Not written yet. | | |
| Border color | ✅ | | | `sampler.address-modes-and-filters` |
| Layered rendering to multisample textures | ✅ | | | `tile.samples-and-layers`, `msaa.depth-and-stencil-resolve` |
| SIMD-scoped reduction operations | ✅ | | | `simdgroups.every-function` |
| SIMD-scoped matrix multiply operations | ✅ | | | `simdgroups.matrices` |
| Primitive ID | ✅ | | | `fragment.primitive-id-and-barycentrics` |
| Barycentric coordinates | ✅ | | | `fragment.primitive-id-and-barycentrics` |
| Mesh shading | ✅ | | | `meshes.threads-share-a-mesh`, `meshes.primitives-with-data-of-their-own`, `meshes.objects-launch-them-in-order`, `meshes.a-thousand-of-every-size`, `meshes.among-other-draws`, `metal4.meshes`, `meshes.between-other-passes`, `meshes.more-than-there-is-memory-for`, `meshes.object-threads-of-a-grid`, `meshes.points-lines-and-clip-distances`, `meshes.waiting-for-each-other`, `meshes.what-pipelines-answer` |
| MetalFX temporal upscaling | ⚙️ | The framework's own shaders. It asks for Apple7. | [#67](https://github.com/yzddmr6/TurnipMetal/issues/67) | |
| Fragment visibility count accumulation | ✅ | | | `fragment.visibility-results-add-up`, `metal4.visibility-results-add-up` |
| Argument tables | ✅ | | | `metal4.tables-as-they-are-at-each-draw`, `metal4.pictures-in-a-table`, `metal4.vertices-by-address` |
| Decoupled command queues and command buffers | ✅ | | | `metal4.order`, `metal4.events`, `metal4.feedback`, `metal4.pass-in-parts`, `metal4.frames-in-flight` |
| Texture view pools | ✅ | | | `view-pools.read`, `view-pools.written`, `view-pools.copied` |
| Command barriers | ✅ | | | `metal4.order`, `metal4.order-of-passes` |
| Dedicated compilation contexts | ✅ | | | `metal4.compiler`, `metal4.dynamic-libraries`, `metal4.linked-functions` |
| Pipeline dataset serialization | ✅ | | | `archives.metal4`, `archives.script` |
| Flexible render pipeline state | ✅ | | | `metal4.pipelines-finished-later` |
| Color attachment mapping | ✅ | | | `metal4.color-attachment-map` |
| Performance counter heaps | ✅ | | | `metal4.timestamps` |
| Clamp to edge behavior for texture reads | ✅ | | | `texture.read-to-the-edge` |

### Apple 8

| Feature | State | What is missing | Open | Cases |
| --- | :---: | --- | --- | --- |
| Sparse depth and stencil textures | 🟡 | Depth32Float works. Depth32Float_Stencil8 is refused; Stencil8 and Depth16Unorm have no case. | | `sparse.drawn`, `sparse.sizes` |
| Lossy texture compression | ⬜ | The texture is made without loss: the picture is right, the memory is not saved. | | |
| SIMD shift and fill | ✅ | | | `simdgroups.every-function` |
| Query texture LOD | ✅ | | | `capability.level-queries` |
| Placement sparse buffers | ✅ | | | `sparse.metal4-buffer` |
| Placement sparse textures | ✅ | | | `sparse.metal4-texture` |

### Apple 9

| Feature | State | What is missing | Open | Cases |
| --- | :---: | --- | --- | --- |
| Indirect command buffer support for memory barriers (rendering) | ⬜ | A barrier between draws of an indirect command buffer has no effect. | | |
| Indirect command buffers containing mesh draws | ⬜ | Refused when the buffer is made. | | |
| 64-bit atomics | 🟡 | Minimum and maximum are checked. Compare-and-exchange on 64-bit textures and threadgroup memory are refused. | | `compute.atomics-of-64-bits`, `texture.atomics-of-64-bits` |
| Ray tracing with per-component motion interpolation | ⬜ | The intersection unit has no moving primitives. | | |
| Acceleration structure build options | 🔵 | Only refitting is checked. | | |
| BC pixel formats | ✅ | | | `compressed.bc` |
| Indirect mesh draw arguments | ✅ | | | `meshes.between-other-passes`, `metal4.meshes` |
| MetalFX denoised upscaling | ⚙️ | The framework's own shaders. It asks for Apple7 or later. | [#67](https://github.com/yzddmr6/TurnipMetal/issues/67) | |
| Acceleration structures containing row-major matrices | ✅ | | | `ray-tracing.vertices` |
| Direct access to on-chip ray-intersection result storage | ✅ | | | `ray-tracing.callbacks`, `ray-tracing.levels-in-a-function` |
| Address-driven acceleration structure builds | ✅ | | | `metal4.acceleration-structures`, `metal4.refit-and-compaction` |
| Intersection function buffers | ✅ | | | `ray-tracing.function-buffers`, `metal4.intersection-functions` |

### Apple 10

| Feature | State | What is missing | Open | Cases |
| --- | :---: | --- | --- | --- |
| Sampler minimum and maximum reduction | 🔵 | No case sets reductionMode. | | |
| Sampler LOD bias | 🔵 | No case sets lodBias. | | |
| Access to pre-raster per-vertex values | ⬜ | Not written yet. The GPU can: barycentric coordinates read the same inputs. | | |
| Depth bounds testing | 🔵 | No case sets the bounds. | | |
| Indirect command buffer support for raster and depth/stencil state | ⬜ | Refused, unless the commands take all such state from the encoder. | | |
| Atomics on cube map and cube map array textures | 🔵 | No case does an atomic operation on a cube. | | |
| Universal texture compression | 🟡 | Textures that the CPU reads, sparse ones, volumes with mipmaps, RGB9E5 and Stencil8 stay uncompressed. | | |

### Apple 11

| Feature | State | What is missing | Open | Cases |
| --- | :---: | --- | --- | --- |
| RGB pixel formats | ⬜ | For texture buffers. Not written yet. | | |
| Compute shader forward progress guarantees | ⬜ | Nothing guarantees it. | | |
| Vertex attribute interpolation preserves INF/NAN | ⛔ | The interpolator turns an infinite varying into NaN, so the driver clamps it, as an M3 Max does. | | |
| FP32 denormalized numbers | ⛔ | The GPU flushes 32-bit denormals to zero. 16-bit ones are kept. | | |
