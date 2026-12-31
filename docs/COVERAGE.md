<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Metal 功能覆盖

[English](COVERAGE.en.md)

Apple 的 [Metal 功能表](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)（2026-10-23 版）逐行对照：驱动有什么、缺什么、由哪个用例核对，以及谁在做。想补一项，先看“正在做”一栏，再到对应的 issue 留言；没有 issue 的，直接开草稿 PR。改了功能或加了用例，在同一个 PR 里改 [`coverage/metal.toml`](../coverage/metal.toml)，再运行 `tools/coverage` 更新本页。

| 状态 | 含义 |
| :---: | --- |
| ✅ | 可用，一致性用例在真机上核对过 |
| 🔵 | 已经实现，还没有用例核对 |
| 🟡 | 部分可用，“缺什么”一栏写明缺口 |
| ⬜ | 没有实现 |
| ⛔ | GPU 做不到 |
| ⚙️ | 属于 macOS 自己的框架，驱动只提供普通接口 |

## 报告的家族

应用和系统框架按 GPU 家族决定走哪条代码。驱动现在报告 Apple 1–3、Mac 1–2、Common 1–3 和 Metal 4。

- **Apple 4–6**：下表里这几代的主要功能已经在 `dev` 里，报告家族的提交在草稿 PR [#71](https://github.com/yzddmr6/TurnipMetal/pull/71)。它还不能合入：报告这几代以后，WindowServer 会在几分钟内写坏自己的堆并退出，原因没有找到。欢迎提供线索。
- **Apple 7**：没有单独的分支。先要 Apple 4–6 能报告，再补齐下表里 Apple 7 及以前的缺口；MetalFX 的时域放大和插帧在等它。总的设计讨论在 [#67](https://github.com/yzddmr6/TurnipMetal/issues/67)。
- **Metal 3、Mac Catalyst**：见 [#54](https://github.com/yzddmr6/TurnipMetal/pull/54) 和 [#55](https://github.com/yzddmr6/TurnipMetal/pull/55)。

## 按家族统计

家族是第一个支持这项功能的 Apple GPU。列出的是功能表里的功能，各项上限和像素格式还没有逐行对照。

<!-- tools/coverage writes what follows -->

| 家族 | ✅ | 🔵 | 🟡 | ⬜ | ⛔ | ⚙️ |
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
| **合计** | **80** | **25** | **21** | **13** | **2** | **6** |

### Apple 2

| 功能 | 状态 | 缺什么 | 正在做 | 用例 |
| --- | :---: | --- | --- | --- |
| Separate depth and stencil attachments | 🟡 | Depth16Unorm 不能和模板附件同时使用，其他组合可以。 | | `depth-stencil.two-textures`、`depth-stencil.one-loaded-one-cleared`、`depth-stencil.halves-of-two-textures`、`depth-stencil.resolves-apart`、`depth-stencil.two-memoryless`、`depth-stencil.two-sizes` |
| PVRTC pixel formats | ⬜ | 创建时报错。需要在写入贴图时解码。 | | |
| Sampler maximum anisotropy | 🔵 | 没有用例设置 maxAnisotropy。 | | |
| 16-bit unsigned integer coordinates | 🔵 | 没有用例用 ushort 坐标读写贴图。 | | |
| MSAA blits | 🔵 | 没有用例在多重采样贴图之间复制。 | | |
| Uniform type | 🔵 | 没有测试用到 `uniform<T>`。 | | |
| Fast resource loading | 🔵 | 没有用例加载文件。 | | |
| Depth sample compare bias and gradient | 🔵 | 比较采样只核对过指定层级，没有核对偏移和梯度。 | | |
| Nonprivate depth stencil textures | 🔵 | 用例里的深度贴图都是 private 或 memoryless。 | | |
| MetalKit | ⚙️ | 系统框架自己的代码，只用到驱动的普通接口。 | | |
| Metal performance shaders | ⚙️ | 系统框架自带计算函数，驱动只负责编译和运行。 | | |
| Programmable blending | ✅ | | | `blend.read-the-attachment`、`blend.read-what-another-pipeline-drew`、`texture.formats-attachment` |
| EAC/ETC pixel formats | ✅ | | | `compressed.etc2-and-eac` |
| ASTC pixel formats | ✅ | | | `compressed.astc` |
| Wide color pixel format | ✅ | | | `texture.formats-read`、`texture.formats-render` |
| Depth-16 pixel format | ✅ | | | `depth.formats` |
| Linear textures | ✅ | | | `texture.of-a-buffer` |
| Stencil texture views | ✅ | | | `stencil.two-sides-and-sampling` |
| Sampler LOD clamp | ✅ | | | `sampler.levels` |
| Memoryless render targets | ✅ | | | `pass.memoryless`、`depth-stencil.two-memoryless`、`tile.memoryless` |
| Dual-source blending | ✅ | | | `blend.factors-unorm`、`blend.factors-float` |
| Programmable sample positions | ✅ | | | `msaa.positions-of-the-program`、`msaa.interpolants` |
| Deferred store action | ✅ | | | `pass.store-action-given-late` |
| Resource heaps | ✅ | | | `heap.automatic`、`heap.aliases-share-memory`、`heap.use-and-fences`、`heap.of-one-resource` |
| Function specialization | ✅ | | | `function.constants` |
| Extract, insert, and reverse bits | ✅ | | | `arithmetic.integers` |
| SIMD barrier | ✅ | | | `simdgroups.rows-of-a-threadgroup` |
| Argument buffers tier 1 | ✅ | | | `arguments.encoder`、`arguments.descriptors` |
| Texture swizzle | ✅ | | | `texture.swizzles` |
| Placement heap | ✅ | | | `heap.placement`、`heap.aliases-share-memory` |

### Apple 3

| 功能 | 状态 | 缺什么 | 正在做 | 用例 |
| --- | :---: | --- | --- | --- |
| Compressed volume texture formats | 🔵 | 没有用例创建压缩的三维贴图。 | | |
| Extended range pixel formats | 🟡 | XR 贴图不能 gather、比较采样、由着色器写入、用作立方体贴图或在顶点函数里使用，也不能经参数编码器设置；BGR10_XR 有几种混合因子不支持。 | | `surface.extended-range`、`surface.drawing-an-extended-range`、`texture.cpu-extended-range`、`texture.formats-render`、`texture.formats-attachment` |
| Indirect command buffers (rendering) | 🟡 | 着色器选定管线时，不能同时使用直接绑定的贴图、光栅顺序、顶点放大或曲面细分。 | | `indirect-commands.draws-from-the-cpu`、`indirect-commands.draws-from-the-gpu`、`indirect-commands.draws-from-the-pass`、`indirect-commands.pipelines-from-the-gpu`、`indirect-commands.copies-by-a-kernel`、`indirect-commands.pipelines-in-a-range-from-the-gpu` |
| Indirect command buffers (compute) | 🟡 | 命令里的计算函数不能用显式布局的 imageblock，也不能用直接绑定的缓冲数组。 | | `indirect-commands.dispatches`、`indirect-commands.dispatches-from-the-gpu`、`indirect-commands.dispatch-copies-by-a-kernel`、`indirect-commands.dispatches-over-regions` |
| 64-bit integer math | 🟡 | 64 位的 mad_sat 不支持。核对过加、乘和移位，没有核对除法。 | | `arithmetic.integers` |
| MSAA depth resolve | ✅ | | | `msaa.depth-and-stencil-resolve`、`depth-stencil.resolves-apart` |
| Array of textures (read) | ✅ | | | `arguments.every-slot`、`arguments.pointers-to-an-array-of-textures`、`arguments.textures-and-samplers` |
| Array of samplers | ✅ | | | `arguments.pointers-to-an-array-of-textures`、`arguments.textures-and-samplers` |
| MTLSamplerState support for comparison functions | ✅ | | | `sampler.compare` |
| Counting occlusion query | ✅ | | | `fragment.visibility-results`、`fragment.visibility-results-add-up` |
| Base vertex/instance drawing | ✅ | | | `draw.indexed`、`draw.negative-base-vertex`、`draw.vertex-start`、`vertex.steps` |
| Combined MSAA store and resolve action | ✅ | | | `msaa.coverage-and-resolve`、`depth-stencil.resolves-apart` |
| Memory barriers | ✅ | | | `compute.concurrent-with-barriers`、`indirect-commands.draws-from-the-pass`、`meshes.waiting-for-each-other` |
| Indirect command buffer support for memory barriers (compute) | ✅ | | | `indirect-commands.dispatches`、`indirect-commands.dispatches-over-regions` |
| Tessellation | ✅ | | | `tessellation.patches-without-holes`、`tessellation.triangles-and-culling`、`tessellation.factors-from-a-kernel`、`tessellation.where-the-vertices-are`、`tessellation.the-number-of-control-points` |
| Read/write buffers in functions | ✅ | | | `fragment.discard-and-writes`、`fragment.vertex-only`、`compute.atomics` |
| Indirect draw and dispatch arguments | ✅ | | | `draw.indirect`、`compute.indirect` |
| MetalFX spatial upscaling | ⚙️ | 系统框架自带着色器。 | | |
| Binary archives | ✅ | | | `function.binary-archives`、`archives.render`、`archives.metal4`、`archives.script` |

### Apple 4

| 功能 | 状态 | 缺什么 | 正在做 | 用例 |
| --- | :---: | --- | --- | --- |
| Imageblocks | 🟡 | alias_implicit_imageblock，以及和深度或模板一起返回的显式 imageblock。 | [#67](https://github.com/yzddmr6/TurnipMetal/issues/67) | `tile.imageblock`、`tile.explicit-imageblock`、`tile.samples-and-layers`、`compute.imageblocks`、`texture.block-writes-only` |
| Tile shaders | 🟡 | 用片元函数作瓦片函数，MetalFX 插帧需要它。 | [#69](https://github.com/yzddmr6/TurnipMetal/issues/69) | `tile.threadgroup-memory`、`tile.reduction`、`tile.same-pipeline`、`tile.parallel-encoders`、`tile.draws-in-a-corner`、`tile.metal-4`、`texture.formats-tile-function` |
| Quad-scoped permute operations | 🔵 | quad_broadcast 和 quad_shuffle 没有全部核对。 | | |
| Read/write cube map textures in functions | 🔵 | 读和写分别测过，没有测 access::read_write。 | | |
| Relaxed math | 🔵 | 没有用例设置 MTLMathModeRelaxed。 | | |
| Cube map texture arrays | ✅ | | | `texture.dimensions-read`、`texture.dimensions-write` |
| Read/write textures in functions | ✅ | | | `texture.read-write-access`、`blend.raster-order`、`texture.write-without-the-usage` |
| Imageblock sample coverage control | ✅ | | | `tile.samples-and-layers`、`tile.packed-formats` |
| Post-depth coverage | ✅ | | | `msaa.coverage-behind-the-tests` |
| Raster order groups | ✅ | | | `blend.raster-order` |
| Nonuniform threadgroup size | ✅ | | | `compute.thread-positions` |
| Dynamic stride for attribute buffers | ✅ | | | `vertex.stride-given-with-the-buffer`、`compute.stage-input-strides`、`indirect-commands.strides-of-their-buffers` |

### Apple 5

| 功能 | 状态 | 缺什么 | 正在做 | 用例 |
| --- | :---: | --- | --- | --- |
| Tessellation in indirect command buffers | 🟡 | 着色器不能为命令选择曲面细分管线，步长留空的管线也不行。 | | `indirect-commands.patches` |
| Stencil feedback | 🔵 | 没有用例从片元函数返回 [[stencil]]。 | | |
| MTLAttributeFormat.floatRGB9E5 and .floatRG11B10 | 🟡 | 顶点属性不支持 floatRGB9E5。 | | `vertex.formats`、`vertex.shared-exponent` |
| Layered rendering | ✅ | | | `raster.layers` |
| Indirect tessellation arguments | ✅ | | | `tessellation.patches-counted-by-the-gpu` |
| Multiple viewports | ✅ | | | `raster.viewport-array` |
| Stencil resolve | ✅ | | | `msaa.depth-and-stencil-resolve`、`depth-stencil.resolves-apart` |
| Nonsquare tile dispatch | ✅ | | | `tile.reduction` |
| MetalFX frame interpolation | ⚙️ | 系统框架自带着色器，要求 Apple 7 和片元函数形式的瓦片函数。 | [#67](https://github.com/yzddmr6/TurnipMetal/issues/67) | |

### Apple 6

| 功能 | 状态 | 缺什么 | 正在做 | 用例 |
| --- | :---: | --- | --- | --- |
| Array of textures (write) | 🔵 | 用例只写单张贴图，没有写贴图数组。 | | |
| Sparse textures | 🟡 | 不支持瓦片的访问计数。 | | `sparse.mapped`、`sparse.lost`、`sparse.tail`、`sparse.indirect`、`sparse.moved`、`sparse.kinds`、`sparse.drawn`、`sparse.asked`、`sparse.streamed`、`sparse.refused` |
| Variable rasterization rate | 🟡 | 一张速率图只有一层；画面保持原尺寸；多层或超过 4 个采样的渲染通道不使用速率图。 | | `raster.rate-map` |
| Vertex amplification | 🟡 | 不能与曲面细分、网格着色器同用；片元函数也不能同时读 amplification_id 和颜色附件。 | | `raster.vertex-amplification`、`raster.amplified-views`、`raster.amplified-patches-and-meshes` |
| Ray tracing in compute pipelines | 🟡 | 运动模糊、曲线，以及把加速结构写进文件。 | | `ray-tracing.triangles`、`ray-tracing.instances`、`ray-tracing.levels`、`ray-tracing.queries`、`ray-tracing.intersection-functions`、`ray-tracing.refit`、`ray-tracing.compaction` |
| Ray tracing in render pipelines | 🟡 | 缺口与计算函数相同。只核对过片元函数，没有核对顶点和瓦片函数。 | | `ray-tracing.in-a-fragment-function` |
| Texture atomics | 🔵 | 32 位操作只核对过比较并交换。 | | |
| MTLDataType.bfloat (brain float) scalar and vector cases | 🔵 | 只有编译器测试，没有真机用例。 | | |
| Global built-ins and bindings | 🟡 | 只支持计算函数的全局内建变量；缺顶点和片元函数的，以及程序作用域的缓冲和贴图。 | | |
| Memory coherence for textures and buffers in shaders | 🔵 | 没有任何测试。 | | |
| Per-pipeline shader validation | ⬜ | 驱动没有相应的处理。 | | |
| Shader logging | ⬜ | 输出日志的着色器不能编译。 | | |
| Argument buffers tier 2 | ✅ | | | `arguments.pointers`、`arguments.textures-and-samplers`、`function.tables-in-argument-buffers` |
| Quad-scoped ballot operation | ✅ | | | `simdgroups.quads-alone` |
| SIMD-scoped permute operations | ✅ | | | `simdgroups.every-function` |
| Render dynamic libraries | ✅ | | | `library.dynamic-in-draws` |
| Compute dynamic libraries | ✅ | | | `library.dynamic`、`library.dynamic-from-files`、`library.dynamic-under-a-table`、`metal4.dynamic-libraries` |
| Function pointers in compute pipelines | ✅ | | | `function.visible-tables`、`function.tables-of-names`、`function.recursion-through-a-table`、`function.groups`、`function.binary-functions` |
| Function pointers in render pipelines | ✅ | | | `function.tables-in-draws` |
| Residency sets | ✅ | | | `heap.residency-sets` |

### Apple 7

| 功能 | 状态 | 缺什么 | 正在做 | 用例 |
| --- | :---: | --- | --- | --- |
| Quad-scoped reduction operations | 🔵 | 只核对过 quad_sum。 | | |
| Floating-point atomics | 🔵 | 只有编译器测试，没有真机用例。 | | |
| Command allocators | 🟡 | allocatedSize 总是返回 0。 | | `metal4.frames-in-flight` |
| Machine learning encoding | 🔵 | 没有用例创建机器学习编码器。 | | |
| Tensors | 🟡 | 不支持多平面的张量。 | | `tensors.bytes`、`tensors.types`、`tensors.shader`、`tensors.sliced`、`tensors.of-a-pointer`、`tensors.copied`、`tensors.refused` |
| Acquire and release memory ordering atomics | 🟡 | 着色器要求的内存顺序被忽略。 | | |
| 2 x 1 and 1 x 2 block texture reads | ⬜ | 用到它的着色器不能编译。 | | |
| Integer coordinate offsets for texture reads and atomics | 🔵 | 核对过带偏移的读取，没有核对原子操作。 | | |
| Generic address space | ⬜ | 还没有写。 | | |
| Border color | ✅ | | | `sampler.address-modes-and-filters` |
| Layered rendering to multisample textures | ✅ | | | `tile.samples-and-layers`、`msaa.depth-and-stencil-resolve` |
| SIMD-scoped reduction operations | ✅ | | | `simdgroups.every-function` |
| SIMD-scoped matrix multiply operations | ✅ | | | `simdgroups.matrices` |
| Primitive ID | ✅ | | | `fragment.primitive-id-and-barycentrics` |
| Barycentric coordinates | ✅ | | | `fragment.primitive-id-and-barycentrics` |
| Mesh shading | ✅ | | | `meshes.threads-share-a-mesh`、`meshes.primitives-with-data-of-their-own`、`meshes.objects-launch-them-in-order`、`meshes.a-thousand-of-every-size`、`meshes.among-other-draws`、`metal4.meshes`、`meshes.between-other-passes`、`meshes.more-than-there-is-memory-for`、`meshes.object-threads-of-a-grid`、`meshes.points-lines-and-clip-distances`、`meshes.waiting-for-each-other`、`meshes.what-pipelines-answer` |
| MetalFX temporal upscaling | ⚙️ | 系统框架自带着色器，要求 Apple 7。 | [#67](https://github.com/yzddmr6/TurnipMetal/issues/67) | |
| Fragment visibility count accumulation | ✅ | | | `fragment.visibility-results-add-up`、`metal4.visibility-results-add-up` |
| Argument tables | ✅ | | | `metal4.tables-as-they-are-at-each-draw`、`metal4.pictures-in-a-table`、`metal4.vertices-by-address` |
| Decoupled command queues and command buffers | ✅ | | | `metal4.order`、`metal4.events`、`metal4.feedback`、`metal4.pass-in-parts`、`metal4.frames-in-flight` |
| Texture view pools | ✅ | | | `view-pools.read`、`view-pools.written`、`view-pools.copied` |
| Command barriers | ✅ | | | `metal4.order`、`metal4.order-of-passes` |
| Dedicated compilation contexts | ✅ | | | `metal4.compiler`、`metal4.dynamic-libraries`、`metal4.linked-functions` |
| Pipeline dataset serialization | ✅ | | | `archives.metal4`、`archives.script` |
| Flexible render pipeline state | ✅ | | | `metal4.pipelines-finished-later` |
| Color attachment mapping | ✅ | | | `metal4.color-attachment-map` |
| Performance counter heaps | ✅ | | | `metal4.timestamps` |
| Clamp to edge behavior for texture reads | ✅ | | | `texture.read-to-the-edge` |

### Apple 8

| 功能 | 状态 | 缺什么 | 正在做 | 用例 |
| --- | :---: | --- | --- | --- |
| Sparse depth and stencil textures | 🟡 | Depth32Float 可用；Depth32Float_Stencil8 不支持；Stencil8 和 Depth16Unorm 没有用例。 | | `sparse.drawn`、`sparse.sizes` |
| Lossy texture compression | ⬜ | 贴图按无损创建：画面正确，但不省内存。 | | |
| SIMD shift and fill | ✅ | | | `simdgroups.every-function` |
| Query texture LOD | ✅ | | | `capability.level-queries` |
| Placement sparse buffers | ✅ | | | `sparse.metal4-buffer` |
| Placement sparse textures | ✅ | | | `sparse.metal4-texture` |

### Apple 9

| 功能 | 状态 | 缺什么 | 正在做 | 用例 |
| --- | :---: | --- | --- | --- |
| Indirect command buffer support for memory barriers (rendering) | ⬜ | 间接命令缓冲里绘制之间的屏障不起作用。 | | |
| Indirect command buffers containing mesh draws | ⬜ | 创建缓冲时报错。 | | |
| 64-bit atomics | 🟡 | 核对过取最小和取最大。64 位贴图的比较并交换、线程组内存里的 64 位原子操作不支持。 | | `compute.atomics-of-64-bits`、`texture.atomics-of-64-bits` |
| Ray tracing with per-component motion interpolation | ⬜ | 光线求交单元没有运动图元。 | | |
| Acceleration structure build options | 🔵 | 只核对过更新。 | | |
| BC pixel formats | ✅ | | | `compressed.bc` |
| Indirect mesh draw arguments | ✅ | | | `meshes.between-other-passes`、`metal4.meshes` |
| MetalFX denoised upscaling | ⚙️ | 系统框架自带着色器，要求 Apple 7 以上。 | [#67](https://github.com/yzddmr6/TurnipMetal/issues/67) | |
| Acceleration structures containing row-major matrices | ✅ | | | `ray-tracing.vertices` |
| Direct access to on-chip ray-intersection result storage | ✅ | | | `ray-tracing.callbacks`、`ray-tracing.levels-in-a-function` |
| Address-driven acceleration structure builds | ✅ | | | `metal4.acceleration-structures`、`metal4.refit-and-compaction` |
| Intersection function buffers | ✅ | | | `ray-tracing.function-buffers`、`metal4.intersection-functions` |

### Apple 10

| 功能 | 状态 | 缺什么 | 正在做 | 用例 |
| --- | :---: | --- | --- | --- |
| Sampler minimum and maximum reduction | 🔵 | 没有用例设置 reductionMode。 | | |
| Sampler LOD bias | 🔵 | 没有用例设置 lodBias。 | | |
| Access to pre-raster per-vertex values | ⬜ | 还没有写。硬件可以：重心坐标读的就是这些输入。 | | |
| Depth bounds testing | 🔵 | 没有用例设置深度范围。 | | |
| Indirect command buffer support for raster and depth/stencil state | ⬜ | 除非命令全部沿用编码器的状态，否则报错。 | | |
| Atomics on cube map and cube map array textures | 🔵 | 没有用例对立方体贴图做原子操作。 | | |
| Universal texture compression | 🟡 | CPU 可读的贴图、稀疏贴图、带多级渐远的三维贴图、RGB9E5 和 Stencil8 不压缩。 | | |

### Apple 11

| 功能 | 状态 | 缺什么 | 正在做 | 用例 |
| --- | :---: | --- | --- | --- |
| RGB pixel formats | ⬜ | 用于贴图缓冲，还没有写。 | | |
| Compute shader forward progress guarantees | ⬜ | 没有保证。 | | |
| Vertex attribute interpolation preserves INF/NAN | ⛔ | 插值单元会把无穷大变成 NaN，驱动按 M3 Max 的做法把它限制到有限值。 | | |
| FP32 denormalized numbers | ⛔ | GPU 把 32 位的非规格化数归零，16 位的保留。 | | |
