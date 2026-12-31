<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# 测试

[English](TESTING.en.md)

## 不需要设备的测试

```bash
tools/pr-check                  # 提交 PR 前运行：检查 dev 之后的每个提交，并运行它改到的测试
tools/test                      # 全部
tools/test kernel backend       # 只跑这几个
tools/test driver/Hazards.h     # 只跑和这个文件有关的
```

`tools/test` 检查每个文件的格式和许可标识，再运行 [`tests/host-tests.toml`](../tests/host-tests.toml) 里的测试：

| 测试 | 覆盖什么 |
| --- | --- |
| `kernel` | 从程序的角度看内核核心：内存、surface、时间线、先后、公平、挂死。GPU 是 `tests/kernel/fake` 里的模型 |
| `page-tables` | 页表地址范围的边界 |
| `backend` | 用真正的 Mesa 在本机编出后端，配一个记录提交内容的假内核：检查命令流和内存的使用 |
| `compiler` | 把 AIR 着色器交给编译器，由 Mesa 的软件 Vulkan 驱动执行，再比较计算结果 |
| `driver-contract` | 拿编好的驱动对照系统 Metal.framework 的协议：必需的方法一个不缺，参数类型一致 |
| `hazards`、`retirement`、`residency`、`pipeline-variants` | 各对应 `driver/` 里的一个头文件 |
| `compare` | `metal-bench --compare` 怎样判断一行变好或变差 |
| `conformance` | 一致性程序所用的参考值，以及它的着色器能否编译 |
| `build-trees` | 换了工具链或 LLVM，`tools/build` 会从头编译 |

在 Ubuntu 上需要这些软件包：

```bash
sudo apt install build-essential clang llvm-21-dev libdrm-dev meson ninja-build bison flex glslang-tools pkgconf \
  python3-mako python3-packaging python3-yaml zlib1g-dev
```

条件不具备的测试会跳过，并写明缺什么。`compiler` 需要带静态库的 LLVM 21，不在 `/usr/lib/llvm-21` 时用 `LLVM` 指定位置。`driver-contract` 需要 `tools/build` 编出的驱动，并用 `MACOS_SHARED_CACHE` 指定 macOS 27 的 `dyld_shared_cache_arm64e` 所在的目录。第一次运行要编两遍 Mesa，分别给 `backend` 和 `compiler`；后者留在 `build/lab`。

## 在设备上

有三个程序通过公开的 Metal API 使用设备上的驱动，由 `tools/build --programs` 编译到 `build/programs`：

- `metal-conformance`（源码在 `tests/conformance`）：每个用例自己算出应有的结果，并在单独的进程里运行。它输出 `PASS`，或 `FAIL` 加原因；有失败时退出码为 1。`--list` 列出用例。`fault` 组会故意让 GPU 挂死，点名才运行；
- `metal-bench`（源码在 `bench`）：测量提交、编码、渲染通道、网格、内存和管线的耗时；
- `metal-rays`（源码是 `bench/Rays.mm`）：测量加速结构和一幅光线追踪画面的耗时，并可把画面写成文件。

后两个给出中位数、第 5 和第 95 百分位。

新增的功能，或驱动新声称支持的功能，需要有对应的一致性用例和真机结果。

## 性能数据怎样测得

README 里的数据来自默认设置的一加平板 2 Pro。比较两份驱动时，系统版本和脚本都相同。

- **提交一个任务并等它完成**：`metal-bench submits`，连续提交 3,000 次、每次 64 个线程的计算，从创建命令缓冲到 `waitUntilCompleted` 返回，取中位数；
- **网页滚动**：Safari，帧数是到达屏幕的帧，由 onepluspad-2pro-macos 的 `erhai-bench frames` 从显示驱动读取；
- **MotionMark**：Safari 里的 1.3.1 版；
- **MLX**：4 位量化的 Qwen3 0.6B 每秒生成的词数；两个 2048 × 2048 单精度矩阵的乘积。

### 比较两份驱动

```bash
for i in 1 2 3 4 5 6 7; do metal-bench --plain; echo; done > before.txt   # 系统装的是修改前的驱动
for i in 1 2 3 4 5 6 7; do metal-bench --plain; echo; done > after.txt    # 换成修改后的驱动
metal-bench --compare before.txt after.txt
```

两份驱动用同样的选项编译，先后装进同一台设备的系统，各自在重启后空闲时测量。macOS 编译着色器的服务不加载系统卷以外的驱动，只加载到测试程序里的驱动因此无法测量。换驱动不必改动已安装的系统：在 [onepluspad-2pro-macos](https://github.com/yzddmr6/onepluspad-2pro-macos) 用 `tools/build --turnipmetal <目录>` 分别构建两份，再按它的构建文档“临时启动一个构建”一节各自启动。在 `--plain` 后写上某一节的名称，就只运行这一节。只有一份驱动的每一次都比另一份的每一次差，并且中位数相差超过 8%，才算这一行变差。输出列出有变化的行，写明两边的中位数和范围，最后一行是汇总；有任何一行变差时退出码为 1。`clock` 一行测量一段固定的运算，只有它变差，说明的是频率变了。

改动驱动的 PR 和每个发布版本都要通过这项比较，由维护者运行，见[参与贡献](../CONTRIBUTING.md#测试)。
